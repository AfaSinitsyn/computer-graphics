#include "lab_upload.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace lab_gpu {
namespace {
auto& context=graphics::internal::context;
constexpr VkFormat texture_format=VK_FORMAT_R8G8B8A8_SRGB;

void imageBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                  VkImageLayout new_layout, VkPipelineStageFlags src_stage,
                  VkPipelineStageFlags dst_stage, VkAccessFlags src_access,
                  VkAccessFlags dst_access) {
    VkImageMemoryBarrier barrier{};
    barrier.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask=src_access;
    barrier.dstAccessMask=dst_access;
    barrier.oldLayout=old_layout;
    barrier.newLayout=new_layout;
    barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.image=image;
    barrier.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    vkCmdPipelineBarrier(cmd,src_stage,dst_stage,0,0,nullptr,0,nullptr,1,&barrier);
}
} // namespace

void checkVk(VkResult result, const char* operation) {
    if (result!=VK_SUCCESS)
        throw std::runtime_error(std::string(operation)+": VkResult="+std::to_string(result));
}

void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage,
                  bool host_visible) {
    VkBufferCreateInfo info{};
    info.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size=size;
    info.usage=usage;
    info.sharingMode=VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocation{};
    if (host_visible) {
        allocation.usage=VMA_MEMORY_USAGE_AUTO;
        allocation.flags=VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                         VMA_ALLOCATION_CREATE_MAPPED_BIT;
    } else {
        allocation.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocation.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }
    VmaAllocationInfo result{};
    checkVk(vmaCreateBuffer(context.allocator,&info,&allocation,
                           &buffer.handle,&buffer.allocation,&result),"vmaCreateBuffer");
    buffer.mapped=result.pMappedData;
    buffer.size=size;
}

void writeBuffer(const Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset) {
    if (!buffer.mapped || offset>buffer.size || size>buffer.size-offset)
        throw std::runtime_error("Invalid write to a mapped Vulkan buffer");
    std::memcpy(static_cast<char*>(buffer.mapped)+offset,data,static_cast<size_t>(size));
    checkVk(vmaFlushAllocation(context.allocator,buffer.allocation,offset,size),
            "vmaFlushAllocation");
}

void destroyBuffer(Buffer& buffer) {
    if (buffer.handle)
        vmaDestroyBuffer(context.allocator,buffer.handle,buffer.allocation);
    buffer={};
}

void destroyTexture(Texture& texture) {
    vkDestroyImageView(context.device,texture.view,nullptr);
    if (texture.image)
        vmaDestroyImage(context.allocator,texture.image,texture.allocation);
    texture={};
}

VkSampler createSampler() {
    VkSamplerCreateInfo info{};
    info.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter=VK_FILTER_LINEAR;
    info.minFilter=VK_FILTER_LINEAR;
    info.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info.addressModeV=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info.addressModeW=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSampler sampler=VK_NULL_HANDLE;
    checkVk(vkCreateSampler(context.device,&info,nullptr,&sampler),"vkCreateSampler");
    return sampler;
}

Upload::Upload() {
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex=context.graphics_queue_index;
    pool_info.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    checkVk(vkCreateCommandPool(context.device,&pool_info,nullptr,&pool),"upload command pool");

    try {
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool=pool;
        alloc.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount=1;
        checkVk(vkAllocateCommandBuffers(context.device,&alloc,&cmd),"upload command buffer");

        VkCommandBufferBeginInfo begin{};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        checkVk(vkBeginCommandBuffer(cmd,&begin),"begin upload");
    } catch (...) {
        vkDestroyCommandPool(context.device,pool,nullptr);
        throw;
    }
}

Upload::~Upload() {
    vkDestroyCommandPool(context.device,pool,nullptr);
    for (auto& buffer:staging) destroyBuffer(buffer);
}

VkBuffer Upload::stage(const void* data, VkDeviceSize size) {
    Buffer& buffer=staging.emplace_back();
    createBuffer(buffer,size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    writeBuffer(buffer,data,size);
    return buffer.handle;
}

void Upload::copyGeometry(Buffer& target, const void* data, VkDeviceSize size,
                          VkBufferUsageFlags usage, VkAccessFlags read_access) {
    const VkBuffer source=stage(data,size);
    createBuffer(target,size,usage|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false);
    const VkBufferCopy region{0,0,size};
    vkCmdCopyBuffer(cmd,source,target.handle,1,&region);

    VkBufferMemoryBarrier barrier{};
    barrier.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask=read_access;
    barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer=target.handle;
    barrier.size=size;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                         0,0,nullptr,1,&barrier,0,nullptr);
}

void Upload::loadTexture(Texture& texture, const char* filename) {
    int width=0,height=0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
        stbi_load(filename,&width,&height,nullptr,STBI_rgb_alpha),stbi_image_free);
    if (!pixels)
        throw std::runtime_error(std::string("Cannot read ")+filename+": "+stbi_failure_reason());
    const VkBuffer source=stage(pixels.get(),static_cast<VkDeviceSize>(width)*height*4);

    VkImageCreateInfo image{};
    image.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image.imageType=VK_IMAGE_TYPE_2D;
    image.format=texture_format;
    image.extent={static_cast<uint32_t>(width),static_cast<uint32_t>(height),1};
    image.mipLevels=1;
    image.arrayLayers=1;
    image.samples=VK_SAMPLE_COUNT_1_BIT;
    image.tiling=VK_IMAGE_TILING_OPTIMAL;
    image.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
    image.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    image.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo allocation{};
    allocation.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    allocation.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    checkVk(vmaCreateImage(context.allocator,&image,&allocation,&texture.image,
                          &texture.allocation,nullptr),"vmaCreateImage(texture)");

    imageBarrier(cmd,texture.image,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,
                 VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    region.imageExtent=image.extent;
    vkCmdCopyBufferToImage(cmd,source,texture.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&region);
    imageBarrier(cmd,texture.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_SHADER_READ_BIT);

    VkImageViewCreateInfo view{};
    view.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image=texture.image;
    view.viewType=VK_IMAGE_VIEW_TYPE_2D;
    view.format=texture_format;
    view.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    checkVk(vkCreateImageView(context.device,&view,nullptr,&texture.view),"vkCreateImageView(texture)");
}

void Upload::submit() {
    checkVk(vkEndCommandBuffer(cmd),"end upload");
    VkSubmitInfo info{};
    info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.commandBufferCount=1;
    info.pCommandBuffers=&cmd;
    checkVk(vkQueueSubmit(context.graphics_queue,1,&info,VK_NULL_HANDLE),"submit upload");
    checkVk(vkQueueWaitIdle(context.graphics_queue),"wait for upload");
}

} // namespace lab_gpu
