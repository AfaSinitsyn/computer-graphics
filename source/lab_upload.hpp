#pragma once

#include "graphics_internal.hpp"

#include <vector>

namespace lab_gpu {

struct Buffer {
    VkBuffer handle=VK_NULL_HANDLE;
    VmaAllocation allocation=nullptr;
    void* mapped=nullptr;
    VkDeviceSize size=0;
};

struct Texture {
    VkImage image=VK_NULL_HANDLE;
    VmaAllocation allocation=nullptr;
    VkImageView view=VK_NULL_HANDLE;
};

void checkVk(VkResult result, const char* operation);
void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage,
                  bool host_visible=true);
void writeBuffer(const Buffer& buffer, const void* data, VkDeviceSize size,
                 VkDeviceSize offset=0);
void destroyBuffer(Buffer& buffer);
void destroyTexture(Texture& texture);
VkSampler createSampler();

// One command buffer for the copies done at startup.
class Upload {
public:
    Upload();
    ~Upload();
    Upload(const Upload&)=delete;
    Upload& operator=(const Upload&)=delete;

    void copyGeometry(Buffer& target, const void* data, VkDeviceSize size,
                      VkBufferUsageFlags usage, VkAccessFlags read_access);
    void loadTexture(Texture& texture, const char* filename);
    void submit();

private:
    VkBuffer stage(const void* data, VkDeviceSize size);

    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer cmd=VK_NULL_HANDLE;
    std::vector<Buffer> staging;
};

} // namespace lab_gpu
