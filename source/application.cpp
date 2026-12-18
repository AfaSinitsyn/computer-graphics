// Lab 4. Shadow mapping on top of Lab 3 and the instructor's starter app.
#include "application.hpp"
#include "lab_scene.hpp"
#include "lab_upload.hpp"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace application {
namespace {

using namespace lab_gpu;

struct TextureChoice {
    const char* name;
    const char* filename;
};

constexpr TextureChoice choices[]={
    {"Кот","textures/cat.png"},
    {"Пёс","textures/dog.png"},
    {"Снег","textures/floor.png"},
    {"Красный подарок","textures/gift_red.png"},
    {"Синий подарок","textures/gift_blue.png"},
    {"Белая","textures/white.png"},
    {"Кот с гирляндой","textures/cat2.png"},
    {"Кот в шапке","textures/cat3.png"},
    {"Небо","textures/sky.png"},
};

constexpr uint32_t character_count=4;
enum MeshKind { Box, Pyramid, Sky };

struct Geometry {
    Buffer vertices, indices;
    uint32_t index_count=0;
};

struct PushConstants {
    uint32_t effect;
    float time;
};
static_assert(sizeof(PushConstants)==8 && offsetof(PushConstants,time)==4);

struct Model {
    const char* name="Объект";
    lab::ObjectState object;
    int texture=0;
    MeshKind mesh=Box;
    bool orbit=false;
    float phase=0.0f;
    float uv_scale=1.0f;
};

struct Settings {
    std::vector<Model> models;
    lab::Camera camera;
    int selected_model=0;
    bool playing=false;
    double orbit_time=0.0;
    float orbit_speed=0.6f;
    float orbit_radius=4.0f;
    bool jumping=true;
    double jump_time=0.0; // elapsed jump cycles
    float jump_frequency=1.4f;
    float jump_height=0.9f;
    bool animate_texture=false;
    float texture_time=0.0f;
    int texture_effect=6;
    float texture_speed=1.0f;
    lab::DirectionalLight directional;
    std::vector<lab::PointLight> points;
    std::vector<lab::SpotLight> spots;
    float ambient_color[3]{1,1,1};
    float ambient_intensity=0.27f;
    int projection=0; // 0: perspective; 1: orthographic.
    bool shadows=true;
    float shadow_area=26.0f;
    float depth_bias=1.25f;
    float slope_bias=1.0f;
};

Settings settings;
double previous_time=-1.0;
Geometry geometries[3];
Buffer scene_buffer, model_buffer, point_buffer, spot_buffer;
Texture textures[std::size(choices)]{};
VkSampler sampler=VK_NULL_HANDLE;
VkDescriptorSet scene_set=VK_NULL_HANDLE;
VkDescriptorSet material_sets[std::size(choices)]{};
VkDeviceSize model_stride=0;
VkDescriptorSetLayout descriptor_layouts[2]{};
VkDeviceSize max_storage_range=0;
VkDescriptorPool descriptor_pool=VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout=VK_NULL_HANDLE;
VkPipeline pipeline=VK_NULL_HANDLE;
VkShaderModule vertex_shader=VK_NULL_HANDLE;
VkShaderModule fragment_shader=VK_NULL_HANDLE;
constexpr uint32_t shadow_map_size=4096;
Texture shadow_map;
VkFormat shadow_format=VK_FORMAT_UNDEFINED;
VkSampler shadow_sampler=VK_NULL_HANDLE;
VkDescriptorSet shadow_set=VK_NULL_HANDLE;
Buffer shadow_buffer;
VkPipeline shadow_pipeline=VK_NULL_HANDLE;
VkShaderModule shadow_shader=VK_NULL_HANDLE;
bool shadow_initialized=false;

VkShaderModule loadShader(const char* path) {
    std::ifstream file(path,std::ios::ate | std::ios::binary);
    if (!file)
        throw std::runtime_error(std::string("Cannot open ")+path+
            ". Build shaders and start the app from the project root.");
    const auto length=file.tellg();
    if (length<=0 || static_cast<size_t>(length)%sizeof(uint32_t)!=0)
        throw std::runtime_error(std::string("Invalid SPIR-V file: ")+path);
    std::vector<uint32_t> code(static_cast<size_t>(length)/sizeof(uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()),static_cast<std::streamsize>(length)))
        throw std::runtime_error(std::string("Cannot read ")+path);
    VkShaderModuleCreateInfo info{};
    info.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize=code.size()*sizeof(uint32_t);
    info.pCode=code.data();
    VkShaderModule result=VK_NULL_HANDLE;
    checkVk(vkCreateShaderModule(graphics::internal::context.device,&info,nullptr,&result),
            "vkCreateShaderModule");
    return result;
}

void createAssets() {
    Upload upload;
    lab::Mesh meshes[]={lab::makeParallelepiped({1,1,1}),lab::makePyramid(),
                         lab::makeParallelepiped({1,1,1})};
    // The camera is inside the sky cube: its triangles face inward.
    for (size_t i=0; i<meshes[Sky].indices.size(); i+=3)
        std::swap(meshes[Sky].indices[i+1],meshes[Sky].indices[i+2]);
    for (auto& vertex:meshes[Sky].vertices)
        for (auto& component:vertex.normal) component=-component;
    for (size_t i=0; i<std::size(meshes); ++i) {
        const auto& mesh=meshes[i];
        auto& geometry=geometries[i];
        geometry.index_count=static_cast<uint32_t>(mesh.indices.size());
        upload.copyGeometry(geometry.vertices,mesh.vertices.data(),mesh.vertices.size()*sizeof(lab::Vertex),
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
        upload.copyGeometry(geometry.indices,mesh.indices.data(),mesh.indices.size()*sizeof(uint16_t),
                            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,VK_ACCESS_INDEX_READ_BIT);
    }
    for (size_t i=0; i<std::size(choices); ++i)
        upload.loadTexture(textures[i],choices[i].filename);
    upload.submit();
    sampler=createSampler();
}

// Both passes draw exactly the same geometry and use the same model matrices.
void drawGeometry(VkCommandBuffer cmd, MeshKind kind) {
    const auto& geometry=geometries[kind];
    const VkDeviceSize offset=0;
    vkCmdBindVertexBuffers(cmd,0,1,&geometry.vertices.handle,&offset);
    vkCmdBindIndexBuffer(cmd,geometry.indices.handle,0,VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(cmd,geometry.index_count,1,0,0,0);
}

void bindBuffer(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                const Buffer& buffer, VkDeviceSize range=VK_WHOLE_SIZE) {
    VkDescriptorBufferInfo buffer_info{};
    buffer_info.buffer=buffer.handle;
    buffer_info.range=range==VK_WHOLE_SIZE ? buffer.size : range;
    VkWriteDescriptorSet write{};
    write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet=set;
    write.dstBinding=binding;
    write.descriptorCount=1;
    write.descriptorType=type;
    write.pBufferInfo=&buffer_info;
    vkUpdateDescriptorSets(graphics::internal::context.device,1,&write,0,nullptr);
}

void createShadowMap() {
    auto& context=graphics::internal::context;
    VkFilter filter=VK_FILTER_NEAREST;
    const VkFormat candidates[]={VK_FORMAT_D32_SFLOAT,VK_FORMAT_D16_UNORM};
    for (VkFormat format:candidates) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(context.physical_device,format,&properties);
        const VkFormatFeatureFlags required=VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((properties.optimalTilingFeatures & required)==required) {
            shadow_format=format;
            if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)
                filter=VK_FILTER_LINEAR;
            break;
        }
    }
    if (shadow_format==VK_FORMAT_UNDEFINED)
        throw std::runtime_error("No sampled depth format for the shadow map");

    VkImageCreateInfo image{};
    image.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image.imageType=VK_IMAGE_TYPE_2D;
    image.format=shadow_format;
    image.extent={shadow_map_size,shadow_map_size,1};
    image.mipLevels=1;
    image.arrayLayers=1;
    image.samples=VK_SAMPLE_COUNT_1_BIT;
    image.tiling=VK_IMAGE_TILING_OPTIMAL;
    image.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    image.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo allocation{};
    allocation.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    allocation.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    checkVk(vmaCreateImage(context.allocator,&image,&allocation,&shadow_map.image,
                          &shadow_map.allocation,nullptr),"vmaCreateImage(shadow)");
    VkImageViewCreateInfo view{};
    view.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image=shadow_map.image;
    view.viewType=VK_IMAGE_VIEW_TYPE_2D;
    view.format=shadow_format;
    view.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
    checkVk(vkCreateImageView(context.device,&view,nullptr,&shadow_map.view),"vkCreateImageView(shadow)");

    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter=filter;
    sampler_info.minFilter=filter;
    sampler_info.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler_info.addressModeV=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler_info.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.compareEnable=VK_TRUE;
    sampler_info.compareOp=VK_COMPARE_OP_LESS;
    sampler_info.borderColor=VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    checkVk(vkCreateSampler(context.device,&sampler_info,nullptr,&shadow_sampler),"vkCreateSampler(shadow)");
}

void createDescriptors() {
    auto& context=graphics::internal::context;
    VkDescriptorSetLayoutBinding scene_bindings[4]{};
    for (uint32_t i=0; i<3; ++i) {
        scene_bindings[i].binding=i;
        scene_bindings[i].descriptorCount=1;
        scene_bindings[i].descriptorType=i==0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                             : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        scene_bindings[i].stageFlags=i==0 ? VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
                                         : VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    scene_bindings[3]={3,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,
                       VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount=4;
    layout_info.pBindings=scene_bindings;
    checkVk(vkCreateDescriptorSetLayout(context.device,&layout_info,nullptr,&descriptor_layouts[0]),
            "vkCreateDescriptorSetLayout(scene)");

    VkDescriptorSetLayoutBinding material_bindings[]={
        {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,
           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
    };
    layout_info.bindingCount=2;
    layout_info.pBindings=material_bindings;
    checkVk(vkCreateDescriptorSetLayout(context.device,&layout_info,nullptr,&descriptor_layouts[1]),
            "vkCreateDescriptorSetLayout(material)");

    constexpr uint32_t material_count=static_cast<uint32_t>(std::size(choices));
    const VkDescriptorPoolSize pool_sizes[]={
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,material_count},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,material_count+2},
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets=2+material_count;
    pool_info.poolSizeCount=static_cast<uint32_t>(std::size(pool_sizes));
    pool_info.pPoolSizes=pool_sizes;
    checkVk(vkCreateDescriptorPool(context.device,&pool_info,nullptr,&descriptor_pool),
            "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo allocate_info{};
    allocate_info.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool=descriptor_pool;
    allocate_info.descriptorSetCount=1;
    allocate_info.pSetLayouts=&descriptor_layouts[0];
    checkVk(vkAllocateDescriptorSets(context.device,&allocate_info,&scene_set),
            "vkAllocateDescriptorSets(scene)");
    checkVk(vkAllocateDescriptorSets(context.device,&allocate_info,&shadow_set),
            "vkAllocateDescriptorSets(shadow)");

    createBuffer(scene_buffer,sizeof(lab::SceneUniforms),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    createBuffer(shadow_buffer,sizeof(lab::ShadowUniforms),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    createBuffer(model_buffer,model_stride*settings.models.size(),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    createBuffer(point_buffer,sizeof(lab::PointLightGPU),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    createBuffer(spot_buffer,sizeof(lab::SpotLightGPU),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    bindBuffer(scene_set,0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,scene_buffer);
    bindBuffer(scene_set,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,point_buffer);
    bindBuffer(scene_set,2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,spot_buffer);
    // The same layout is used by both pipelines; the depth shader reads binding 0 only.
    bindBuffer(shadow_set,0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,shadow_buffer);
    const VkDescriptorImageInfo depth_image{shadow_sampler,shadow_map.view,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet depth_write{};
    depth_write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    depth_write.dstSet=scene_set;
    depth_write.dstBinding=3;
    depth_write.descriptorCount=1;
    depth_write.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    depth_write.pImageInfo=&depth_image;
    vkUpdateDescriptorSets(context.device,1,&depth_write,0,nullptr);

    allocate_info.pSetLayouts=&descriptor_layouts[1];
    for (uint32_t i=0; i<material_count; ++i) {
        checkVk(vkAllocateDescriptorSets(context.device,&allocate_info,&material_sets[i]),
                "vkAllocateDescriptorSets(material)");
        // All materials refer to the same buffer. Range covers just one model.
        bindBuffer(material_sets[i],0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,model_buffer,
                   sizeof(lab::ModelUniforms));
        const VkDescriptorImageInfo image{sampler,textures[i].view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{};
        write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet=material_sets[i];
        write.dstBinding=1;
        write.descriptorCount=1;
        write.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo=&image;
        vkUpdateDescriptorSets(context.device,1,&write,0,nullptr);
    }
}

void updateStorageBuffer(Buffer& buffer, uint32_t binding, const void* data, VkDeviceSize size) {
    if (size==0) return;
    if (size>max_storage_range)
        throw std::runtime_error("Light array exceeds the GPU storage buffer limit");
    if (size>buffer.size) {
        // main.cpp already waited for the previous frame's fence before update().
        destroyBuffer(buffer);
        createBuffer(buffer,size,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        bindBuffer(scene_set,binding,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,buffer);
    }
    writeBuffer(buffer,data,size);
}

void createPipeline() {
    auto& context=graphics::internal::context;
    vertex_shader=loadShader("shaders/parallelepiped.vert.spv");
    fragment_shader=loadShader("shaders/parallelepiped.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module=vertex_shader;
    stages[0].pName="main";
    stages[1].sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module=fragment_shader;
    stages[1].pName="main";

    VkVertexInputBindingDescription vertex_binding{};
    vertex_binding.binding=0;
    vertex_binding.stride=sizeof(lab::Vertex);
    vertex_binding.inputRate=VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attributes[3]{};
    attributes[0].location=0;
    attributes[0].binding=0;
    attributes[0].format=VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset=offsetof(lab::Vertex,position);
    attributes[1].location=1;
    attributes[1].binding=0;
    attributes[1].format=VK_FORMAT_R32G32_SFLOAT;
    attributes[1].offset=offsetof(lab::Vertex,uv);

    attributes[2].location=2;
    attributes[2].binding=0;
    attributes[2].format=VK_FORMAT_R32G32B32_SFLOAT;
    attributes[2].offset=offsetof(lab::Vertex,normal);

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType=VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount=1;
    vertex_input.pVertexBindingDescriptions=&vertex_binding;
    vertex_input.vertexAttributeDescriptionCount=3;
    vertex_input.pVertexAttributeDescriptions=attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType=VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType=VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount=1;
    viewport_state.scissorCount=1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType=VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode=VK_POLYGON_MODE_FILL;
    raster.cullMode=VK_CULL_MODE_BACK_BIT;
    raster.frontFace=VK_FRONT_FACE_CLOCKWISE;
    raster.lineWidth=1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType=VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType=VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable=VK_TRUE;
    depth.depthWriteEnable=VK_TRUE;
    depth.depthCompareOp=VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState color_attachment{};
    color_attachment.colorWriteMask=VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount=1;
    blend.pAttachments=&color_attachment;
    const VkDynamicState dynamic_states[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType=VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount=2;
    dynamic.pDynamicStates=dynamic_states;

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount=2;
    layout_info.pSetLayouts=descriptor_layouts;
    const VkPushConstantRange push_range{VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(PushConstants)};
    layout_info.pushConstantRangeCount=1;
    layout_info.pPushConstantRanges=&push_range;
    checkVk(vkCreatePipelineLayout(context.device,&layout_info,nullptr,&pipeline_layout),
            "vkCreatePipelineLayout");
    VkGraphicsPipelineCreateInfo info{};
    info.sType=VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.stageCount=2;
    info.pStages=stages;
    info.pVertexInputState=&vertex_input;
    info.pInputAssemblyState=&assembly;
    info.pViewportState=&viewport_state;
    info.pRasterizationState=&raster;
    info.pMultisampleState=&multisample;
    info.pDepthStencilState=&depth;
    info.pColorBlendState=&blend;
    info.pDynamicState=&dynamic;
    info.layout=pipeline_layout;
    info.renderPass=context.render_pass;
    info.subpass=0;
    info.basePipelineIndex=-1;
    checkVk(vkCreateGraphicsPipelines(context.device,VK_NULL_HANDLE,1,&info,nullptr,&pipeline),
            "vkCreateGraphicsPipelines");
    vkDestroyShaderModule(context.device,vertex_shader,nullptr);
    vkDestroyShaderModule(context.device,fragment_shader,nullptr);
    vertex_shader=fragment_shader=VK_NULL_HANDLE;
}

void createShadowPipeline() {
    auto& context=graphics::internal::context;
    shadow_shader=loadShader("shaders/shadow.vert.spv");
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage=VK_SHADER_STAGE_VERTEX_BIT;
    stage.module=shadow_shader;
    stage.pName="main";
    const VkVertexInputBindingDescription binding{0,sizeof(lab::Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription position{0,0,VK_FORMAT_R32G32B32_SFLOAT,
                                                     offsetof(lab::Vertex,position)};
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType=VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount=1;
    vertex_input.pVertexBindingDescriptions=&binding;
    vertex_input.vertexAttributeDescriptionCount=1;
    vertex_input.pVertexAttributeDescriptions=&position;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType=VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType=VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount=1;
    viewport.scissorCount=1;
    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType=VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode=VK_POLYGON_MODE_FILL;
    // All three meshes are closed boxes, including the thin floor.
    raster.cullMode=VK_CULL_MODE_FRONT_BIT;
    raster.frontFace=VK_FRONT_FACE_CLOCKWISE;
    raster.depthBiasEnable=VK_TRUE;
    raster.lineWidth=1.0f;
    VkPipelineMultisampleStateCreateInfo samples{};
    samples.sType=VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    samples.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType=VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable=VK_TRUE;
    depth.depthWriteEnable=VK_TRUE;
    depth.depthCompareOp=VK_COMPARE_OP_LESS;
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    const VkDynamicState states[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR,
                                   VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType=VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount=static_cast<uint32_t>(std::size(states));
    dynamic.pDynamicStates=states;
    VkPipelineRenderingCreateInfo formats{};
    formats.sType=VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    formats.depthAttachmentFormat=shadow_format;
    VkGraphicsPipelineCreateInfo info{};
    info.sType=VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext=&formats;
    info.stageCount=1;
    info.pStages=&stage;
    info.pVertexInputState=&vertex_input;
    info.pInputAssemblyState=&assembly;
    info.pViewportState=&viewport;
    info.pRasterizationState=&raster;
    info.pMultisampleState=&samples;
    info.pDepthStencilState=&depth;
    info.pColorBlendState=&blend;
    info.pDynamicState=&dynamic;
    info.layout=pipeline_layout;
    info.basePipelineIndex=-1;
    // No VkRenderPass: the depth attachment is supplied to vkCmdBeginRendering.
    checkVk(vkCreateGraphicsPipelines(context.device,VK_NULL_HANDLE,1,&info,nullptr,&shadow_pipeline),
            "vkCreateGraphicsPipelines(shadow)");
    vkDestroyShaderModule(context.device,shadow_shader,nullptr);
    shadow_shader=VK_NULL_HANDLE;
}

void renderShadowMap(VkCommandBuffer cmd) {
    const VkPipelineStageFlags tests=VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    VkImageMemoryBarrier barrier{};
    barrier.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask=shadow_initialized ? VK_ACCESS_SHADER_READ_BIT : 0;
    barrier.dstAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.oldLayout=shadow_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                         : VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.image=shadow_map.image;
    barrier.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
    vkCmdPipelineBarrier(cmd,shadow_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                               : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         tests,0,0,nullptr,0,nullptr,1,&barrier);

    VkRenderingAttachmentInfo attachment{};
    attachment.sType=VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    attachment.imageView=shadow_map.view;
    attachment.imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    attachment.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
    attachment.clearValue.depthStencil={1.0f,0};
    VkRenderingInfo rendering{};
    rendering.sType=VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea.extent={shadow_map_size,shadow_map_size};
    rendering.layerCount=1;
    rendering.pDepthAttachment=&attachment;
    vkCmdBeginRendering(cmd,&rendering);
    const VkViewport viewport{0,0,static_cast<float>(shadow_map_size),
                               static_cast<float>(shadow_map_size),0,1};
    const VkRect2D scissor{{0,0},{shadow_map_size,shadow_map_size}};
    vkCmdSetViewport(cmd,0,1,&viewport);
    vkCmdSetScissor(cmd,0,1,&scissor);
    vkCmdSetDepthBias(cmd,settings.depth_bias,0.0f,settings.slope_bias);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,shadow_pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,0,1,&shadow_set,0,nullptr);
    for (uint32_t i=0; i<settings.models.size(); ++i) {
        if (settings.models[i].mesh==Sky) continue; // The sky does not cast shadows.
        const auto dynamic_offset=static_cast<uint32_t>(i*model_stride);
        const auto set=material_sets[settings.models[i].texture];
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,1,1,&set,1,&dynamic_offset);
        drawGeometry(cmd,settings.models[i].mesh);
    }
    vkCmdEndRendering(cmd);

    barrier.srcAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.newLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd,tests,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0,0,nullptr,0,nullptr,1,&barrier);
    shadow_initialized=true;
}

uint32_t panelWidth() {
    return std::min(410u,graphics::internal::context.swapchain_extent.width/3u);
}

VkRect2D sceneRectangle() {
    const auto extent=graphics::internal::context.swapchain_extent;
    const uint32_t left=std::min(panelWidth()+24u,extent.width-1u);
    return {{static_cast<int32_t>(left),0},{extent.width-left,extent.height}};
}

void showPointLights() {
    if (!ImGui::CollapsingHeader("Point lights",ImGuiTreeNodeFlags_DefaultOpen)) return;
    ImGui::PushID("point-lights");
    ImGui::BeginDisabled((settings.points.size()+1)*sizeof(lab::PointLightGPU)>max_storage_range);
    if (ImGui::Button("Add point light")) settings.points.emplace_back();
    ImGui::EndDisabled();
    for (size_t i=0; i<settings.points.size();) {
        ImGui::PushID(static_cast<int>(i));
        auto& light=settings.points[i];
        ImGui::Separator();
        ImGui::Text("Point %u",static_cast<unsigned>(i+1));
        if (ImGui::Button("Remove point")) {
            settings.points.erase(settings.points.begin()+i);
            ImGui::PopID();
            continue;
        }
        ImGui::DragFloat3("Position",light.position,0.05f);
        ImGui::ColorEdit3("Color",light.color);
        ImGui::SliderFloat("Intensity",&light.intensity,0.0f,50.0f);
        ImGui::PopID();
        ++i;
    }
    ImGui::PopID();
}

void showSpotLights() {
    if (!ImGui::CollapsingHeader("Spot lights",ImGuiTreeNodeFlags_DefaultOpen)) return;
    ImGui::PushID("spot-lights");
    ImGui::BeginDisabled((settings.spots.size()+1)*sizeof(lab::SpotLightGPU)>max_storage_range);
    if (ImGui::Button("Add spot light")) settings.spots.emplace_back();
    ImGui::EndDisabled();
    for (size_t i=0; i<settings.spots.size();) {
        ImGui::PushID(static_cast<int>(i));
        auto& light=settings.spots[i];
        ImGui::Separator();
        ImGui::Text("Spot %u",static_cast<unsigned>(i+1));
        if (ImGui::Button("Remove spot")) {
            settings.spots.erase(settings.spots.begin()+i);
            ImGui::PopID();
            continue;
        }
        ImGui::DragFloat3("Position",light.position,0.05f);
        ImGui::DragFloat3("Direction",light.direction,0.02f);
        ImGui::ColorEdit3("Color",light.color);
        ImGui::SliderFloat("Intensity",&light.intensity,0.0f,50.0f);
        ImGui::SliderFloat("Inner angle",&light.inner_angle,0.1f,89.0f,"%.1f deg",ImGuiSliderFlags_AlwaysClamp);
        light.outer_angle=std::max(light.outer_angle,light.inner_angle);
        ImGui::SliderFloat("Outer angle",&light.outer_angle,light.inner_angle,89.0f,"%.1f deg",ImGuiSliderFlags_AlwaysClamp);
        ImGui::PopID();
        ++i;
    }
    ImGui::PopID();
}

void showControls() {
    const auto extent=graphics::internal::context.swapchain_extent;
    ImGui::SetNextWindowPos(ImVec2(12.0f,12.0f),ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(static_cast<float>(panelWidth()),
        std::max(200.0f,static_cast<float>(extent.height)-24.0f)),ImGuiCond_Always);
    const ImGuiWindowFlags flags=ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                 ImGuiWindowFlags_NoCollapse;
    if (ImGui::Begin("Computer Graphics | Lab 4",nullptr,flags)) {
        ImGui::TextUnformatted("Shadow mapping: directional light");
        if (ImGui::CollapsingHeader("Новогодняя сцена",ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::Button(settings.playing ? "Пауза" : "Кружиться"))
                settings.playing=!settings.playing;
            ImGui::SameLine();
            if (ImGui::Button("В начало")) {
                settings.orbit_time=0.0;
                settings.jump_time=0.0;
                settings.playing=false;
            }
            ImGui::SliderFloat("Скорость круга",&settings.orbit_speed,0.1f,2.0f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Радиус круга",&settings.orbit_radius,3.2f,5.0f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::Checkbox("Подпрыгивать",&settings.jumping);
            ImGui::SliderFloat("Высота прыжка",&settings.jump_height,0.0f,2.0f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Частота прыжков",&settings.jump_frequency,0.5f,3.0f,"%.1f/с",ImGuiSliderFlags_AlwaysClamp);
            ImGui::TextWrapped("Четыре фигуры вокруг ёлки. Несколько прыгают одновременно.");
        }
        if (ImGui::CollapsingHeader("Textures")) {
            for (size_t i=0; i<character_count; ++i) {
                ImGui::PushID(static_cast<int>(i));
                auto& model=settings.models[i];
                if (ImGui::BeginCombo(model.name,choices[model.texture].name)) {
                    for (int j=0; j<static_cast<int>(std::size(choices)); ++j)
                        if (ImGui::Selectable(choices[j].name,model.texture==j))
                            model.texture=j;
                    ImGui::EndCombo();
                }
                ImGui::PopID();
            }
            ImGui::Checkbox("Эффект на псе",&settings.animate_texture);
            ImGui::Combo("Эффект текстуры",&settings.texture_effect,
                         "Обычная\0Тряска\0Шакал\0Вихрь\0Калейдоскоп\0Дискотека\0Хаос\0");
            ImGui::SliderFloat("Скорость",&settings.texture_speed,0.1f,3.0f,
                               "%.1fx",ImGuiSliderFlags_AlwaysClamp);
        }
        if (ImGui::CollapsingHeader("Shadows",ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Sun shadows",&settings.shadows);
            ImGui::SliderFloat("Shadow area",&settings.shadow_area,4.0f,30.0f,"%.1f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Depth bias",&settings.depth_bias,0.0f,5.0f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Slope bias",&settings.slope_bias,0.0f,5.0f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::Text("Depth map: %u x %u",shadow_map_size,shadow_map_size);
        }
        if (ImGui::CollapsingHeader("Camera",ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::PushID("camera");
            ImGui::Combo("Projection",&settings.projection,"Perspective\0Orthographic\0");
            ImGui::DragFloat3("Position",settings.camera.position,0.03f);
            ImGui::DragFloat3("Rotation",settings.camera.rotation,0.5f,-180.0f,180.0f,"%.1f");
            ImGui::SliderFloat("FOV",&settings.camera.fov,15.0f,100.0f,"%.1f deg",ImGuiSliderFlags_AlwaysClamp);
            if (settings.projection==1)
                ImGui::SliderFloat("View height",&settings.camera.ortho_height,1.0f,15.0f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::Button("Reset camera")) settings.camera=lab::Camera{};
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Object and material")) {
            if (ImGui::BeginCombo("Объект",settings.models[settings.selected_model].name)) {
                for (int i=0; i<static_cast<int>(settings.models.size()); ++i) {
                    ImGui::PushID(i);
                    if (ImGui::Selectable(settings.models[i].name,settings.selected_model==i))
                        settings.selected_model=i;
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            auto& model=settings.models[settings.selected_model];
            auto& object=model.object;
            ImGui::PushID("object");
            ImGui::DragFloat3("Position",object.position,0.02f,-30.0f,30.0f,"%.2f");
            ImGui::DragFloat3("Rotation",object.rotation,0.5f,-180.0f,180.0f,"%.1f");
            ImGui::DragFloat3("Scale",object.scale,0.01f,0.05f,30.0f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::ColorEdit3("Цвет",object.color);
            ImGui::ColorEdit3("Specular color",object.specular);
            ImGui::SliderFloat("Shininess",&object.shininess,1.0f,256.0f,"%.1f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Ambient")) {
            ImGui::ColorEdit3("Ambient color",settings.ambient_color);
            ImGui::SliderFloat("Ambient intensity",&settings.ambient_intensity,0.0f,1.0f);
        }
        if (ImGui::CollapsingHeader("Directional light")) {
            ImGui::PushID("directional");
            ImGui::DragFloat3("Direction",settings.directional.direction,0.02f);
            ImGui::ColorEdit3("Color",settings.directional.color);
            ImGui::SliderFloat("Intensity",&settings.directional.intensity,0.0f,3.0f);
            ImGui::PopID();
        }
        showPointLights();
        showSpotLights();
    }
    ImGui::End();
}

void copy3(const float* source, float* target) {
    std::copy_n(source,3,target);
}

void updateUniforms() {
    const VkRect2D scene=sceneRectangle();
    const float aspect=static_cast<float>(scene.extent.width)/static_cast<float>(scene.extent.height);
    const lab::Mat4 projection=settings.projection==0
        ? lab::perspective(lab::radians(settings.camera.fov),aspect,0.1f,100.0f)
        : lab::orthographic(settings.camera.ortho_height,aspect,0.1f,100.0f);

    lab::SceneUniforms scene_data{};
    scene_data.view_projection=projection*lab::viewMatrix(settings.camera);
    copy3(settings.camera.position,scene_data.camera_position);
    copy3(settings.ambient_color,scene_data.ambient);
    scene_data.ambient[3]=settings.ambient_intensity;
    const auto& directional=settings.directional;
    const lab::Vec3 dir=lab::normalize({directional.direction[0],directional.direction[1],directional.direction[2]});
    // As in lecture 8: the light's orthographic region follows the camera.
    const lab::Vec3 target{settings.camera.position[0],settings.camera.position[1],
                           settings.camera.position[2]};
    const lab::Vec3 eye=target-dir*15.0f;
    scene_data.shadow_projection=lab::orthographic(settings.shadow_area,1.0f,0.1f,40.0f)*
                                  lab::lookAt(eye,target);
    scene_data.shadow_parameters[0]=settings.shadows ? 1.0f : 0.0f;
    const lab::ShadowUniforms shadow_data{scene_data.shadow_projection};
    writeBuffer(shadow_buffer,&shadow_data,sizeof(shadow_data));
    scene_data.light_direction[0]=dir.x;
    scene_data.light_direction[1]=dir.y;
    scene_data.light_direction[2]=dir.z;
    copy3(directional.color,scene_data.light_color);
    scene_data.light_color[3]=directional.intensity;
    scene_data.light_counts[0]=static_cast<uint32_t>(settings.points.size());
    scene_data.light_counts[1]=static_cast<uint32_t>(settings.spots.size());
    writeBuffer(scene_buffer,&scene_data,sizeof(scene_data));

    for (size_t i=0; i<settings.models.size(); ++i) {
        const auto& model=settings.models[i];
        const auto& object=model.object;
        lab::ModelUniforms model_data{};
        model_data.model=lab::modelMatrix(object);
        if (model.orbit) {
            const float t=static_cast<float>(settings.orbit_time);
            const float angle=t+model.phase;
            // Stagger the starts; 80% of each cycle is spent in the air, so hops overlap.
            const double jump_time=std::max(0.0,settings.jump_time-static_cast<double>(i)*0.18);
            const float jump_phase=static_cast<float>(std::fmod(jump_time,1.0));
            const float jump=settings.jumping && jump_phase<0.8f
                ? settings.jump_height*std::sin(lab::pi*jump_phase/0.8f) : 0.0f;
            const lab::Vec3 position{settings.orbit_radius*std::sin(angle),jump,
                                     -settings.orbit_radius*std::cos(angle)};
            model_data.model=lab::translation(position)*lab::rotationY(-t)*model_data.model;
        }
        if (model.mesh==Sky) {
            // Follow the camera so the surrounding sky always stays in the distance.
            model_data.model=lab::translation({settings.camera.position[0],
                settings.camera.position[1],settings.camera.position[2]})*lab::scaling({80,80,80});
        }
        copy3(object.specular,model_data.specular);
        model_data.parameters[0]=object.shininess;
        model_data.parameters[1]=model.mesh==Sky ? 1.0f : 0.0f;
        model_data.parameters[2]=model.uv_scale;
        copy3(object.color,model_data.base_color);
        model_data.base_color[3]=1.0f;
        writeBuffer(model_buffer,&model_data,sizeof(model_data),i*model_stride);
    }

    std::vector<lab::PointLightGPU> points(settings.points.size());
    for (size_t i=0; i<points.size(); ++i) {
        copy3(settings.points[i].position,points[i].position);
        copy3(settings.points[i].color,points[i].color);
        points[i].color[3]=settings.points[i].intensity;
    }
    updateStorageBuffer(point_buffer,1,points.data(),points.size()*sizeof(lab::PointLightGPU));
    std::vector<lab::SpotLightGPU> spots(settings.spots.size());
    for (size_t i=0; i<spots.size(); ++i) {
        const auto& light=settings.spots[i];
        copy3(light.position,spots[i].position);
        const lab::Vec3 direction=lab::normalize({light.direction[0],light.direction[1],light.direction[2]});
        spots[i].direction[0]=direction.x;
        spots[i].direction[1]=direction.y;
        spots[i].direction[2]=direction.z;
        copy3(light.color,spots[i].color);
        spots[i].color[3]=light.intensity;
        spots[i].cutoffs[0]=std::cos(lab::radians(light.inner_angle));
        spots[i].cutoffs[1]=std::cos(lab::radians(light.outer_angle));
    }
    updateStorageBuffer(spot_buffer,2,spots.data(),spots.size()*sizeof(lab::SpotLightGPU));
}

} // namespace

namespace {
void loadInterfaceFont() {
#ifdef _WIN32
    const char* path="C:/Windows/Fonts/segoeui.ttf";
#else
    const char* path="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";
#endif
    std::ifstream file(path,std::ios::binary);
    if (file) {
        auto& io=ImGui::GetIO();
        if (ImFont* font=io.Fonts->AddFontFromFileTTF(path,13.0f))
            io.FontDefault=font;
    }
}
} // namespace

namespace {
// Positions and sizes of simple boxes and pyramids; no external model files.
void addModel(const char* name, MeshKind mesh, int texture, lab::Vec3 position,
              lab::Vec3 scale, lab::Vec3 color={1,1,1}) {
    Model model;
    model.name=name;
    model.mesh=mesh;
    model.texture=texture;
    model.object.position[0]=position.x;
    model.object.position[1]=position.y;
    model.object.position[2]=position.z;
    model.object.scale[0]=scale.x;
    model.object.scale[1]=scale.y;
    model.object.scale[2]=scale.z;
    model.object.color[0]=color.x;
    model.object.color[1]=color.y;
    model.object.color[2]=color.z;
    std::fill_n(model.object.specular,3,0.12f);
    settings.models.push_back(model);
}

void createScene() {
    addModel("Кот",Box,0,{0,0.65f,0},{1.3f,1.3f,1.0f});
    addModel("Пёс",Box,1,{0,0.6f,0},{1.3f,1.2f,1.0f});
    addModel("Кот с гирляндой",Box,6,{0,0.625f,0},{1.3f,1.25f,1.0f});
    addModel("Кот в шапке",Box,7,{0,0.725f,0},{1.2f,1.45f,1.0f});
    for (uint32_t i=0; i<character_count; ++i) {
        settings.models[i].orbit=true;
        settings.models[i].phase=(static_cast<float>(i)*0.5f-0.25f)*lab::pi;
        settings.models[i].object.rotation[1]=i%2==0 ? 12.0f : -12.0f;
    }
    addModel("Снежный пол",Box,2,{0,-0.05f,0},{30,0.1f,30});
    settings.models.back().uv_scale=10.0f;
    addModel("Небо",Sky,8,{0,0,0},{80,80,80});

    addModel("Ствол",Box,5,{0,0.5f,0},{0.45f,1,0.45f},{0.40f,0.19f,0.07f});
    addModel("Ёлка: низ",Pyramid,5,{0,1.85f,0},{3.4f,2.4f,3.4f},{0.08f,0.42f,0.19f});
    addModel("Ёлка: середина",Pyramid,5,{0,2.85f,0},{2.65f,2,2.65f},{0.10f,0.52f,0.24f});
    addModel("Ёлка: верх",Pyramid,5,{0,3.85f,0},{1.9f,1.8f,1.9f},{0.14f,0.61f,0.29f});
    addModel("Макушка",Box,5,{0,4.84f,0},{0.3f,0.3f,0.3f},{1.0f,0.75f,0.12f});
    settings.models.back().object.rotation[2]=45.0f;

    addModel("Красный подарок",Box,3,{-0.9f,0.25f,-1.45f},{0.85f,0.5f,0.75f});
    addModel("Синий подарок",Box,4,{0.4f,0.3f,-1.45f},{0.75f,0.6f,0.7f});
    addModel("Маленький подарок",Box,3,{-0.2f,0.2f,-0.75f},{0.65f,0.4f,0.6f});

    // Small coloured boxes on the front and sides of the branches.
    constexpr lab::Vec3 ornaments[]={
        {-0.75f,1.3f,-1.24f},{0.65f,1.7f,-0.98f},{0,2.1f,-0.82f},
        {-0.5f,2.6f,-0.85f},{0.5f,3.0f,-0.59f},{-0.25f,3.6f,-0.63f},
        {1.24f,1.3f,0},{-0.95f,1.8f,0}
    };
    for (size_t i=0; i<std::size(ornaments); ++i) {
        const lab::Vec3 color=i%2==0 ? lab::Vec3{0.95f,0.10f,0.08f}
                                                   : lab::Vec3{1.0f,0.77f,0.12f};
        addModel("Игрушка",Box,5,ornaments[i],{0.18f,0.18f,0.18f},color);
    }

    constexpr lab::Vec3 trees[]={{-5,0,5},{5,0,6},{-3.5f,0,9}};
    for (const auto& p:trees) {
        addModel("Дальний ствол",Box,5,p+lab::Vec3{0,0.4f,0},
                 {0.25f,0.8f,0.25f},{0.35f,0.20f,0.10f});
        addModel("Дальняя ёлка",Pyramid,5,p+lab::Vec3{0,1.5f,0},
                 {2.4f,2.2f,2.4f},{0.16f,0.36f,0.31f});
        addModel("Снежная верхушка",Pyramid,5,p+lab::Vec3{0,2.5f,0},
                 {1.6f,1.8f,1.6f},{0.85f,0.94f,1.0f});
    }
}
} // namespace

bool initialize() {
    settings=Settings{};
    createScene();
    shadow_initialized=false;
    previous_time=-1.0;
    try {
        loadInterfaceFont();
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device,&properties);
        max_storage_range=properties.limits.maxStorageBufferRange;
        const VkDeviceSize alignment=properties.limits.minUniformBufferOffsetAlignment;
        model_stride=((sizeof(lab::ModelUniforms)+alignment-1)/alignment)*alignment;
        createAssets();
        createShadowMap();
        createDescriptors();
        createPipeline();
        createShadowPipeline();
        ImGui::StyleColorsDark();
        updateUniforms();
        return true;
    } catch (const std::exception& error) {
        std::cerr << "Lab initialization failed: " << error.what() << '\n';
        shutdown();
        return false;
    }
}

void shutdown() {
    auto& context=graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);
    vkDestroyPipeline(context.device,shadow_pipeline,nullptr);
    shadow_pipeline=VK_NULL_HANDLE;
    vkDestroyShaderModule(context.device,shadow_shader,nullptr);
    shadow_shader=VK_NULL_HANDLE;
    vkDestroyPipeline(context.device,pipeline,nullptr);
    pipeline=VK_NULL_HANDLE;
    vkDestroyPipelineLayout(context.device,pipeline_layout,nullptr);
    pipeline_layout=VK_NULL_HANDLE;
    vkDestroyShaderModule(context.device,vertex_shader,nullptr);
    vkDestroyShaderModule(context.device,fragment_shader,nullptr);
    vertex_shader=fragment_shader=VK_NULL_HANDLE;
    vkDestroyDescriptorPool(context.device,descriptor_pool,nullptr);
    descriptor_pool=VK_NULL_HANDLE;
    for (int i=0; i<2; ++i) {
        vkDestroyDescriptorSetLayout(context.device,descriptor_layouts[i],nullptr);
        descriptor_layouts[i]=VK_NULL_HANDLE;
    }
    vkDestroySampler(context.device,sampler,nullptr);
    sampler=VK_NULL_HANDLE;
    vkDestroySampler(context.device,shadow_sampler,nullptr);
    shadow_sampler=VK_NULL_HANDLE;
    destroyTexture(shadow_map);
    destroyBuffer(shadow_buffer);
    for (auto& texture:textures) destroyTexture(texture);
    destroyBuffer(spot_buffer);
    destroyBuffer(point_buffer);
    destroyBuffer(model_buffer);
    destroyBuffer(scene_buffer);
    for (auto& geometry:geometries) {
        destroyBuffer(geometry.indices);
        destroyBuffer(geometry.vertices);
    }
}

void update(double time) {
    const double delta=previous_time<0 ? 0.0 : std::clamp(time-previous_time,0.0,0.1);
    previous_time=time;
    showControls();
    if (settings.animate_texture) settings.texture_time+=static_cast<float>(delta)*settings.texture_speed;
    if (settings.playing) {
        settings.orbit_time+=delta*settings.orbit_speed;
        settings.jump_time+=delta*settings.jump_frequency;
    }
    updateUniforms();
}

void render(const graphics::internal::FrameData& fd) {
    auto& context=graphics::internal::context;
    checkVk(vkResetCommandBuffer(fd.command_buffer,0),"vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{};
    begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkVk(vkBeginCommandBuffer(fd.command_buffer,&begin),"vkBeginCommandBuffer");
    renderShadowMap(fd.command_buffer);

    VkClearValue clears[2]{};
    clears[0].color={{0.30f,0.49f,0.68f,1.0f}};
    clears[1].depthStencil={1.0f,0};
    VkRenderPassBeginInfo pass{};
    pass.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    pass.renderPass=context.render_pass;
    pass.framebuffer=fd.framebuffer;
    pass.renderArea.extent=context.swapchain_extent;
    pass.clearValueCount=2;
    pass.pClearValues=clears;
    vkCmdBeginRenderPass(fd.command_buffer,&pass,VK_SUBPASS_CONTENTS_INLINE);

    const VkRect2D scene=sceneRectangle();
    VkViewport viewport{};
    viewport.x=static_cast<float>(scene.offset.x);
    viewport.width=static_cast<float>(scene.extent.width);
    viewport.height=static_cast<float>(scene.extent.height);
    viewport.maxDepth=1.0f;
    vkCmdSetViewport(fd.command_buffer,0,1,&viewport);
    vkCmdSetScissor(fd.command_buffer,0,1,&scene);
    vkCmdBindPipeline(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);

    vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipeline_layout,0,1,&scene_set,0,nullptr);
    for (uint32_t i=0; i<settings.models.size(); ++i) {
        const auto set=material_sets[settings.models[i].texture];
        const auto dynamic_offset=static_cast<uint32_t>(i*model_stride);
        vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipeline_layout,1,1,&set,1,&dynamic_offset);
        const PushConstants push{
            i==1 && settings.animate_texture ? static_cast<uint32_t>(settings.texture_effect) : 0u,
            settings.texture_time
        };
        vkCmdPushConstants(fd.command_buffer,pipeline_layout,VK_SHADER_STAGE_FRAGMENT_BIT,
                           0,sizeof(push),&push);
        drawGeometry(fd.command_buffer,settings.models[i].mesh);
    }

    vkCmdEndRenderPass(fd.command_buffer);
    checkVk(vkEndCommandBuffer(fd.command_buffer),"vkEndCommandBuffer");
}

} // namespace application
