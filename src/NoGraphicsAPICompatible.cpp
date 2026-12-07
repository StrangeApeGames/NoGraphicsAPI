// The Vulkan compatible tier: the same API and model on Vulkan 1.3 GPUs that lack VK_EXT_descriptor_heap,
// VK_EXT_descriptor_buffer, VK_EXT_mesh_shader or shaderFloat16, such as a GTX 10, an RX 5000 or 6000, Arc or Iris Xe.
// NoGraphicsAPI.cpp includes this file inside namespace gpu, and the descriptor and root call sites dispatch here on the
// compatible tier. Address commands and core presentation without present fences reuse NoGraphicsAPI.cpp's own fallbacks.
// See docs/vulkan-support.md.

namespace
{
namespace compatible
{

// The bindings of the device's one descriptor set, and the stages that read them and the root.
constexpr uint32 sampled_texture_binding = 0;
constexpr uint32 storage_texture_binding = 1;
constexpr uint32 sampler_binding = 2;
constexpr VkShaderStageFlags root_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

void append_rejection(char* buffer, size_t buffer_size, const char* name) noexcept
{
    if (!buffer[0]) snprintf(buffer, buffer_size, "missing required Vulkan features:");
    const size_t length = strlen(buffer);
    snprintf(buffer + length, buffer_size - length, "\n  %s", name);
}

// Appends the name of each Vulkan 1.2 descriptor-indexing feature or limit the compatible tier needs that the device lacks.
void note_missing_requirements(const QueriedFeatures& features, const VkPhysicalDeviceVulkan12Properties& limits, const DeviceDesc& desc,
                               char* rejection_reason, size_t rejection_size) noexcept
{
    struct RequiredFeature
    {
        VkBool32 supported;
        const char* name;
    };
    const RequiredFeature descriptor_indexing[]{
        {.supported = features.vulkan12.runtimeDescriptorArray, .name = "runtimeDescriptorArray"},
        {.supported = features.vulkan12.descriptorBindingPartiallyBound, .name = "descriptorBindingPartiallyBound"},
        {.supported = features.vulkan12.descriptorBindingSampledImageUpdateAfterBind, .name = "descriptorBindingSampledImageUpdateAfterBind"},
        {.supported = features.vulkan12.descriptorBindingStorageImageUpdateAfterBind, .name = "descriptorBindingStorageImageUpdateAfterBind"},
        {.supported = features.vulkan12.shaderSampledImageArrayNonUniformIndexing, .name = "shaderSampledImageArrayNonUniformIndexing"},
    };
    for (const RequiredFeature& feature : descriptor_indexing)
    {
        if (feature.supported != VK_TRUE) append_rejection(rejection_reason, rejection_size, feature.name);
    }

    const uint32 textures = desc.compatible_texture_descriptor_capacity;
    const uint32 samplers = desc.compatible_sampler_descriptor_capacity;
    const bool has_room_for_sampled_images =
        limits.maxPerStageDescriptorUpdateAfterBindSampledImages >= textures && limits.maxDescriptorSetUpdateAfterBindSampledImages >= textures;
    const bool has_room_for_storage_images =
        limits.maxPerStageDescriptorUpdateAfterBindStorageImages >= textures && limits.maxDescriptorSetUpdateAfterBindStorageImages >= textures;
    const bool has_room_for_samplers =
        limits.maxPerStageDescriptorUpdateAfterBindSamplers >= samplers && limits.maxDescriptorSetUpdateAfterBindSamplers >= samplers;
    const uint64 descriptors_a_stage_reads = 2ull * textures + samplers;
    const bool has_room_for_every_descriptor = limits.maxPerStageUpdateAfterBindResources >= descriptors_a_stage_reads;
    if (!has_room_for_sampled_images) append_rejection(rejection_reason, rejection_size, "room for the sampled image descriptors");
    if (!has_room_for_storage_images) append_rejection(rejection_reason, rejection_size, "room for the storage image descriptors");
    if (!has_room_for_samplers) append_rejection(rejection_reason, rejection_size, "room for the sampler descriptors");
    if (!has_room_for_every_descriptor) append_rejection(rejection_reason, rejection_size, "room for every descriptor in one stage");
}

void enable_features(QueriedFeatures& features) noexcept
{
    features.vulkan12.runtimeDescriptorArray = VK_TRUE;
    features.vulkan12.descriptorBindingPartiallyBound = VK_TRUE;
    features.vulkan12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    features.vulkan12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    features.vulkan12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
}

// The stand-in for the descriptor heaps, sized by DeviceDesc's compatible capacities. Every binding is update-after-bind,
// so slots can be written while frames that use the set are in flight, and partially bound, so unwritten slots are fine.
Error create_descriptors(Device& device, const DeviceDesc& desc) noexcept
{
    const uint32 textures = desc.compatible_texture_descriptor_capacity;
    const uint32 samplers = desc.compatible_sampler_descriptor_capacity;
    const VkDescriptorSetLayoutBinding bindings[]{
        {
            .binding = sampled_texture_binding,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = textures,
            .stageFlags = root_stages,
        },
        {
            .binding = storage_texture_binding,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = textures,
            .stageFlags = root_stages,
        },
        {
            .binding = sampler_binding,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .descriptorCount = samplers,
            .stageFlags = root_stages,
        },
    };
    constexpr VkDescriptorBindingFlags each_binding = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
    const VkDescriptorBindingFlags binding_flags[]{each_binding, each_binding, each_binding};
    const VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 3,
        .pBindingFlags = binding_flags,
    };
    const VkDescriptorSetLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &binding_flags_info,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    detail::CompatibleDescriptors& descriptors = device.compatible_descriptors;
    Error error = error_from_vk(vkCreateDescriptorSetLayout(device.device, &layout_info, nullptr, &descriptors.layout), "vkCreateDescriptorSetLayout");
    if (error != Error::none) return error;

    const VkDescriptorPoolSize pool_sizes[]{
        {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = textures},
        {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = textures},
        {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = samplers},
    };
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        .maxSets = 1,
        .poolSizeCount = 3,
        .pPoolSizes = pool_sizes,
    };
    error = error_from_vk(vkCreateDescriptorPool(device.device, &pool_info, nullptr, &descriptors.pool), "vkCreateDescriptorPool");
    if (error != Error::none) return error;

    const VkDescriptorSetAllocateInfo set_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptors.pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &descriptors.layout,
    };
    error = error_from_vk(vkAllocateDescriptorSets(device.device, &set_info, &descriptors.set), "vkAllocateDescriptorSets");
    if (error != Error::none) return error;

    const VkPushConstantRange root_address{
        .stageFlags = root_stages,
        .offset = 0,
        .size = sizeof(void*),
    };
    const VkPipelineLayoutCreateInfo pipeline_layout_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &descriptors.layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &root_address,
    };
    return error_from_vk(vkCreatePipelineLayout(device.device, &pipeline_layout_info, nullptr, &descriptors.pipeline_layout), "vkCreatePipelineLayout");
}

// Destroying the pool frees the set.
void destroy_descriptors(Device& device) noexcept
{
    const detail::CompatibleDescriptors& descriptors = device.compatible_descriptors;
    if (descriptors.pipeline_layout) vkDestroyPipelineLayout(device.device, descriptors.pipeline_layout, nullptr);
    if (descriptors.pool) vkDestroyDescriptorPool(device.device, descriptors.pool, nullptr);
    if (descriptors.layout) vkDestroyDescriptorSetLayout(device.device, descriptors.layout, nullptr);
}

TextureDescriptorHeap* create_texture_descriptor_heap(Device* device, uint32 capacity) noexcept
{
    return new TextureDescriptorHeap{
        .state = device,
        .capacity = capacity,
        .compatible_views = new VkImageView[capacity]{},
    };
}

// Null views, of slots never written, are ignored.
void destroy_texture_descriptor_heap(TextureDescriptorHeap* heap) noexcept
{
    for (uint32 index = 0; index < heap->capacity; ++index) vkDestroyImageView(heap->state->device, heap->compatible_views[index], nullptr);
    delete[] heap->compatible_views;
    delete heap;
}

// The slot's last use has completed, as the API requires before a slot is written again, so its old view can go.
void write_texture_descriptor(TextureDescriptorHeap* heap, uint32 index, TextureDescriptorType type, const VkImageViewCreateInfo& view_info) noexcept
{
    Device& device = *heap->state;
    VkImageView& view = heap->compatible_views[index];
    vkDestroyImageView(device.device, view, nullptr);
    assert_vk(vkCreateImageView(device.device, &view_info, nullptr, &view));
    const bool is_sampled = type == TextureDescriptorType::sampled;
    const VkDescriptorImageInfo image_info{
        .imageView = view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = device.compatible_descriptors.set,
        .dstBinding = is_sampled ? sampled_texture_binding : storage_texture_binding,
        .dstArrayElement = index,
        .descriptorCount = 1,
        .descriptorType = is_sampled ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo = &image_info,
    };
    vkUpdateDescriptorSets(device.device, 1, &write, 0, nullptr);
}

SamplerDescriptorHeap* create_sampler_descriptor_heap(Device* device, uint32 capacity) noexcept
{
    return new SamplerDescriptorHeap{
        .state = device,
        .capacity = capacity,
        .compatible_samplers = new VkSampler[capacity]{},
    };
}

// Null samplers, of slots never written, are ignored.
void destroy_sampler_descriptor_heap(SamplerDescriptorHeap* heap) noexcept
{
    for (uint32 index = 0; index < heap->capacity; ++index) vkDestroySampler(heap->state->device, heap->compatible_samplers[index], nullptr);
    delete[] heap->compatible_samplers;
    delete heap;
}

// As for a texture descriptor, the slot's old sampler can go.
void write_sampler_descriptor(SamplerDescriptorHeap* heap, uint32 index, const VkSamplerCreateInfo& sampler_info) noexcept
{
    Device& device = *heap->state;
    VkSampler& sampler = heap->compatible_samplers[index];
    vkDestroySampler(device.device, sampler, nullptr);
    assert_vk(vkCreateSampler(device.device, &sampler_info, nullptr, &sampler));
    const VkDescriptorImageInfo sampler_descriptor{
        .sampler = sampler,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = device.compatible_descriptors.set,
        .dstBinding = sampler_binding,
        .dstArrayElement = index,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = &sampler_descriptor,
    };
    vkUpdateDescriptorSets(device.device, 1, &write, 0, nullptr);
}

// A command buffer on a general queue binds the set for graphics too.
void bind_descriptors(CommandBuffer* commands) noexcept
{
    const detail::CompatibleDescriptors& descriptors = commands->state->compatible_descriptors;
    if (commands->queue_flags & VK_QUEUE_COMPUTE_BIT)
        vkCmdBindDescriptorSets(commands->command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, descriptors.pipeline_layout, 0, 1, &descriptors.set, 0, nullptr);
    if (commands->queue_flags & VK_QUEUE_GRAPHICS_BIT)
        vkCmdBindDescriptorSets(commands->command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, descriptors.pipeline_layout, 0, 1, &descriptors.set, 0, nullptr);
}

void push_root(CommandBuffer* commands, const void* root) noexcept
{
    vkCmdPushConstants(commands->command_buffer, commands->state->compatible_descriptors.pipeline_layout, root_stages, 0, sizeof(root), &root);
}

} // namespace compatible
} // namespace
