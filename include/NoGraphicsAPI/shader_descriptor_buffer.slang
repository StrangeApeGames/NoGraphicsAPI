// The descriptor-buffer path's bindings, which shader.slang imports. Being a module, it is declared once however many of
// a shader's modules include shader.slang.

// Separate bindings preserve the public texture index namespace without requiring mutable descriptors.
[[vk::binding(0, 1)]] __DynamicResource<__DynamicResourceKind.General> gpu_sampled_images[];
[[vk::binding(0, 2)]] __DynamicResource<__DynamicResourceKind.General> gpu_storage_images[];
[[vk::binding(0, 3)]] __DynamicResource<__DynamicResourceKind.Sampler> gpu_samplers[];

[ForceInline]
T gpu_texture<T : IOpaqueDescriptor>(uint index)
{
    if (T.descriptorAccess == DescriptorAccess.Read)
        return gpu_sampled_images[NonUniformResourceIndex(index)].asOpaqueDescriptor<T>();
    else
        return gpu_storage_images[NonUniformResourceIndex(index)].asOpaqueDescriptor<T>();
}

[ForceInline]
T gpu_sampler<T : IOpaqueDescriptor = SamplerState>(uint index)
{
    return gpu_samplers[NonUniformResourceIndex(index)].asOpaqueDescriptor<T>();
}
