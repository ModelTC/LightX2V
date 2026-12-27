import torch


def submanifold_conv3d(op, x):
    import flex_gemm
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d

    flex_gemm.ops.spconv.set_algorithm("masked_implicit_gemm_splitk")
    flex_gemm.ops.spconv.set_hashmap_ratio(2.0)
    kx, ky, kz = op.kernel_size
    cache_key = f"SubMConv3d_neighbor_cache_{kz}x{ky}x{kx}_dilation{op.dilation}"
    cache = x.get_spatial_cache(cache_key)
    output, new_cache = sparse_submanifold_conv3d(x.feats, x.coords, torch.Size([*x.shape, *x.spatial_shape]), op.weight, op.bias, cache, op.dilation)
    if cache is None:
        x.register_spatial_cache(cache_key, new_cache)
    return x.replace(output)
