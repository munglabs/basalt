#pragma once

#include "basalt/kernels/cpu/mxfp4_avx512.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// Convert only the down slice of a device home before it can be copied or exchanged. The caller owns the
/// current device and drains its per-thread stream before publishing the tier. One staging slice per worker.
inline cudaError_t permute_device_down(uint8_t* down, int width, int inner, std::vector<uint8_t>& stage) {
    if (!down || !kernels::cpu::mxfp4_sparse_down_fits(width, inner)) return cudaErrorInvalidValue;
    stage.resize((size_t) width * (inner / 32) * 17u);
    cudaError_t rc = cudaMemcpyAsync(stage.data(), down, stage.size(), cudaMemcpyDeviceToHost, cudaStreamPerThread);
    if (rc != cudaSuccess) return rc;
    rc = cudaStreamSynchronize(cudaStreamPerThread);
    if (rc != cudaSuccess) return rc;
    kernels::cpu::mxfp4_permute_down_colmajor(stage.data(), width, inner);
    rc = cudaMemcpyAsync(down, stage.data(), stage.size(), cudaMemcpyHostToDevice, cudaStreamPerThread);
    return rc == cudaSuccess ? cudaStreamSynchronize(cudaStreamPerThread) : rc;
}

}  // namespace basalt::core
