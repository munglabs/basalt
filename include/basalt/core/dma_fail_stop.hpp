#pragma once

#include <cstdio>
#include <cstdlib>

namespace basalt::core {

/// An unsuccessful fence cannot establish that DMA has stopped touching its buffers.
/// Terminate without destructors rather than release or reuse those buffers.
inline void require_dma_drained(bool drained, const char* context) {
    if (drained) return;
    std::fprintf(stderr, "basalt: fatal %s: DMA completion uncertain; terminating without teardown\n", context);
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

}  // namespace basalt::core
