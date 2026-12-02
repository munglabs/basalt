#pragma once

#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>

namespace basalt::models::qwen4exp::serve {

// Reserve a region from a cache's tail without forming an out-of-allocation pointer on refusal.
inline bool split_take_region(uintptr_t base, uint64_t bytes, uint64_t& left, uintptr_t& at) {
    if (left > std::numeric_limits<uintptr_t>::max() - base || bytes > left) return false;
    const uintptr_t aligned = (base + left - bytes) & ~(uintptr_t) 255;
    if (aligned < base) return false;
    left = aligned - base;
    at = aligned;
    return true;
}

struct SplitExpertStage {
    const std::vector<int32_t>* residency;
    int64_t first;   // slots from here on are lent, across every layer
};

// CUDA0 reads every layer of the kept chunk. Peers can read retained CUDA0
// experts through set_ring_remote; all other forward sources need RAM.
// Every displaced peer slot also needs RAM for give-back, including duplicates.
template <class InRam>
bool split_experts_backed(int64_t layers, int64_t experts, const std::vector<int32_t>& main,
                          int64_t main_first, const std::vector<SplitExpertStage>& peers, InRam in_ram) {
    if (layers <= 0 || experts <= 0 || main_first < 0 ||
        (uint64_t) layers > std::numeric_limits<std::size_t>::max() / (uint64_t) experts) return false;
    const auto count = (std::size_t) layers * (std::size_t) experts;
    if (main.size() != count) return false;
    for (const auto& p : peers)
        if (!p.residency || p.residency->size() != count || p.first < 0) return false;
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t ex = 0; ex < experts; ++ex) {
            const auto i = (std::size_t) l * (std::size_t) experts + (std::size_t) ex;
            bool needed = main[i] < 0 || main[i] >= main_first;
            for (const auto& p : peers) {
                const auto slot = (*p.residency)[i];
                needed = needed || slot >= p.first;
            }
            if (needed && !in_ram(l, ex)) return false;
        }
    return true;
}

// Successful loans form a prefix. Even a loan with no occupied expert slots may have
// queued buffer writes; settle it, but never touch a stage whose loan has not started.
template <class Stages, class Settle>
bool split_settle_started(const Stages& stages, std::size_t started, Settle settle) {
    bool ok = true;
    for (std::size_t i = 0; i < started; ++i) {
        const bool settled = settle(*stages[i]);
        ok = settled && ok;
    }
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve
