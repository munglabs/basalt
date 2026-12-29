// src/models/mistral5/prompt_peer.hpp - the routed experts' prompt rows on the second cards (--gpu-mode peer).
//
// Multiple peers can share a layer. Each computes only the prompt pairs assigned to its own experts, with the same
// W4A8 MXFP8 products as the main card, and returns its pair rows. The main card still routes, combines and runs all dense
// blocks and state; it computes the pairs whose expert it holds (or stages RAM/file experts as before).
#pragma once

#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
}

namespace basalt::models::mistral5 {

class Mistral5Model;

/// A peer tile receives only experts resident on that card, never another peer's addresses.
inline int32_t peer_prompt_id(int32_t e, int experts, const uint8_t* owner, int card) {
    return e >= 0 && e < experts && owner[e] == card + 1 ? e : -1;
}

/// Split one layer's choices [rows][k]: pairs whose expert is owned by the peer go to `peer_ids`, the others to
/// `main_ids`; a pair that belongs to neither side is written as -1. Missing (`nullptr`) arrays are skipped.
void split_prompt_ids(const int32_t* ids, const uint8_t* owner, int rows, int k, int32_t* main_ids,
                      int32_t* peer_ids);

/// Runs the peer cards' shares of prompt layers. One instance per model: buffers are opened once, after the expert tier
/// is placed. A peer that cannot run this build's prompt kernels (or lacks room) stays inactive and the prompt path keeps
/// staging its experts on the main card.
class PromptPeer {
public:
    static constexpr int kMaxTileRows = 2048;   // pairs of rows a peer computes at a time
    static constexpr int kMinTileRows = 512;
    static constexpr int kMaxPromptRows = 16384;   // PromptPath::kMaxChunk; asserted in prompt_peer.cpp

    PromptPeer();
    ~PromptPeer();
    PromptPeer(const PromptPeer&) = delete;
    PromptPeer& operator=(const PromptPeer&) = delete;

    /// Opens each peer card with the W4A8 prompt kernels and, where room allows, tile buffers. Returns true also when
    /// no peer can take prompt rows (the reason is logged); false only on a host allocation failure.
    bool open(const Mistral5Model& m, std::string& err);
    bool any() const;
    bool active(int card) const;
    int tile_rows(int card) const;
    uint64_t device_bytes() const;
    void close();

    /// Synchronizes `st`, copies the layer's MXFP8 codes and block scales and choices [rows][k] to the host, and writes
    /// the main card's share of built_ids to `ids_dev` on `st`.
    bool copy_inputs(const void* planes, int32_t* ids_dev, int rows, cudaStream_t st, std::string& err);
    bool upload_main_ids(int32_t* ids_dev, int rows, const uint8_t* owner, cudaStream_t st, std::string& err);

    /// Uploads each active peer's expert blob tables for `owner` [layer][expert] (0 = main, otherwise peer index + 1).
    bool sync_tables(core::ExpertTier& tier, const std::vector<std::vector<uint8_t>>& owner, std::string& err);

    /// Join all staged scatters before the main card combines the expert pairs.
    bool run_peers(int layer, int rows, const std::vector<uint8_t>& owners, float* out, cudaStream_t st,
                   std::string& err);

private:
    bool run_layer(int layer, int card, int rows, const uint8_t* owner, float* out, cudaStream_t main_st,
                   std::string& err);

    struct Peer;

    int main_device_ = -1;
    int main_layers_ = 0;
    int n_layers_ = 0;
    Geometry g_{};
    std::vector<std::unique_ptr<Peer>> peers_;
    cudaStream_t scatter_ = nullptr;
    cudaEvent_t scat_ev_[2] = {};
    bool scat_live_[2] = {false, false};
    float* out_h_[2] = {};
    int32_t* dst_h_[2] = {};
    float* out_map_[2] = {};
    int32_t* dst_map_[2] = {};
    uint8_t* lat_h_ = nullptr;
    int32_t* ids_h_ = nullptr;
    int32_t* ids_main_h_ = nullptr;
    int32_t* ids_tile_h_ = nullptr;
    int max_tile_ = 0;
};

}  // namespace basalt::models::mistral5
