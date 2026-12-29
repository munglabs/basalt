// src/models/mistral5/prompt_peer.cpp - the second cards' share of prompt layers (prompt_peer.hpp).
#include "models/mistral5/prompt_peer.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

static_assert(PromptPeer::kMaxPromptRows == PromptPath::kMaxChunk, "the peer prompt's host copies follow the prompt chunk");

namespace {

constexpr uint64_t kAlign = 256;
constexpr uint64_t kPeerPromptMiB = 1ull << 20;
constexpr int kPeerPromptTypeMxfp4 = 39;
constexpr uint64_t kPeerPromptHeadroom = 64 * kPeerPromptMiB;   // keep this much of the peer's free VRAM untouched

uint64_t align_up(uint64_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

struct TileLayout {
    int rows = 0;
    uint64_t ids = 0, act = 0, sort = 0, bounds = 0, blk = 0, tok = 0, dst = 0, xq = 0, out = 0;
    uint64_t up_tab = 0, dn_tab = 0, total = 0;
};

TileLayout tile_layout(const Geometry& g, int rows, int layers) {
    TileLayout l;
    l.rows = rows;
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    const int64_t pairs = (int64_t) rows * k;
    uint64_t at = 0;
    const auto take = [&](uint64_t n) {
        at = align_up(at);
        const uint64_t off = at;
        at += n;
        return off;
    };
    l.ids = take((uint64_t) pairs * sizeof(int32_t));
    l.act = take(mx::act_bytes(rows, LT));
    l.sort = take(bk::moe_sort_scratch((int) pairs, NE));
    l.bounds = take((uint64_t) (NE + 1) * sizeof(int32_t));
    l.blk = take((uint64_t) (NE + 1) * sizeof(int32_t));
    l.tok = take((uint64_t) pairs * sizeof(int32_t));
    l.dst = take((uint64_t) pairs * sizeof(int32_t));
    l.xq = take(mx::act_bytes(pairs, F));
    l.out = take((uint64_t) pairs * LT * sizeof(float));
    l.up_tab = take((uint64_t) layers * NE * sizeof(unsigned long long));
    l.dn_tab = take((uint64_t) layers * NE * sizeof(unsigned long long));
    l.total = align_up(at);
    return l;
}

struct DeviceGuard {
    int prev = -1;
    DeviceGuard() { cudaGetDevice(&prev); }
    ~DeviceGuard() {
        if (prev >= 0) cudaSetDevice(prev);
    }
};

}  // namespace

void split_prompt_ids(const int32_t* ids, const uint8_t* owner, int rows, int k, int32_t* main_ids,
                      int32_t* peer_ids) {
    for (int i = 0; i < rows * k; ++i) {
        const int32_t e = ids[i];
        const bool peer = e >= 0 && owner[e] != 0;
        if (main_ids) main_ids[i] = peer ? -1 : e;
        if (peer_ids) peer_ids[i] = peer ? e : -1;
    }
}

struct PromptPeer::Peer {
    // One immutable upload slice per tile until all participating streams have joined.
    int32_t* routes = nullptr;
    static constexpr int kTiles = (kMaxPromptRows + kMinTileRows - 1) / kMinTileRows;
    int32_t expected[kTiles] = {};
    int pending = 0;
    cudaEvent_t ready = nullptr, consumed = nullptr;
    void* stage = nullptr;
    float *values = nullptr, *mapped_values = nullptr;
    int32_t *dest = nullptr, *mapped_dest = nullptr;
    cudaStream_t pull = nullptr;
    int index = -1;
    int device = -1;
    int rows = 0;
    TileLayout lay;
    cudaStream_t stream = nullptr;
    uint8_t* mem = nullptr;
    uint64_t bytes = 0;
    int32_t* ids = nullptr;
    void* act = nullptr;
    void* sort = nullptr;
    ExpertBufs bufs;
    void* xq = nullptr;
    float* out = nullptr;
    unsigned long long* up_tab = nullptr;
    unsigned long long* dn_tab = nullptr;
    bool ok = false;
};

PromptPeer::PromptPeer() = default;

PromptPeer::~PromptPeer() { close(); }

void PromptPeer::close() {
    if (lat_h_) cudaFreeHost(lat_h_);
    if (ids_h_) cudaFreeHost(ids_h_);
    if (ids_main_h_) cudaFreeHost(ids_main_h_);
    if (ids_tile_h_) cudaFreeHost(ids_tile_h_);
    lat_h_ = nullptr;
    ids_h_ = nullptr;
    ids_main_h_ = nullptr;
    ids_tile_h_ = nullptr;
    for (int b = 0; b < 2; ++b) {
        if (out_h_[b]) cudaFreeHost(out_h_[b]);
        if (dst_h_[b]) cudaFreeHost(dst_h_[b]);
        out_h_[b] = nullptr;
        dst_h_[b] = nullptr;
        out_map_[b] = nullptr;
        dst_map_[b] = nullptr;
        if (scat_ev_[b]) cudaEventDestroy(scat_ev_[b]);
        scat_ev_[b] = nullptr;
        scat_live_[b] = false;
    }
    if (scatter_) cudaStreamDestroy(scatter_);
    scatter_ = nullptr;
    for (auto& p : peers_) {
        if (!p) continue;
        DeviceGuard guard;
        if (p->pull) cudaStreamDestroy(p->pull);
        if (p->consumed) cudaEventDestroy(p->consumed);
        if (p->device >= 0) cudaSetDevice(p->device);
        if (p->ready) cudaEventDestroy(p->ready);
        if (p->stream) cudaStreamSynchronize(p->stream);
        if (p->routes) cudaFreeHost(p->routes);
        if (p->stage) cudaFreeHost(p->stage);
        if (p->mem) cudaFree(p->mem);
        if (p->stream) cudaStreamDestroy(p->stream);
        p.reset();
    }
    peers_.clear();
}

bool PromptPeer::open(const Mistral5Model& m, std::string& err) {
    g_ = m.geo();
    main_device_ = m.device();
    main_layers_ = g_.n_moe;
    n_layers_ = std::max(1, (int) m.pack().experts.size());
    core::ExpertTier* tier = m.tier();
    if (!tier) return true;
    const auto& tpeers = tier->peers();
    if (tpeers.empty() || tier->peer_homes() <= 0) return true;

    DeviceGuard guard;
    peers_.resize(tpeers.size());
    int any_open = 0, max_tile = 0;
    for (size_t c = 0; c < tpeers.size(); ++c) {
        auto p = std::make_unique<Peer>();
        p->index = (int) c;
        p->device = tpeers[c]->device();
        if (cudaSetDevice(p->device) != cudaSuccess) {
            basalt::log::warn("basalt mistral5", "prompt rows: CUDA%d cannot be selected; the card keeps staging its experts",
                              p->device);
            continue;
        }
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, p->device);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, p->device);
        if (!core::cuda_cc_is_ours(major, minor)) {
            basalt::log::info("basalt mistral5",
                              "prompt rows: CUDA%d is sm_%d%d, the prompt kernels run on %s only; the card keeps staging its experts",
                              p->device, major, minor, core::cuda_cc_name().c_str());
            continue;
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::warn("basalt mistral5", "prompt rows: cannot query CUDA%d's free memory; the card keeps staging its experts",
                              p->device);
            continue;
        }
        // Try the widest tile that fits beside the headroom; the peer keeps its remaining free VRAM for decode.
        for (int tile : {kMaxTileRows, 1024, kMinTileRows}) {
            const TileLayout lay = tile_layout(g_, tile, n_layers_);
            if ((uint64_t) free_b < lay.total + kPeerPromptHeadroom) continue;
            if (cudaMalloc(&p->mem, (size_t) lay.total) != cudaSuccess) {
                cudaGetLastError();
                p->mem = nullptr;
                continue;
            }
            if (cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking) != cudaSuccess) {
                cudaGetLastError();
                cudaFree(p->mem);
                p->mem = nullptr;
                p->stream = nullptr;
                continue;
            }
            p->rows = tile;
            p->lay = lay;
            p->bytes = lay.total;
            uint8_t* base = p->mem;
            p->ids = reinterpret_cast<int32_t*>(base + lay.ids);
            p->act = base + lay.act;
            p->sort = base + lay.sort;
            p->bufs.bounds = reinterpret_cast<int32_t*>(base + lay.bounds);
            p->bufs.blk = reinterpret_cast<int32_t*>(base + lay.blk);
            p->bufs.tok = reinterpret_cast<int32_t*>(base + lay.tok);
            p->bufs.dst = reinterpret_cast<int32_t*>(base + lay.dst);
            p->bufs.sort_scr = base + lay.sort;
            p->xq = base + lay.xq;
            p->bufs.xq_h = p->xq;
            p->out = reinterpret_cast<float*>(base + lay.out);
            p->up_tab = reinterpret_cast<unsigned long long*>(base + lay.up_tab);
            p->dn_tab = reinterpret_cast<unsigned long long*>(base + lay.dn_tab);
            cudaMemsetAsync(p->up_tab, 0, (size_t) n_layers_ * g_.n_expert * sizeof(unsigned long long), p->stream);
            cudaMemsetAsync(p->dn_tab, 0, (size_t) n_layers_ * g_.n_expert * sizeof(unsigned long long), p->stream);
            if (cudaStreamSynchronize(p->stream) != cudaSuccess) {
                cudaGetLastError();
                cudaFree(p->mem);
                cudaStreamDestroy(p->stream);
                p->mem = nullptr;
                p->stream = nullptr;
                continue;
            }
            p->ok = true;
            any_open++;
            max_tile = std::max(max_tile, tile);
            basalt::log::info("basalt mistral5",
                              "prompt rows: CUDA%d computes its block's prompt experts in tiles of %d rows (%.0f MiB of buffers, "
                              "%.0f MiB free on the card)",
                              p->device, tile, (double) lay.total / kPeerPromptMiB, (double) free_b / kPeerPromptMiB);
            break;
        }
        if (!p->ok) {
            basalt::log::warn("basalt mistral5",
                              "prompt rows: CUDA%d has no room for the prompt tile buffers (%.0f MiB free); the card keeps staging its experts",
                              p->device, (double) free_b / kPeerPromptMiB);
        }
        peers_[c] = std::move(p);
    }
    if (!any_open) return true;

    // The main card's scatter stream and the page-locked staging the peers copy through.
    if (cudaSetDevice(main_device_) != cudaSuccess || cudaStreamCreateWithFlags(&scatter_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&scat_ev_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&scat_ev_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        close();
        err = "cannot create the peer prompt's scatter stream";
        return false;
    }
    const int k = g_.n_used, LT = g_.n_latent;
    const size_t lat_bytes = mx::act_bytes(kMaxPromptRows, LT);
    const size_t ids_bytes = (size_t) kMaxPromptRows * k * sizeof(int32_t);
    const size_t out_bytes = (size_t) max_tile * k * LT * sizeof(float);
    const size_t dst_bytes = (size_t) max_tile * k * sizeof(int32_t);
    bool ok = cudaHostAlloc((void**) &lat_h_, lat_bytes, cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc((void**) &ids_h_, ids_bytes, cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc((void**) &ids_main_h_, ids_bytes, cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc((void**) &ids_tile_h_, dst_bytes, cudaHostAllocPortable) == cudaSuccess;
    for (int b = 0; b < 2 && ok; ++b) {
        ok = cudaHostAlloc((void**) &out_h_[b], out_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
             cudaHostAlloc((void**) &dst_h_[b], dst_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
             cudaHostGetDevicePointer((void**) &out_map_[b], out_h_[b], 0) == cudaSuccess &&
             cudaHostGetDevicePointer((void**) &dst_map_[b], dst_h_[b], 0) == cudaSuccess;
    }
    if (!ok) {
        cudaGetLastError();
        close();
        basalt::log::warn("basalt mistral5", "prompt rows: cannot pin the host staging; the peers keep staging their experts");
        return true;
    }
    for (auto& p : peers_) {
        if (!p || !p->ok) continue;
        DeviceGuard guard;
        if (cudaSetDevice(p->device) != cudaSuccess ||
            cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaSetDevice(main_device_) != cudaSuccess ||
            cudaStreamCreateWithFlags(&p->pull, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&p->consumed, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        const size_t pairs = (size_t) p->rows * k;
        const size_t bytes = pairs * (LT * sizeof(float) + sizeof(int32_t));
        void* mapped = nullptr;
        if (cudaHostAlloc(&p->stage, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&mapped, p->stage, 0) != cudaSuccess ||
            cudaHostAlloc((void**) &p->routes, ids_bytes + Peer::kTiles * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            p->routes = nullptr;
            continue;
        }
        p->values = static_cast<float*>(p->stage);
        p->mapped_values = static_cast<float*>(mapped);
        p->dest = reinterpret_cast<int32_t*>(p->values + pairs * LT);
        p->mapped_dest = reinterpret_cast<int32_t*>(p->mapped_values + pairs * LT);
        basalt::log::info("basalt mistral5", "prompt rows: CUDA%d stages compact tiles asynchronously", p->device);
    }
    max_tile_ = max_tile;
    basalt::log::info("basalt mistral5", "prompt rows: %d of %zu second cards compute their own prompt expert rows",
                      any_open, tpeers.size());
    return true;
}

bool PromptPeer::any() const {
    for (const auto& p : peers_)
        if (p && p->ok) return true;
    return false;
}

bool PromptPeer::active(int card) const {
    return card >= 0 && (size_t) card < peers_.size() && peers_[(size_t) card] && peers_[(size_t) card]->ok;
}

int PromptPeer::tile_rows(int card) const {
    return active(card) ? peers_[(size_t) card]->rows : 0;
}

uint64_t PromptPeer::device_bytes() const {
    uint64_t n = 0;
    for (const auto& p : peers_)
        if (p && p->ok) n += p->bytes;
    return n;
}

bool PromptPeer::copy_inputs(const void* planes, int32_t* ids_dev, int rows, cudaStream_t st, std::string& err) {
    if (rows <= 0) return true;
    if (rows > kMaxPromptRows) {
        err = "peer prompt rows past the chunk's host copy";
        return false;
    }
    const int k = g_.n_used, LT = g_.n_latent;
    if (cudaMemcpyAsync(lat_h_, planes, mx::act_bytes(rows, LT), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(ids_h_, ids_dev, (size_t) rows * k * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot copy the prompt rows to the host for the second cards";
        return false;
    }
    return true;
}

bool PromptPeer::upload_main_ids(int32_t* ids_dev, int rows, const uint8_t* owner, cudaStream_t st, std::string& err) {
    if (rows <= 0) return true;
    const int NE = g_.n_expert, k = g_.n_used;
    const int n = rows * k;
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids_h_[i];
        ids_main_h_[i] = (e >= 0 && e < NE && owner[e] != 0) ? -1 : e;
    }
    if (cudaMemcpyAsync(ids_dev, ids_main_h_, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot send the main card's share of the prompt choices";
        return false;
    }
    return true;
}

bool PromptPeer::sync_tables(core::ExpertTier& tier, const std::vector<std::vector<uint8_t>>& owner,
                             std::string& err) {
    if (!any() || owner.empty()) return true;
    const int NE = g_.n_expert;
    bk::NativeExpertLayout L = bk::native_expert_layout(kPeerPromptTypeMxfp4, kPeerPromptTypeMxfp4, g_.n_latent, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int layers = (int) owner.size();
    if (layers > n_layers_) {
        err = "the prompt has more MoE layers than the second card's expert tables";
        return false;
    }
    std::vector<unsigned long long> up(NE), dn(NE);
    for (size_t c = 0; c < peers_.size(); ++c) {
        if (!active((int) c)) continue;
        for (int l = 0; l < layers; ++l) {
            const auto& row = owner[(size_t) l];
            if (std::find(row.begin(), row.end(), c + 1) == row.end()) continue;
            std::fill(up.begin(), up.end(), 0);
            std::fill(dn.begin(), dn.end(), 0);
            for (int e = 0; e < NE; ++e) {
                if ((size_t) e >= row.size() || row[(size_t) e] != c + 1) continue;
                const auto src = tier.locate(l, e);
                if (!src.peer || tier.home_card(l, e) != (int) c) {
                    err = "prompt expert has no matching peer home";
                    return false;
                }
                up[e] = (unsigned long long) (uintptr_t) src.peer;
                dn[e] = (unsigned long long) (uintptr_t) (src.peer + L.down_off);
            }
            DeviceGuard guard;
            if (cudaSetDevice(peers_[c]->device) != cudaSuccess ||
                cudaMemcpyAsync(peers_[c]->up_tab + (size_t) l * NE, up.data(),
                                (size_t) NE * sizeof(unsigned long long), cudaMemcpyHostToDevice, peers_[c]->stream) !=
                    cudaSuccess ||
                cudaMemcpyAsync(peers_[c]->dn_tab + (size_t) l * NE, dn.data(),
                                (size_t) NE * sizeof(unsigned long long), cudaMemcpyHostToDevice, peers_[c]->stream) !=
                    cudaSuccess ||
                cudaStreamSynchronize(peers_[c]->stream) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot upload the second card's prompt expert tables";
                return false;
            }
        }
    }
    return true;
}

bool PromptPeer::run_peers(int layer, int rows, const std::vector<uint8_t>& owners, float* out, cudaStream_t st,
                           std::string& err) {
    bool ok = true;
    for (size_t c = 0; c < peers_.size(); ++c) {
        if (std::find(owners.begin(), owners.end(), c + 1) == owners.end()) continue;
        if (!run_layer(layer, (int) c, rows, owners.data(), out, st, err)) {
            ok = false;
            break;
        }
    }
    // Join even on an enqueue failure: lat_h_ and the output belong to the next layer after return.
    DeviceGuard guard;
    for (auto& p : peers_) {
        if (!p || !p->pending) continue;
        const bool computed = cudaSetDevice(p->device) == cudaSuccess && cudaStreamSynchronize(p->stream) == cudaSuccess;
        const bool copied = cudaSetDevice(main_device_) == cudaSuccess && cudaStreamSynchronize(p->pull) == cudaSuccess;
        if (!computed || !copied) {
            err = "staged peer prompt scatter failed";
            ok = false;
        } else if (ok) {
            const int32_t* counts = p->routes + (size_t) kMaxPromptRows * g_.n_used;
            if (!std::equal(counts, counts + p->pending, p->expected)) {
                err = "staged peer prompt sort count differs from split";
                ok = false;
            }
        }
        p->pending = 0;
    }
    return ok;
}

bool PromptPeer::run_layer(int layer, int card, int rows, const uint8_t* owner, float* out, cudaStream_t main_st,
                           std::string& err) {
    if (!active(card) || rows <= 0) return true;
    if (rows > kMaxPromptRows) {
        err = "peer prompt rows past the host copy";
        return false;
    }
    Peer& p = *peers_[(size_t) card];
    const int NE = g_.n_expert, k = g_.n_used, LT = g_.n_latent;
    DeviceGuard guard;
    // DeviceGuard restores the caller's device on every return; inside, the loop switches per tile.
    if (cudaSetDevice(p.device) != cudaSuccess) {
        err = "cannot select the second card for prompt rows";
        return false;
    }
    int last_buf = -1;
    int seq = 0;
    for (int r0 = 0; r0 < rows; r0 += p.rows) {
        const int n = std::min(p.rows, rows - r0);
        int32_t* routes = p.routes ? p.routes + (size_t) r0 * k : ids_tile_h_;
        int count = 0;
        for (int i = 0; i < n * k; ++i) {
            const int32_t e = ids_h_[(size_t) r0 * k + i];
            routes[i] = peer_prompt_id(e, NE, owner, card);
            count += routes[i] >= 0;
        }
        if (count <= 0) continue;
        if (p.routes) p.expected[p.pending++] = count;
        const int buf = seq++ & 1;
        // Reuse of the mapped output buffer waits for its previous scatter to finish.
        if (!p.routes && scat_live_[buf]) {
            if (cudaEventSynchronize(scat_ev_[buf]) != cudaSuccess) {
                cudaGetLastError();
                err = "the prompt scatter did not finish";
                return false;
            }
            scat_live_[buf] = false;
        }
        // The main card already produced these MXFP8 rows. Preserve both planes byte for byte;
        // scales follow all codes in the chunk on the host, but only n rows on the peer.
        const size_t start = (size_t) r0 * LT, codes = (size_t) n * LT;
        const auto* scales = lat_h_ + (size_t) rows * LT;
        if (cudaMemcpyAsync(p.act, lat_h_ + start, codes, cudaMemcpyHostToDevice, p.stream) != cudaSuccess ||
            cudaMemcpyAsync(static_cast<uint8_t*>(p.act) + codes, scales + start / 32, codes / 32,
                            cudaMemcpyHostToDevice, p.stream) != cudaSuccess ||
            cudaMemcpyAsync(p.ids, routes, (size_t) n * k * sizeof(int32_t), cudaMemcpyHostToDevice, p.stream) !=
                cudaSuccess) {
            cudaGetLastError();
            err = "cannot send the prompt rows to the second card";
            return false;
        }
        expert_products(g_, p.bufs, p.up_tab + (size_t) layer * NE, p.dn_tab + (size_t) layer * NE, p.act, n, p.ids, n,
                        (int64_t) n * k, p.out, p.stream, false, false, nullptr, true);
        if (p.routes) {
            // Compute the next tile while the main card scatters its predecessor. Only the
            // outbound DMA reuses the pinned buffer; different peers never share that buffer.
            int32_t* counts = p.routes + (size_t) kMaxPromptRows * k;
            if (cudaMemcpyAsync(counts + p.pending - 1, p.bufs.bounds + NE, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, p.stream) != cudaSuccess) {
                err = "cannot read the peer prompt sort count";
                return false;
            }
            if ((p.pending > 1 && cudaStreamWaitEvent(p.stream, p.consumed, 0) != cudaSuccess) ||
                cudaMemcpyAsync(p.dest, p.bufs.dst, (size_t) count * sizeof(int32_t), cudaMemcpyDeviceToHost, p.stream) != cudaSuccess ||
                cudaMemcpyAsync(p.values, p.out, (size_t) count * LT * sizeof(float), cudaMemcpyDeviceToHost, p.stream) != cudaSuccess ||
                cudaEventRecord(p.ready, p.stream) != cudaSuccess || cudaSetDevice(main_device_) != cudaSuccess ||
                cudaStreamWaitEvent(p.pull, p.ready, 0) != cudaSuccess) {
                err = "cannot wait for the peer prompt tile";
                return false;
            }
            bk::scatter_rows_f32(p.mapped_values, out + (size_t) r0 * k * LT, p.mapped_dest, count, LT, p.pull, nullptr);
            if (cudaEventRecord(p.consumed, p.pull) != cudaSuccess || cudaSetDevice(p.device) != cudaSuccess) {
                err = "cannot release the peer prompt tile";
                return false;
            }
            continue;
        }
        int32_t bounds_last = 0;
        if (cudaMemcpyAsync(&bounds_last, p.bufs.bounds + NE, sizeof(int32_t), cudaMemcpyDeviceToHost, p.stream) != cudaSuccess ||
            cudaMemcpyAsync(dst_h_[buf], p.bufs.dst, (size_t) count * sizeof(int32_t), cudaMemcpyDeviceToHost, p.stream) !=
                cudaSuccess ||
            cudaMemcpyAsync(out_h_[buf], p.out, (size_t) count * LT * sizeof(float), cudaMemcpyDeviceToHost, p.stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(p.stream) != cudaSuccess) {
            cudaGetLastError();
            err = "the second card's prompt expert products did not finish";
            return false;
        }
        if (bounds_last != count) {
            err = "the second card's prompt sort count differs from the split (" + std::to_string(bounds_last) + " vs " +
                  std::to_string(count) + ")";
            return false;
        }
        for (int i = 0; i < count; ++i) dst_h_[buf][i] += r0 * k;   // the tile's pairs to the chunk's pair rows
        if (cudaSetDevice(main_device_) != cudaSuccess) {
            err = "cannot select the main card after the second card's prompt rows";
            return false;
        }
        bk::scatter_rows_f32(out_map_[buf], out, dst_map_[buf], count, LT, scatter_, nullptr);
        if (cudaEventRecord(scat_ev_[buf], scatter_) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot record the prompt scatter";
            return false;
        }
        scat_live_[buf] = true;
        last_buf = buf;
        if (cudaSetDevice(p.device) != cudaSuccess) {
            err = "cannot return to the second card for prompt rows";
            return false;
        }
    }
    // The main card's combine reads every scattered row in the next kernel on `main_st`: let every scatter land first.
    if (last_buf >= 0) {
        if (cudaSetDevice(main_device_) != cudaSuccess || cudaStreamSynchronize(scatter_) != cudaSuccess) {
            cudaGetLastError();
            err = "the prompt scatter did not finish";
            return false;
        }
        scat_live_[0] = scat_live_[1] = false;
        (void) main_st;
    }
    return true;
}

}  // namespace basalt::models::mistral5
