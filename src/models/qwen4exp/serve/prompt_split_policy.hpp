#pragma once

#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>
#include <string>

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

enum class SplitPositions { Ready, Declined, Error };

// Cleanup also runs during exception unwinding. A failure must stop the process
// before callers can release storage still referenced by peer work or tables.
template <class Stages, class Ops>
void split_clear_positions(const Stages& stages, Ops& ops) {
    if (stages.empty()) return;
    auto checked = [&](int code, int dev, const char* action) {
        if (code != 0)
            ops.fail_closed("peer image positions: CUDA" + std::to_string(dev) + " " + action + ": " + ops.describe(code));
    };
    int previous = -1;
    checked(ops.get_device(previous), -1, "getting current device for unselect");
    for (const auto& st : stages) {
        checked(ops.set_device(st->dev), st->dev, "unselect device selection");
        checked(ops.synchronize(), st->dev, "unselect synchronization");
        checked(ops.clear(*st), st->dev, "clearing table");
    }
    checked(ops.set_device(previous), previous, "restoring device after unselect");
}

template <class Restore>
struct SplitPeerRestore {
    Restore restore;
    ~SplitPeerRestore() noexcept { restore(); }
};
template <class Restore>
SplitPeerRestore(Restore) -> SplitPeerRestore<Restore>;

template <class Read>
bool split_read_positions(SplitPositions positions, bool& no_split, Read read) {
    no_split = positions == SplitPositions::Declined;
    if (positions == SplitPositions::Error) return false;
    return read();
}

// An upload may have queued work even when it reports failure. Keep its source alive
// until every touched device is quiet; no request may dispatch after an error.
template <class Stages, class Ops>
SplitPositions split_upload_positions(const Stages& stages, Ops& ops, std::string& error) {
    int previous = -1;
    std::size_t touched = 0;
    auto record = [&](int code, int dev, const char* action) {
        if (code == 0) return true;
        if (!error.empty()) error += "; ";
        error += "peer image positions: CUDA" + std::to_string(dev) + " " + action + ": " + ops.describe(code);
        return false;
    };
    auto failed = [&]() {
        bool quiet = true;
        for (std::size_t i = 0; i < touched; ++i) {
            const int dev = stages[i]->dev;
            if (!record(ops.set_device(dev), dev, "cleanup device selection")) {
                quiet = false;
                continue;
            }
            if (!record(ops.synchronize(), dev, "cleanup synchronization")) {
                quiet = false;
                continue;
            }
            if (!record(ops.clear(*stages[i]), dev, "clearing table")) quiet = false;
        }
        if (previous < 0 || !record(ops.set_device(previous), previous, "restoring device")) quiet = false;
        if (!quiet) ops.fail_closed(error);
        return SplitPositions::Error;
    };
    if (!record(ops.get_device(previous), -1, "getting current device")) return failed();
    for (const auto& st : stages) {
        ++touched;   // selection itself can fail after earlier devices have uploaded
        if (!record(ops.set_device(st->dev), st->dev, "device selection") ||
            !record(ops.synchronize(), st->dev, "synchronization") ||
            !record(ops.upload(*st), st->dev, "upload") ||
            !record(ops.wait_upload(), st->dev, "upload synchronization")) return failed();
    }
    for (const auto& st : stages) {
        if (!record(ops.set_device(st->dev), st->dev, "table device selection") ||
            !record(ops.select(*st), st->dev, "table selection")) return failed();
    }
    if (!record(ops.set_device(previous), previous, "restoring device")) return failed();
    return SplitPositions::Ready;
}

// Copy the complete slot range, including cells before the segment that pooled keys may read.
// A released range's negative shift cannot reconstruct its earlier image positions.
inline bool split_positions(const std::vector<int32_t>& source, int64_t cells, int64_t offset,
                            int64_t begin, int64_t end, std::vector<int32_t>& out) {
    if (cells <= 64 || cells > INT32_MAX || source.size() % 3 != 0 ||
        (uint64_t) cells > source.size() / 3 || begin < 0 || end < begin || end > cells - 64 ||
        offset < 0 || offset > (int64_t) (source.size() / 3) - cells) return false;
    out.resize((std::size_t) cells * 3);
    for (int64_t c = 0; c < cells; ++c) {
        const int64_t from = c + offset;
        for (int axis = 0; axis < 3; ++axis)
            out[(std::size_t) c * 3 + axis] = source[(std::size_t) from * 3 + axis];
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
