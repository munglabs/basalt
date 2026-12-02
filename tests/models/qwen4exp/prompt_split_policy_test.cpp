#include "models/qwen4exp/serve/prompt_split_policy.hpp"

#include <cstdio>
#include <vector>

using basalt::models::qwen4exp::serve::split_experts_backed;
using basalt::models::qwen4exp::serve::SplitExpertStage;
using basalt::models::qwen4exp::serve::split_take_region;
using basalt::models::qwen4exp::serve::split_settle_started;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
        if (!ok) ++failures;
    };
    // Representative complement: primary-resident pairs are excluded, then the
    // funded loan tail is added back. Ordinary peer copies stay in the complement.
    constexpr int64_t layers = 48, experts = 256;
    std::vector<int32_t> main((size_t) (layers * experts), -1);
    std::vector<int32_t> peer(main.size(), -1), peer2(main.size(), -1);
    std::vector<bool> ram(main.size(), true);
    constexpr int64_t main_first = 48 * 64, peer_first = 48 * 32;
    for (int64_t l = 0; l < layers; ++l) {
        for (int64_t e = 0; e < 96; ++e) {
            const size_t i = (size_t) (l * experts + e);
            main[i] = (int32_t) (e < 64 ? l * 64 + e : main_first + l * 32 + e - 64);
            ram[i] = main[i] >= main_first;
        }
        for (int64_t e = 96; e < 160; ++e)
            peer[(size_t) (l * experts + e)] =
                (int32_t) (e < 128 ? l * 32 + e - 96 : peer_first + l * 32 + e - 128);
    }
    std::vector<SplitExpertStage> peers = {{&peer, peer_first}, {&peer2, 8}};
    auto backed = [&]() {
        return split_experts_backed(layers, experts, main, main_first, peers,
                                   [&](int64_t l, int64_t e) { return ram[(size_t) (l * experts + e)]; });
    };
    check(backed(), "production complement admits without retained primary experts in RAM");
    // A retained primary expert is a valid remote forward source in any peer's
    // layer range. An unloaned peer duplicate does not introduce a host read.
    peer[0] = 0;
    check(backed(), "retained main / unloaned peer duplicate needs no RAM");
    peer[0] = (int32_t) peer_first;
    check(!backed(), "retained main / lent peer duplicate without RAM declines");
    ram[0] = true;
    check(backed(), "retained main / lent peer duplicate with RAM admits");
    peer2[1] = 8;
    check(!backed(), "a later peer's displaced duplicate also requires RAM");
    ram[1] = true;
    check(backed(), "all peers' displaced duplicates backed");
    peer2[1] = -1;
    ram[1] = false;
    bool all_missing_decline = true;
    for (size_t i = 0; i < ram.size(); ++i) {
        if (!ram[i]) continue;
        ram[i] = false;
        all_missing_decline = !backed() && all_missing_decline;
        ram[i] = true;
    }
    check(all_missing_decline, "every required missing expert declines, including main and peer tails");
    check(backed(), "plan admits before a backing change");
    ram.back() = false;
    check(!backed(), "pre-loan recheck declines if backing disappears after planning");
    ram.back() = true;
    // Main lend clears the live table; the cache's own slot table is stale for
    // this purpose. The same complement remains sufficient after that mutation.
    for (auto& slot : main) if (slot >= main_first) slot = -1;
    check(backed(), "post-main-loan residency mutation remains backed");
    main[2] = -1;
    check(!backed(), "new main miss after admission requires RAM on recheck");
    main[2] = 2;
    peer[3] = (int32_t) peer_first;
    check(!backed(), "pending peer landing into loan tail is caught by recheck");
    peer[3] = -1;
    peer[0] = -1;
    ram[0] = false;
    check(backed(), "removing a peer duplicate removes its refill requirement");
    const auto in_ram = [](auto, auto) { return true; };
    check(!split_experts_backed(0, experts, main, main_first, peers, in_ram), "zero layers refused");
    check(!split_experts_backed(layers, 0, main, main_first, peers, in_ram), "zero experts refused");
    check(!split_experts_backed(-1, experts, main, main_first, peers, in_ram), "negative layers refused");
    check(!split_experts_backed(layers, -1, main, main_first, peers, in_ram), "negative experts refused");
    check(!split_experts_backed(layers, experts, {}, main_first, peers, in_ram), "missing main table refused");
    check(!split_experts_backed(layers, experts, main, -1, peers, in_ram), "invalid main boundary refused");
    peers.push_back({nullptr, 0});
    check(!backed(), "missing peer table refused");

    // CPU fault injection for the cleanup dispatch used by read_split, without CUDA calls.
    struct Stage { int waits = 0; bool succeeds = true; };
    Stage first, second, untouched;
    const std::vector<Stage*> stages = {&first, &second, &untouched};
    auto settle = [](Stage& stage) { ++stage.waits; return stage.succeeds; };
    check(split_settle_started(stages, 0, settle) && first.waits == 0 && second.waits == 0 && untouched.waits == 0,
          "failure before first loan never waits or refills any stage");
    check(split_settle_started(stages, 1, settle) && first.waits == 1 && second.waits == 0 && untouched.waits == 0,
          "region or lend failure on next stage settles only successful loans");
    first.succeeds = false;
    check(!split_settle_started(stages, 2, settle) && first.waits == 2 && second.waits == 1 && untouched.waits == 0,
          "cleanup failure still settles later loans and never touches a not-yet-lent stage");
    // Loan count, not the number of displaced experts, controls settling of queued buffer writes.
    first.succeeds = true;
    check(split_settle_started(stages, 2, settle) && first.waits == 3 && second.waits == 2 && untouched.waits == 0,
          "upload or state-copy failure settles all acquired loans including an empty expert loan");
    uint64_t left = 1024;
    uintptr_t at = 0;
    check(split_take_region(4096, 257, left, at) && at == 4608 && left == 512, "tail allocation includes alignment");
    check(!split_take_region(4096, 513, left, at) && left == 512, "oversized region refused without changing capacity");
    check(split_take_region(4096, 512, left, at) && at == 4096 && left == 0, "exact fit reaches base");
    check(!split_take_region(4096, 1, left, at), "no pointer below cache on exhaustion");
    left = 1;
    check(!split_take_region(4097, 1, left, at) && left == 1, "alignment cannot cross unaligned base");
    left = 1024;
    check(!split_take_region(std::numeric_limits<uintptr_t>::max() - 511, 1, left, at), "address overflow refused");
    return failures ? 1 : 0;
}
