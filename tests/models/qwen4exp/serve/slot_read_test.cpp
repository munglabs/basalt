#include "models/qwen4exp/serve/slot_read.hpp"
#include "models/qwen4exp/serve/prompt_split_policy.hpp"

#include <limits>
#include <stdexcept>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

namespace {
using basalt::models::qwen4exp::serve::prompt_draft_kv_write;
using basalt::models::qwen4exp::serve::prompt_store;

// A distinct prefix per prompt, with only the current store in the working buffer.
struct Draft {
    int current = 2, prefix = 0, saved[3]{};
    int base = 64, fallback = 0, before = -1;
    int64_t first = -1;
    bool fail = false;

    void select(int id) {
        saved[current] = prefix;
        current = id;
        prefix = saved[id];
    }
    bool prefill_store(int id, const float*, const int32_t* next, int64_t, int64_t, std::string& err, int64_t needed) {
        ++fallback;
        before = current;
        first = needed;
        if (base != 0 || fail) { err = "fallback"; return false; }
        select(id);
        prefix = *next;
        return true;
    }
};

struct Prompt {
    int calls = 0, owner = -1;
    int64_t first = -1;
    bool fail = false;

    bool draft_kv(Draft& draft, int id, int64_t needed, const float*, const int32_t* next, int64_t n, int64_t,
                  std::string& err) {
        ++calls;
        owner = id;
        first = needed;
        if (fail) { err = "batched"; return false; }
        if (n < 64) return false;
        draft.select(id);
        draft.prefix = *next;
        return true;
    }
};

bool check_prompt_writes() {
    for (int slot : {0, 1}) {
        if (prompt_store(false, slot, 2) != 2 || prompt_store(true, slot, 2) != slot) return false;
    }
    for (int n : {18, 37, 63, 64, 65, 255}) {
        Draft draft;
        for (int slot : {0, 1}) {
            Prompt sp;
            std::string err;
            const int32_t token = 11 + slot;
            const int before = draft.current;
            int moves = 0;
            if (!prompt_draft_kv_write(sp, draft, prompt_store(true, slot, 2), 5, nullptr, &token, n, 9, err, 64,
                                       [&](int32_t off) { ++moves; draft.base = off; })) return false;
            if (!err.empty() || sp.calls != 1 || sp.owner != slot || sp.first != 5 || draft.current != slot ||
                draft.base != 64 || moves != (n < 64 ? 2 : 0) || draft.fallback != (n < 64 ? slot + 1 : 0) ||
                (n < 64 && (draft.before != before || draft.first != sp.first))) {
                std::fprintf(stderr, "rows=%d slot=%d owner=%d current=%d moves=%d\n", n, slot, sp.owner, draft.current, moves);
                return false;
            }
        }
        for (int slot : {0, 1}) {
            draft.select(slot);
            if (draft.prefix != 11 + slot) {
                std::fprintf(stderr, "rows=%d slot=%d prefix=%d\n", n, slot, draft.prefix);
                return false;
            }
        }
    }
    for (bool hard : {false, true}) {
        Draft draft;
        Prompt sp;
        sp.fail = hard;
        draft.fail = true;
        std::string err;
        int moves = 0;
        if (prompt_draft_kv_write(sp, draft, 1, 0, nullptr, nullptr, 37, 0, err, 64,
                                  [&](int32_t off) { ++moves; draft.base = off; })) return false;
        if (sp.calls != 1 || draft.fallback != (hard ? 0 : 1) || err != (hard ? "batched" : "fallback") ||
            draft.base != 64 || moves != (hard ? 0 : 2) || draft.current != 2) return false;
    }
    return true;
}

// A prompt read in parts into a slot that admission backed and a reset, restore or rewind then cut: no part may write past
// the cells the slot holds, and the cells never move while a loan is out.
bool check_read_cells() {
    using basalt::models::qwen4exp::serve::read_backed;
    using basalt::models::qwen4exp::serve::read_positions;
    constexpr int64_t kMargin = 128;   // a slot backs a little past what it is asked for
    constexpr int64_t kPart = 8192;
    for (const int64_t total : {int64_t{4710}, 3 * kPart, 5 * kPart + 17})
        for (const int64_t part : {kPart, int64_t{4394}})
            for (const int64_t from : {int64_t{0}, int64_t{1024}})
                for (const int64_t left : {int64_t{0}, from + kMargin, from + part + kMargin, total + kMargin}) {
                    int64_t cells = left;
                    bool lent = false;
                    int backs = 0;
                    for (int64_t at = from; at < total;) {
                        const int64_t n = std::min(part, total - at);
                        const bool ok = read_backed(read_positions(at, n, total - at), lent,
                            [&](int64_t want) { return cells >= want + kMargin; },
                            [&] { lent = false; return true; },
                            [&](int64_t want) {
                                if (lent) return false;
                                ++backs;
                                cells = want + kMargin;
                                return true;
                            });
                        if (!ok || at + n > cells) {
                            std::fprintf(stderr, "a part [%lld, %lld) of %lld written into %lld cells\n", (long long) at,
                                         (long long) (at + n), (long long) total, (long long) cells);
                            return false;
                        }
                        lent = true;   // the part's buffers stay borrowed until the prompt ends
                        at += n;
                    }
                    if (backs != (left < total + kMargin ? 1 : 0)) return false;   // once for the prompt, never when admission's stand
                }
    // a picture's part knows only its own rows: the text after it has to grow the slot, and the loan goes back first
    int64_t cells = 0;
    bool lent = false;
    int returned = 0;
    const auto read = [&](int64_t at, int64_t n, int64_t total, bool returns, bool room) {
        const bool ok = read_backed(read_positions(at, n, total), lent, [&](int64_t want) { return cells >= want; },
            [&] { ++returned; lent = !returns; return returns; },
            [&](int64_t want) { if (room) cells = want; return room && !lent; });
        lent = lent || ok;
        return ok;
    };
    if (!read(0, 256, 256, true, true) || cells != 256 || returned != 0) return false;
    if (read(256, 100, 5000, false, true) || cells != 256 || returned != 1) return false;   // the loan stays out: nothing moves
    if (read(256, 100, 5000, true, false) || cells != 256) return false;                    // no room: the read is refused
    return read(256, 100, 5000, true, true) && cells == 5256;
}
}  // namespace

using namespace basalt::models::qwen4exp::serve;

static bool peer_policy_tests() {
    auto check = [](bool ok, const char* name) {
        if (!ok) std::fprintf(stderr, "FAIL %s\n", name);
        return ok;
    };
    bool ok = true;
    constexpr int64_t cells = 128;
    std::vector<int32_t> source(cells * 3 * 3), positions;
    for (int64_t c = 0; c < cells * 3; ++c)
        for (int axis = 0; axis < 3; ++axis)
            source[(size_t) c * 3 + axis] = (int32_t) (c % cells + (c / cells) * (axis + 1));
    const auto original = source;
    ok &= check(split_positions(source, cells, cells, 0, 64, positions), "slot range fits exactly with lookahead");
    for (int c = 0; c < cells; ++c)
        for (int axis = 0; axis < 3; ++axis)
            ok &= check(positions[(size_t) c * 3 + axis] == c + axis + 1, "slot triplet retained");
    ok &= check(!split_positions(source, cells, -7, 7, 64, positions),
                "released image range cannot back earlier pooled-key positions");
    ok &= check(split_positions(source, cells, 0, 0, 64, positions), "text after image selects identity");
    for (int c = 0; c < cells; ++c)
        for (int axis = 0; axis < 3; ++axis)
            ok &= check(positions[(size_t) c * 3 + axis] == c, "text identity unchanged");
    ok &= check(source == original, "slot and identity source ranges remain unchanged");
    for (const int64_t off : {int64_t{-8}, std::numeric_limits<int64_t>::min(),
                             cells * 2 + 1, std::numeric_limits<int64_t>::max()})
        ok &= check(!split_positions(source, cells, off, 7, 64, positions), "invalid shift refused");
    ok &= check(!split_positions(source, cells, 0, 0, 65, positions) &&
                !split_positions(source, cells, 0, -1, 10, positions) &&
                !split_positions(source, cells, 0, 10, 9, positions) &&
                !split_positions({}, cells, 0, 0, 1, positions), "invalid position bounds refused");

    uintptr_t at = 0;
    uint64_t left = 1024;
    ok &= check(split_take_region(0x1000, 1, left, at) && at == 0x1300 && left == 768,
                "region charges alignment padding");
    const auto kept = left;
    ok &= check(!split_take_region(0x1000, 769, left, at) && left == kept,
                "undersized region refused before pointer formation");
    left = 256;
    ok &= check(!split_take_region(std::numeric_limits<uintptr_t>::max() - 128, 1, left, at),
                "address overflow refused");

    std::vector<int32_t> main{0, 1, -1, 2}, peer{0, -1, 1, 2};
    std::vector<SplitExpertStage> peers{{&peer, 2}};
    std::vector<bool> ram{false, true, true, true};
    auto backed = [&] { return split_experts_backed(2, 2, main, 1, peers,
        [&](int64_t l, int64_t e) { return ram[(size_t) (l * 2 + e)]; }); };
    ok &= check(backed(), "retained main copy or RAM backs every forward source");
    ram[1] = false;
    ok &= check(!backed(), "main loan requires RAM");
    ram[1] = true; ram[2] = false;
    ok &= check(!backed(), "peer-only retained expert still needs RAM for kept chunk");
    ram[2] = true; main[3] = 0; ram[3] = false;
    ok &= check(!backed(), "displaced duplicate peer expert requires RAM for give-back");
    ram[3] = true;
    peers.push_back({nullptr, 0});
    ok &= check(!backed(), "missing residency table refused");

    int a = 0, b = 1, c = 2;
    std::vector<int*> stages{&a, &b, &c};
    for (size_t started = 0; started <= stages.size(); ++started) {
        int settled = 0;
        const bool returned = split_settle_started(stages, started, [&](int st) { ++settled; return st != 0; });
        ok &= check(settled == (int) started && returned == (started == 0),
                    "cleanup settles every started loan despite an earlier failure");
    }
    int selected = 0;
    try {
        slot_read_with_mrope(false, true, [&](bool on) { selected += on ? 1 : -1; },
            [] { return true; }, []() -> bool { throw std::runtime_error("read failed"); });
    } catch (const std::runtime_error&) {}
    ok &= check(selected == 0, "slot table restored when prompt throws");
    return ok;
}

// The production transaction runs against a CUDA-free runtime with failures at
// each API boundary, including calls made while draining a failed upload.
static bool peer_failure_tests() {
    struct Stage { int dev; } a{1}, b{2}, c{3};
    std::vector<Stage*> stages{&a, &b, &c};
    struct Closed {};
    struct Ops {
        int current = 0, calls = 0, fail = -1, fail_again = -1, selected = 0, uploads = 0;
        bool pending[4]{}, tables[4]{};
        std::string trace;
        int call(const char* action) {
            trace += std::string(action) + std::to_string(current) + " ";
            ++calls;
            return calls == fail ? 71 : calls == fail_again ? 82 : 0;
        }
        int get_device(int& d) { int e = call("get"); if (!e) d = current; return e; }
        int set_device(int d) { int e = call("set"); if (!e) current = d; return e; }
        int synchronize() { int e = call("sync"); if (!e) pending[current] = false; return e; }
        int upload(Stage&) { ++uploads; pending[current] = true; return call("upload"); }
        int wait_upload() { int e = call("wait"); if (!e) pending[current] = false; return e; }
        int select(Stage&) { ++selected; tables[current] = true; return call("select"); }
        int clear(Stage&) { int e = call("clear"); if (!e) tables[current] = false; return e; }
        std::string describe(int code) { return "injected " + std::to_string(code); }
        [[noreturn]] void fail_closed(const std::string&) { throw Closed{}; }
        bool quiet() const { return !pending[0] && !pending[1] && !pending[2] && !pending[3]; }
    };
    auto check = [](bool ok, const char* name) {
        if (!ok) std::fprintf(stderr, "FAIL %s\n", name);
        return ok;
    };
    bool ok = true;
    for (auto positions : {SplitPositions::Ready, SplitPositions::Declined, SplitPositions::Error}) {
        bool no_split = false;
        int dispatches = 0;
        const bool read = split_read_positions(positions, no_split, [&] { ++dispatches; return true; });
        ok &= check(read == (positions != SplitPositions::Error) &&
                    dispatches == (positions == SplitPositions::Error ? 0 : 1) &&
                    no_split == (positions == SplitPositions::Declined),
                    "only position-policy refusal permits CUDA0 fallback; peer failure never dispatches");
    }
    Ops baseline;
    std::string error;
    ok &= check(split_upload_positions(stages, baseline, error) == SplitPositions::Ready &&
                baseline.selected == 3 && baseline.uploads == 3 && baseline.quiet() && baseline.current == 0 && error.empty(),
                "successful transaction uploads all peers before publication and restores device");
    const int boundaries = baseline.calls;
    for (int fail = 1; fail <= boundaries; ++fail) {
        Ops ops;
        ops.fail = fail;
        error.clear();
        bool closed = false;
        SplitPositions result = SplitPositions::Ready;
        try { result = split_upload_positions(stages, ops, error); }
        catch (Closed&) { closed = true; }
        ok &= check(error.find("injected 71") != std::string::npos, "original CUDA diagnostic retained");
        ok &= check(fail == 1 ? closed : !closed && result == SplitPositions::Error && ops.quiet() && ops.current == 0,
                    "API failure rejects read or closes when current device is unknown");
        // get + three (set, sync, upload, wait) calls precede publication.
        if (fail <= 13) ok &= check(ops.selected == 0, "failed upload never publishes any peer table");
        if (!closed) {
            ok &= check(!ops.tables[1] && !ops.tables[2] && !ops.tables[3], "failed publication clears peer tables");
            bool no_split = false;
            int dispatches = 0;
            const bool read = split_read_positions(result, no_split, [&] { ++dispatches; return true; });
            ok &= check(!read && dispatches == 0 && !no_split, "injected peer failure cannot reach prompt dispatch");
        }
    }
    // First peer upload returns an error after queuing a write. Failure to select
    // or synchronize it during cleanup must close before its host source dies.
    for (int cleanup : {5, 6, 7, 8}) {
        Ops ops;
        ops.fail = 4;
        ops.fail_again = cleanup;
        error.clear();
        bool closed = false;
        try { (void) split_upload_positions(stages, ops, error); }
        catch (Closed&) { closed = true; }
        ok &= check(closed && ops.selected == 0 && error.find("injected 71") != std::string::npos &&
                    error.find("injected 82") != std::string::npos,
                    "cleanup failure closes and retains both diagnostics");
    }
    for (int cleanup : {13, 14}) {
        Ops ops;
        ops.fail = 12;   // third peer upload queues work and fails
        ops.fail_again = cleanup;
        error.clear();
        bool closed = false;
        try { (void) split_upload_positions(stages, ops, error); }
        catch (Closed&) { closed = true; }
        ok &= check(closed && !ops.pending[3] && ops.current == 0 && ops.selected == 0,
                    "cleanup still drains later touched peers after an earlier cleanup failure");
    }
    return ok;
}

// Exercise unselection independently of uploads, with live peer work and a
// caller on any device. Failures must stop before any subsequent operation.
static bool peer_unselect_tests(int fatal_boundary = -1, bool fatal_unwind = false) {
    struct Stage { int dev; } a{1}, b{2}, c{3};
    std::vector<Stage*> stages{&a, &b, &c};
    struct Closed {};
    struct Ops {
        int current = 0, calls = 0, fail = -1, clears = 0;
        bool pending[4]{false, true, true, true};
        bool tables[4]{true, true, true, true};
        bool wrong_device = false, busy_clear = false, fatal = false;
        std::string error;
        int call() { return ++calls == fail ? 71 : 0; }
        int get_device(int& d) { const int e = call(); if (!e) d = current; return e; }
        int set_device(int d) { const int e = call(); if (!e) current = d; return e; }
        int synchronize() { const int e = call(); if (!e) pending[current] = false; return e; }
        int clear(Stage& st) {
            ++clears;
            wrong_device = wrong_device || current != st.dev;
            busy_clear = busy_clear || pending[st.dev];
            const int e = call();
            if (!e) tables[st.dev] = false;
            return e;
        }
        const char* describe(int) { return "injected unselect failure"; }
        [[noreturn]] void fail_closed(const std::string& message) {
            error = message;
            if (fatal) std::exit(!wrong_device && !busy_clear && tables[0] && calls == fail ? 77 : 98);
            throw Closed{};
        }
    };
    struct Engine {
        const std::vector<Stage*>& stages;
        Ops& ops;
        int restores = 0;
        void vis_peer_unselect() { ++restores; split_clear_positions(stages, ops); }
    };
    if (fatal_boundary >= 0) {
        Ops ops;
        ops.fail = fatal_boundary;
        ops.fatal = true;
        Engine engine{stages, ops};
        struct Storage {
            ~Storage() { std::exit(99); }   // releasing storage before fail-closed is forbidden
        } storage;
        try {
            SplitPeerRestore restore{[&] { engine.vis_peer_unselect(); }};
            if (fatal_unwind) throw std::runtime_error("prompt read failed");
        } catch (const std::runtime_error&) {}
        return false;
    }
    auto check = [](bool ok, const char* name) {
        if (!ok) std::fprintf(stderr, "FAIL %s\n", name);
        return ok;
    };
    bool ok = true;
    constexpr int boundaries = 11;   // get + three (set, sync, clear) + restore
    for (int caller = 0; caller < 4; ++caller) {
        Ops baseline;
        baseline.current = caller;
        split_clear_positions(stages, baseline);
        ok &= check(baseline.calls == boundaries && baseline.current == caller && baseline.tables[0] &&
                    !baseline.tables[1] && !baseline.tables[2] && !baseline.tables[3] &&
                    !baseline.pending[1] && !baseline.pending[2] && !baseline.pending[3] &&
                    !baseline.wrong_device && !baseline.busy_clear,
                    "unselect drains every peer, preserves main table and restores caller");
        for (int fail = 1; fail <= boundaries; ++fail) {
            Ops ops;
            ops.current = caller;
            ops.fail = fail;
            bool closed = false, continued = false;
            try {
                split_clear_positions(stages, ops);
                continued = true;   // returning would allow storage release or another dispatch
            } catch (Closed&) { closed = true; }
            const int completed = fail == boundaries ? 3 : fail < 2 ? 0 : (fail - 2) / 3;
            ok &= check(closed && !continued && ops.calls == fail && !ops.wrong_device && !ops.busy_clear &&
                        ops.tables[0] && ops.error.find("injected unselect failure") != std::string::npos,
                        "every unselect API failure closes immediately without touching the wrong device");
            for (int peer = 1; peer < 4; ++peer)
                ok &= check(ops.tables[peer] == (peer > completed),
                            "failure leaves uncleared peer tables intact until process exit");
        }
    }
    Ops empty;
    empty.fail = 1;
    split_clear_positions(std::vector<Stage*>{}, empty);
    ok &= check(empty.calls == 0, "no peers requires no CUDA context");

    for (bool unwind : {false, true}) {
        Ops ops;
        Engine engine{stages, ops};
        bool storage_alive = true;
        struct Storage {
            bool& alive;
            ~Storage() { alive = false; }
        };
        try {
            Storage storage{storage_alive};
            {
                SplitPeerRestore restore{[&] { engine.vis_peer_unselect(); }};
                if (unwind) throw std::runtime_error("prompt read failed");
            }
            ok &= check(storage_alive && engine.restores == 1 && !ops.tables[1] && !ops.tables[2] && !ops.tables[3],
                        "normal return clears peer tables while storage is alive");
        } catch (const std::runtime_error&) {}
        ok &= check(!storage_alive && engine.restores == 1 && ops.current == 0 &&
                    !ops.tables[1] && !ops.tables[2] && !ops.tables[3] &&
                    !ops.pending[1] && !ops.pending[2] && !ops.pending[3],
                    "prompt return and exception both restore peers before storage release");
    }
    return ok;
}

// Model the row address at capture time, not the contents of the position table.
// A window supplies the slot offset in its index; prompt kernels supply only the cell.
int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--peer-unselect-failure") == 0)
        return peer_unselect_tests(std::atoi(argv[2]), std::atoi(argv[3]) != 0) ? 0 : 1;
    if (!peer_policy_tests() || !peer_failure_tests() || !peer_unselect_tests()) return 1;
    if (!check_prompt_writes()) {
        std::fprintf(stderr, "prompt draft K/V dispatch or store round trip failed\n");
        return 1;
    }
    if (!check_read_cells()) {
        std::fprintf(stderr, "a prompt read past its slot's cells\n");
        return 1;
    }
    constexpr int offset = 64, cell = 7;
    for (int window : {0, 1}) for (int own : {0, 1}) for (int success : {0, 1}) {
        int base = 0, selections = 0, windows = 0, prompts = 0, row = -1;
        const bool ok = basalt::models::qwen4exp::serve::slot_read_with_mrope(window, own,
            [&](bool select) { ++selections; base = select ? offset : 0; },
            [&] { ++windows; row = base + (own ? offset : 0) + cell; return success != 0; },
            [&] { ++prompts; row = base + cell; return success != 0; });
        if (row != cell + (own ? offset : 0) || base != 0 || selections != (own && !window ? 2 : 0) ||
            windows != window || prompts != 1 - window || ok != (success != 0)) {
            std::fprintf(stderr, "window=%d own=%d success=%d: row=%d base=%d selections=%d\n",
                         window, own, success, row, base, selections);
            return 1;
        }
    }

    // The drafter's prompt prefill stages offset + cell and its prefill graphs keep the table pointer they were
    // given: under the moved table the row would be cell + 2*offset, past the identity range and the slot's picture
    // range. drafter_prefill_at_base puts the base back for the call and moves the slot's rows back after it.
    constexpr int32_t cells = 64;        // rows of one range: the identity rows and the slot's picture rows
    constexpr int32_t slot_off = cells;  // the slot's picture range, as vis_set takes it
    if (cell + 2 * slot_off < 2 * cells) {   // or the moved read below would still land inside the table
        std::fprintf(stderr, "cell=%d slot_off=%d cells=%d: the model does not leave the table\n",
                     cell, slot_off, cells);
        return 1;
    }
    for (int fail : {0, 1}) {
        int32_t base = slot_off;         // a picture read has the table moved to the slot's rows
        int moves = 0;
        int64_t row = -1;
        const bool ok = basalt::models::qwen4exp::serve::drafter_prefill_at_base(slot_off,
            [&](int32_t off) { ++moves; base = off; },
            [&] { row = (int64_t) base + slot_off + cell; return fail == 0; });
        if (row != slot_off + cell || base != slot_off || moves != 2 || ok != (fail == 0)) {
            std::fprintf(stderr, "fail=%d: row=%lld base=%d moves=%d\n",
                         fail, (long long) row, base, moves);
            return 1;
        }
    }
    {   // a text read (no picture range) leaves the table alone
        int moves = 0;
        const bool ok = basalt::models::qwen4exp::serve::drafter_prefill_at_base(0,
            [&](int32_t) { ++moves; }, [] { return true; });
        if (!ok || moves != 0) {
            std::fprintf(stderr, "text: moves=%d\n", moves);
            return 1;
        }
    }
    return 0;
}
