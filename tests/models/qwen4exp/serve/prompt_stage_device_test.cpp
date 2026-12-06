#include "models/qwen4exp/load/prompt_stage_device.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using namespace basalt::models::qwen4exp::engine_local;

struct Stage { int dev = 2; int* mrope; int mrope_cells = 128; };
struct Ops {
    int current = 0, calls = 0, fail = -1, resets = 0, frees = 0;
    bool pending = true, table = true, other_table = false, unsafe = false;
    int* allocation;
    int call() { return ++calls == fail ? 71 : 0; }
    int get_device(int& d) { int e = call(); if (!e) d = current; return e; }
    int set_device(int d) { int e = call(); if (!e) current = d; return e; }
    int synchronize() { int e = call(); if (!e && current == 2) pending = false; return e; }
    void reset(Stage& st) { unsafe |= current != st.dev || pending; ++resets; current = 1; }
    int clear(Stage& st) {
        unsafe |= current != st.dev || pending || st.mrope != allocation;
        int e = call(); if (!e && !other_table) table = false; return e;
    }
    int free(Stage& st) {
        unsafe |= current != st.dev || pending || (table && !other_table) || st.mrope != allocation;
        ++frees; return call();
    }
    const char* describe(int) { return "injected failure"; }
    [[noreturn]] void fail_closed(const std::string& error) {
        // A real exit proves the noexcept destructor cannot unwind into storage cleanup.
        std::exit(!unsafe && calls == fail && error.find("injected failure") != std::string::npos ? 77 : 98);
    }
};

static bool teardown(int failure, int caller, bool other = false) {
    int storage = 0;
    Stage st{2, &storage};
    Ops ops;
    ops.allocation = &storage; ops.current = caller; ops.fail = failure; ops.other_table = other;
    release_prompt_stage_positions(st, ops);
    return !ops.unsafe && !st.mrope && !st.mrope_cells && ops.current == caller &&
           ops.resets == 1 && ops.frees == 1 && !ops.pending && ops.table == other && ops.calls == 10;
}

static bool allocation(int failure, bool unwind) {
    int storage = 0;
    Ops ops;
    ops.allocation = &storage; ops.fail = failure; ops.current = 3;
    try {
        PromptStageDevice device(2, ops);
        if (ops.current != 2 || ops.pending) return false;
        ops.pending = true; // an upload can queue work even when it reports failure
        ops.current = 1;    // a nested helper can leave another device selected
        if (unwind) throw std::runtime_error("upload failure");
        device.finish();
    } catch (const std::runtime_error&) {}
    return !ops.pending && ops.current == 3 && ops.calls == 6 && !ops.unsafe;
}

int main(int argc, char** argv) {
    if (argc == 4) {
        const int fail = std::atoi(argv[2]);
        const bool unwind = std::atoi(argv[3]) != 0;
        if (std::string(argv[1]) == "--allocate") return allocation(fail, unwind) ? 0 : 1;
        return teardown(fail, unwind ? 3 : 0) ? 0 : 1;
    }
    for (int caller = 0; caller < 4; ++caller)
        if (!teardown(-1, caller) || !teardown(-1, caller, true)) return 1;
    if (!allocation(-1, false) || !allocation(-1, true)) return 1;
    int storage = 0;
    Stage empty{2, nullptr}; Ops ops; ops.allocation = &storage; ops.fail = 1;
    release_prompt_stage_positions(empty, ops);
    return ops.calls != 0;
}
