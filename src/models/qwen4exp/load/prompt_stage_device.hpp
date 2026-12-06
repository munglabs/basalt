#pragma once

#include <string>

namespace basalt::models::qwen4exp::engine_local {

// A failed device boundary must stop before unwinding can release stage storage.
// Ops provides the CUDA calls and a non-returning fail_closed for CPU fault tests.
template <class Ops>
class PromptStageDevice {
public:
    PromptStageDevice(int device, Ops& ops) : device_(device), ops_(ops) {
        check(ops_.get_device(previous_), "getting current device");
        check(ops_.set_device(device_), "selecting device");
        check(ops_.synchronize(), "synchronizing stage");
    }
    PromptStageDevice(const PromptStageDevice&) = delete;
    PromptStageDevice& operator=(const PromptStageDevice&) = delete;
    ~PromptStageDevice() noexcept { finish(); }

    void check(int code, const char* action) {
        if (code != 0)
            ops_.fail_closed("prompt stage CUDA" + std::to_string(device_) + " " + action + ": " + ops_.describe(code));
    }
    void finish() {
        if (finished_) return;
        // Re-select after helpers that may have changed the current device.
        check(ops_.set_device(device_), "reselecting device");
        check(ops_.synchronize(), "draining stage");
        check(ops_.set_device(previous_), "restoring device");
        finished_ = true;
    }
private:
    int device_, previous_ = -1;
    Ops& ops_;
    bool finished_ = false;
};

// Drain graph users before clearing their table and releasing its allocation.
template <class Stage, class Ops>
void release_prompt_stage_positions(Stage& st, Ops& ops) {
    if (!st.mrope) return;
    PromptStageDevice device(st.dev, ops);
    ops.reset(st);
    device.check(ops.set_device(st.dev), "selecting device for table release");
    device.check(ops.synchronize(), "synchronizing table release");
    device.check(ops.clear(st), "clearing table");
    device.check(ops.free(st), "freeing table");
    st.mrope = nullptr;
    st.mrope_cells = 0;
    device.finish();
}

}  // namespace basalt::models::qwen4exp::engine_local
