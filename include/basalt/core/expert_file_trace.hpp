// Experimental access attribution; this does not enforce residency or measure disk I/O.
#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include <cstdint>

namespace basalt::core {

inline bool expert_file_trace_enabled() {
    static const bool enabled = exp_flag("expert-file-trace") == 1.0;
    return enabled;
}

// extent-query probes eligibility; mapped-lookup returns a view; mapped-copy touches that view.
// file-read-queued describes a plan, read-ahead-advice only requests advice. None proves physical I/O.
// Thread-local origin is the outer scope, caller the innermost; workers name their own context.
// Phase and counter_file_reads are relaxed snapshots, not causal ordering or per-event counters.
// Startup-validation/runtime phases are marked only by the Qwen4Exp load path.
class ExpertFileTraceScope {
public:
    explicit ExpertFileTraceScope(const char* caller) : active_(expert_file_trace_enabled()) {
        if (active_) {
            previous_ = caller_;
            if (depth_++ == 0) origin_ = caller;
            caller_ = caller;
        }
    }
    ~ExpertFileTraceScope() {
        if (active_) { caller_ = previous_; if (--depth_ == 0) origin_ = "unattributed"; }
    }
    ExpertFileTraceScope(const ExpertFileTraceScope&) = delete;
    ExpertFileTraceScope& operator=(const ExpertFileTraceScope&) = delete;
    static const char* caller() { return caller_; }
    static const char* origin() { return origin_; }
private:
    inline static thread_local unsigned depth_ = 0;
    inline static thread_local const char* origin_ = "unattributed";
    inline static thread_local const char* caller_ = "unattributed";
    const bool active_;
    const char* previous_ = nullptr;
};

// Logical read requests at the reader boundary, including failed requests. No physical I/O guarantee.
// Loader events cover all model ranges, which may be merged/split/reused; they carry no per-expert
// or originating-thread context. Buffered requests may contain multiple platform reads.
inline void trace_expert_file_read(const char* reader, int fd, uint64_t offset, uint64_t bytes) {
    if (!expert_file_trace_enabled()) return;
    basalt::log::info("basalt expert-file", "event=file-read-request reader=%s fd=%d offset=%llu bytes=%llu",
                      reader, fd, (unsigned long long) offset, (unsigned long long) bytes);
}

}  // namespace basalt::core
