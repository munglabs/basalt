"""CPU-only access-trace regression: python3 tests/core/expert_file_fallback_test.py.

Compiles the actual trace and lookup/copy/advice method bodies in an in-memory
fixture, including the real read-ahead worker, without CUDA headers, a runtime,
model files or GPUs. Structural checks cover queue/reader boundaries; this is not
an engine test or a disk-I/O test.
The worker-placement case changes only the diagnostic generation; it does not
test concurrent complement mutation or prove the worker's placement lifecycle safe.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "\n".join((ROOT / "src/core" / name).read_text() for name in ("expert_source.cpp", "expert_source_homes.cpp", "expert_source_complement.cpp"))


def function(signature, source=SOURCE):
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


METHODS = [
    "const uint8_t* FileExpertSource::mapped_blob",
    "const uint8_t* FileExpertSource::blob",
    "bool FileExpertSource::copy_from_files",
    "bool FileExpertSource::copy_blob",
    "bool FileExpertSource::file_extent",
    "bool FileExpertSource::advise_pairs",
    "void FileExpertSource::advise_cpu",
    "bool FileExpertSource::equals_file",
]

FIXTURE = r'''
#include "basalt/log.hpp"
#include "basalt/core/expert_file_trace.hpp"
using namespace basalt::core;
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
namespace basalt::platform {
bool read_ahead_enabled() { return true; }
bool fail_direct = false, fail_buffered = false;
int64_t pread(int, uint8_t* dst, size_t n, uint64_t) {
    if (fail_direct) return 0;
    std::memset(dst, 7, n);
    return (int64_t) n;
}
bool pread_all(int, uint8_t* dst, uint64_t n, uint64_t) {
    if (fail_buffered) return false;
    std::memset(dst, 7, (size_t) n);
    return true;
}
std::atomic<int> advice_calls{0};
void advise_willneed(const void* const*, const uint64_t*, size_t n) { advice_calls.fetch_add((int) n); }
}
struct FileExpertSource {
    struct AdviseWorker;
    FileExpertSource();
    ~FileExpertSource();
    mutable std::unique_ptr<AdviseWorker> advise_worker_;
    mutable std::mutex advise_mu_;
    mutable std::mutex advice_filter_mu_;
    bool advice_disabled_ = false;
    static constexpr uint64_t kNoComplement = ~uint64_t{0};
    uint8_t file[8] = {1,2,3,4,5,6,7,8}, ram[8] = {8,7,6,5,4,3,2,1};
    const uint8_t* base_ = file;
    bool complement_ready_ = false;
    std::atomic<const char*> file_trace_phase_{"startup"};
    uint64_t places_gen_ = 7;
    void trace_file_access(int64_t, int64_t, const char*, const char*) const;
    int64_t n_layers_ = 2, n_expert_ = 2, reads_ = 0;
    int fd_ = 123;
    uint64_t file_off_ = 0, mapped_bytes_ = 8;
    std::vector<uint64_t> layer_offsets_{0,4}, layer_blob_bytes_{2,2};
    std::vector<uint64_t> expert_bytes_, expert_off_;
    uint64_t blob_bytes_at(int64_t l, int64_t e) const {
        return expert_bytes_.empty() ? layer_blob_bytes_[(size_t) l] : expert_bytes_[(size_t) l * (size_t) n_expert_ + (size_t) e];
    }
    uint64_t blob_off_at(int64_t l, int64_t e) const {
        return layer_offsets_[(size_t) l] + (expert_bytes_.empty() ? (uint64_t) e * layer_blob_bytes_[(size_t) l] : expert_off_[(size_t) l * (size_t) n_expert_ + (size_t) e]);
    }
    std::vector<uint64_t> complement_offsets_ = std::vector<uint64_t>(4, kNoComplement);
    std::vector<const uint8_t*> override_;
    std::atomic<int64_t> ram_reads_{0}, file_reads_{0};
    std::atomic<uint64_t> file_read_bytes_{0}, file_us_{0};
    const uint8_t* host_at(uint64_t off, uint64_t) const { return off < 8 ? ram + off : nullptr; }
    const uint8_t* mapped_blob(int64_t, int64_t) const;
    const uint8_t* blob(int64_t, int64_t);
    bool copy_from_files(int64_t, int64_t, uint8_t*) const;
    bool copy_blob(int64_t, int64_t, uint8_t*);
    bool file_extent(int64_t, int64_t, int&, uint64_t&) const;
    bool advise_pairs(const std::pair<int32_t,int32_t>*, int64_t) const;
    void advise_cpu(int64_t, const int32_t*, int64_t) const;
    bool equals_file(int64_t, int64_t, const uint8_t*) const;
};
'''

MAIN = r'''
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    if (std::string(argv[3]) != "unset") diagnostics().exp["expert-file-trace"] = std::atof(argv[3]);
    FileExpertSource s;
    std::string stage = argv[1], path = argv[2];
    s.complement_ready_ = stage != "init";
    s.advice_disabled_ = stage != "init";
    if (stage == "ram") s.complement_offsets_[3] = 0;
    if (stage == "override") {
        s.override_.resize(4);
        s.override_[3] = s.ram;
    }
    if (stage == "broken") s.complement_offsets_[3] = 99;
    if (stage != "init") s.file_trace_phase_.store("runtime");
    if (stage == "startup-verify") s.file_trace_phase_.store("startup-validation");
    if (path == "advice-truncated" || path == "worker-truncated") {
        s.mapped_bytes_ = 7; // the requested [6,8) blob extends past the mapping
        if (path == "advice-truncated") {
            const std::pair<int32_t,int32_t> pair{1,1};
            if (!s.advise_pairs(&pair, 1)) return 3;
        } else {
            const int32_t id = 1;
            s.advise_cpu(1, &id, 1);
            s.advise_worker_.reset();
        }
        return basalt::platform::advice_calls == 0 ? 0 : 3;
    }
    if (path.find("reader-") == 0) {
        FileHandle f{10, 20};
        alignas(4096) uint8_t buf[8192] = {};
        std::atomic<uint64_t> buffered{0};
        basalt::platform::fail_direct = path == "reader-fallback" || path == "reader-failed";
        basalt::platform::fail_buffered = path == "reader-failed";
        bool ok = path == "reader-direct" ? read_direct(f, buf, 0, 4096, buffered)
                                          : read_staged(f, buf, 1, 2, buffered) != nullptr;
        return ok == (path != "reader-failed") &&
            buffered == (path == "reader-fallback" ? 2u : 0u) && (path == "reader-failed" || buf[0] == 7) ? 0 : 3;
    }
    if (path == "cumulative") {
        ExpertFileTraceScope trace("fixture/cumulative");
        int fd = -1;
        uint64_t offset = 0;
        uint8_t dst[2] = {};
        if (!s.blob(1,1) || !s.file_extent(1,1,fd,offset) || !s.copy_blob(1,1,dst) || !s.blob(1,1)) return 3;
        return s.file_reads_ == 2 && s.file_read_bytes_ == 6 && s.reads_ == 2 ? 0 : 3;
    }
    if (path == "worker-transition") {
        const int32_t id = 1;
        for (int i = 0; i < 200; ++i) s.advise_cpu(1, &id, 1);
        int at_disable;
        {
            std::lock_guard<std::mutex> g(s.advice_filter_mu_);
            s.advice_disabled_ = true;
            at_disable = basalt::platform::advice_calls.load();
        }
        for (int i = 0; i < 200; ++i) s.advise_cpu(1, &id, 1);
        s.advise_worker_.reset();
        return basalt::platform::advice_calls == at_disable ? 0 : 3;
    }
    if (path == "worker-placement") {
        // Exercise the real worker while the placement generation changes. Other placement state stays fixed.
        s.complement_ready_ = true;
        const int32_t id = 1;
        s.advise_cpu(1, &id, 1);
        for (int i = 0; i < 10000; ++i) { ++s.places_gen_; s.advise_cpu(1, &id, 1); }
        s.advise_worker_.reset();
        return basalt::platform::advice_calls == 0 ? 0 : 3;
    }
    auto run = [&] {
        ExpertFileTraceScope trace("fixture/caller");
        { ExpertFileTraceScope nested("fixture/nested");
          if (expert_file_trace_enabled() && (std::string(ExpertFileTraceScope::origin()) != "fixture/caller" ||
              std::string(ExpertFileTraceScope::caller()) != "fixture/nested")) return false; }
        if (expert_file_trace_enabled() && std::string(ExpertFileTraceScope::caller()) != "fixture/caller") return false;
        if (path == "context") {
            bool isolated = false;
            std::thread child([&] {
                if (std::string(ExpertFileTraceScope::caller()) != "unattributed") return;
                { ExpertFileTraceScope worker("fixture/worker");
                  if (expert_file_trace_enabled() && std::string(ExpertFileTraceScope::caller()) != "fixture/worker") return; }
                isolated = std::string(ExpertFileTraceScope::caller()) == "unattributed";
            });
            child.join();
            return isolated && std::string(ExpertFileTraceScope::caller()) ==
                (expert_file_trace_enabled() ? "fixture/caller" : "unattributed");
        }
        uint8_t dst[2] = {};
        int fd = -1;
        uint64_t off = 0;
        bool held = stage == "ram" || stage == "override";
        if (path == "invalid") return s.blob(-1,1) == nullptr && s.blob(1,2) == nullptr;
        if (path == "blob") {
            ExpertFileTraceScope verify(stage == "startup-verify" ? "startup-verify/peer" : ExpertFileTraceScope::caller());
            bool ok = s.blob(1,1) == (held ? s.ram : s.file + 6);
            return ok && s.file_reads_ == (!held && stage != "init" ? 1 : 0) && s.file_read_bytes_ == (held ? 0 : 2);
        }
        if (path == "copy_blob") return s.copy_blob(1,1,dst) && dst[0] == (held ? 8 : 7)
            && s.file_reads_ == 0 && s.file_read_bytes_ == (held ? 0 : 2);
        if (path == "copy_from_files") return s.copy_from_files(1,1,dst) && dst[0] == 7;
        if (path == "equals_file") return s.equals_file(1,1,s.file + 6);
        if (path == "file_extent") {
            bool ok = s.file_extent(1,1,fd,off);
            if (s.file_reads_ != 0 || s.file_read_bytes_ != 0 || s.reads_ != 0) return false;
            return held ? !ok && fd == -1 : ok && fd == 123 && off == 6;
        }
        if (path == "advise_pairs") {
            const std::pair<int32_t,int32_t> pair{1,1};
            return s.advise_pairs(&pair,1);
        }
        if (path == "advise_cpu") {
            const int32_t expert = 1;
            s.advise_cpu(1,&expert,1);
            s.advise_worker_.reset(); // drain and join the actual worker
            return basalt::platform::advice_calls == (stage == "init" ? 1 : 0);
        }
        return false;
    };
    if (stage == "thread") {
        bool ok = false;
        std::thread t([&] { ok = run(); });
        t.join();
        return ok ? 0 : 3;
    }
    return run() ? 0 : 3;
}
'''

# These checks cover integration boundaries, not execution of CUDA/load-plan code.
top_up = function("uint64_t FileExpertSource::top_up")
assert top_up.index('"file-read-queued"') < top_up.index("top_plan.add")
plan = function("bool FileExpertSource::plan_cache_complement")
assert plan.index('"startup-complement"') < plan.index("load_plan.add") < plan.index('"complement-planned"') < plan.index("complement_ready_ = true")
finish = function("bool FileExpertSource::finish_complement")
assert finish.index('"complement-finished"') > finish.index("ram_guard_reclaim_view")
trace = function("void FileExpertSource::trace_file_access")
assert "places_gen_" not in trace and "complement_ready_" not in trace
assert '"extent-query", "file-eligible"' in function("bool FileExpertSource::file_extent")
for source, label in [("src/core/loader.cpp", "loader/direct"),
                      ("src/core/loader.cpp", "loader/staged"),
                      ("src/models/qwen4exp/prefill/staging.hpp", "prefill/stager")]:
    assert label in (ROOT / source).read_text()
assert "expert_file_fallback_guard_enabled" not in SOURCE
assert "BASALT_TEST_NO_EXPERT_FILE_FALLBACK" not in SOURCE
assert "FileExpertSource::prefetch" not in SOURCE  # inherits the no-op
for path, label in [
    ("src/core/peer_experts.cpp", "startup-verify/peer"),
    ("src/models/qwen4exp/load/cache_fill.cpp", "startup-verify/main"),
    ("src/models/qwen4exp/serve/vision.cpp", "Engine::vis_detach"),
    ("src/models/qwen4exp/serve/prompt_read.cpp", "PromptRead::refill_issue"),
]:
    assert label in (ROOT / path).read_text()

args_parser = argparse.ArgumentParser()
args_parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
args_parser.add_argument("--msvc", action="store_true")
args = args_parser.parse_args()
loader = (ROOT / "src/core/loader.cpp").read_text()
# Each requested integration point must enclose its access in a named scope.
missing_scopes = []
for source, owners in {
    "serve/kv.cpp": ["move_routed_below", "cache_regrow_side"],
    "serve/memory.cpp": ["vram_command"],
    "serve/tiers.cpp": ["apply_pending", "adapt", "xq_advance"],
}.items():
    code = (ROOT / "src/models/qwen4exp" / source).read_text()
    for owner in owners:
        body = function("Engine::" + owner + "(", code)
        if "ExpertFileTraceScope" not in body or body.index("ExpertFileTraceScope") > body.index("srcp->blob("):
            missing_scopes.append(f"{source}: Engine::{owner}")
for source, signature in [("load/decode.cpp", "int decode("),
                          ("prefill/cpu_experts.cpp", "void Prefill::Run::Chunk::Experts::Group::cpu_select(")]:
    assert "ExpertFileTraceScope" in function(signature, (ROOT / "src/models/qwen4exp" / source).read_text())
decode = function("int decode(", (ROOT / "src/models/qwen4exp/load/decode.cpp").read_text())
refill = function("for (const Swap& s : swaps)", decode)
assert refill.index('ExpertFileTraceScope expert_file_trace("load/decode/adaptive-refill")') < refill.index("srcp->blob(")
assert "adaptive-refill" not in decode.replace(refill, "")
phases = (ROOT / "src/models/qwen4exp/load/prompt_split.cpp").read_text()
assert 'set_file_trace_phase("qwen4exp/startup-validation")' in phases
assert 'set_file_trace_phase("qwen4exp/runtime")' in phases
with tempfile.TemporaryDirectory(prefix="basalt-expert-trace-") as tmp:
    cpp, exe = Path(tmp) / "test.cpp", Path(tmp) / ("test.exe" if os.name == "nt" else "test")
    cpp.write_text(FIXTURE + "\n" + "\n".join([
        function("void FileExpertSource::trace_file_access"),
        *(function(method) for method in METHODS if "advise_cpu" not in method),
        function("struct FileExpertSource::AdviseWorker") + ";",
        "FileExpertSource::FileExpertSource() = default; FileExpertSource::~FileExpertSource() = default;",
        function("void FileExpertSource::advise_cpu"),
        "using namespace basalt; constexpr uint64_t kAlign = 4096; struct FileHandle { int direct; int buffered; };",
        function("uint64_t round_up", loader),
        function("const uint8_t* read_staged", loader),
        function("bool read_direct", loader),
    ]) + MAIN)
    flags = (["/std:c++17", "/W4", "/WX", "/EHsc", "/I" + str(ROOT / "include"), str(cpp), "/Fe:" + str(exe)]
             if args.msvc else ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread", "-I", str(ROOT / "include"), str(cpp), "-o", str(exe)])
    subprocess.run([args.cxx, *flags], check=True, cwd=tmp)
    for value in ("0", "1"):
        for path in ("advice-truncated", "worker-truncated"):
            result = subprocess.run([str(exe), "ready", path, value], capture_output=True, text=True)
            assert result.returncode == 0 and result.stderr == "", (path, value, result)
    for value in ("0", "1"):
        for path in ("reader-direct", "reader-staged", "reader-fallback", "reader-failed"):
            result = subprocess.run([str(exe), "init", path, value], capture_output=True, text=True)
            assert result.returncode == 0, (path, result)
            expected = []
            if value == "1":
                if path == "reader-direct":
                    expected = ["reader=loader/direct fd=10 offset=0 bytes=4096"]
                else:
                    expected = ["reader=loader/staged fd=10 offset=0 bytes=4096"]
                    if path in ("reader-fallback", "reader-failed"):
                        expected.append("reader=loader/staged-buffered fd=20 offset=1 bytes=2")
            assert result.stderr.splitlines() == ["basalt expert-file: event=file-read-request " + e for e in expected]
    for value in ("0", "1"):
        subprocess.run([str(exe), "init", "worker-transition", value], check=True, capture_output=True)
        subprocess.run([str(exe), "ready", "worker-placement", value], check=True, capture_output=True)
    for value in ("0", "1"):
        result = subprocess.run([str(exe), "ready", "cumulative", value], capture_output=True, text=True)
        assert result.returncode == 0, result
        expected = []
        if value == "1":
            for caller, pathway, reason, count in [
                ("fixture/cumulative", "mapped-lookup", "no-resident-place", 1),
                ("fixture/cumulative", "extent-query", "file-eligible", 1),
                ("source/copy_blob", "mapped-copy", "explicit-file-copy", 1),
                ("fixture/cumulative", "mapped-lookup", "no-resident-place", 2),
            ]:
                expected.append(f"basalt expert-file: phase=runtime origin=fixture/cumulative caller={caller} "
                                f"pathway={pathway} reason={reason} layer=1 expert=1 bytes=2 counter_file_reads={count}")
        assert result.stderr.splitlines() == expected, result
    checks = 0
    for value in ("unset", "0", "1", "2"):
        for stage in ("init", "ready", "ram", "override", "thread", "broken", "startup-verify"):
            for path in ("blob", "copy_blob", "copy_from_files", "equals_file", "file_extent", "advise_pairs", "advise_cpu", "invalid", "context"):
                if stage == "broken" and path not in ("blob", "copy_blob", "invalid", "context"):
                    continue
                result = subprocess.run([str(exe), stage, path, value], capture_output=True, text=True)
                assert result.returncode == 0, (value, stage, path, result)
                held = stage in ("ram", "override") and path in ("blob", "copy_blob", "file_extent")
                held |= stage != "init" and path in ("advise_pairs", "advise_cpu")
                traced = value == "1" and not held and path not in ("invalid", "context")
                if traced:
                    pathway = "copy_from_files" if path in ("copy_blob", "equals_file") else "advise_pairs" if path == "advise_cpu" else path
                    reason = {"copy_from_files": "explicit-file-copy", "advise_pairs": "read-ahead",
                              "file_extent": "file-eligible", "blob": "no-resident-place"}[pathway]
                    if stage == "broken" and path == "blob": reason = "resident-address-unavailable"
                    caller = {"equals_file": "source/equals_file", "copy_blob": "source/copy_blob"}.get(path, "fixture/caller")
                    if stage == "startup-verify" and path == "blob": caller = "startup-verify/peer"
                    if path == "advise_cpu": caller = "source/read-ahead-worker"
                    origin = "source/read-ahead-worker" if path == "advise_cpu" else "fixture/caller"
                    pathway = {"blob": "mapped-lookup", "copy_from_files": "mapped-copy",
                               "file_extent": "extent-query", "advise_pairs": "read-ahead-advice"}[pathway]
                    counter = int(path == "blob" and stage != "init")
                    phase = "startup" if stage == "init" else "startup-validation" if stage == "startup-verify" else "runtime"
                    expected = (f"basalt expert-file: phase={phase} "
                                f"origin={origin} caller={caller} pathway={pathway} reason={reason} layer=1 expert=1 "
                                f"bytes=2 counter_file_reads={counter}\n")
                else:
                    expected = ""
                assert result.stderr == expected, (value, stage, path, result.stderr, expected)
                assert result.stdout == ""
                checks += 1
    print(f"expert_file_fallback_test: CPU fixture passed ({checks} lookup cases, 8 reader cases, 4 truncated-advice cases, 2 worker stress cases, 2 cumulative cases; CPU fixture only)")

assert not missing_scopes, "missing trace scope before blob: " + ", ".join(missing_scopes)
print("expert_file_fallback_test: PASS")
