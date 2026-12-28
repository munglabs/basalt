"""CPU fixture for the actual Qwen4Exp source-report body and baseline initializers.

No CUDA, model, services or disk-I/O claims. Lifecycle checks are structural.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "src/models/qwen4exp"
state = (MODEL / "serve/engine.hpp").read_text()
finish = (MODEL / "serve/commands.cpp").read_text()
start = finish.index("void Engine::report_source_counts(")
opening = finish.index("{", start)
depth, end = 1, opening + 1
while depth:
    depth += (finish[end] == "{") - (finish[end] == "}")
    end += 1
report = finish[start:end]
initializers = state.split("Context(context),", 1)[1].split("{}", 1)[0]
fields = state.split("    const int64_t source_ram_before_runtime;", 1)[1].split("    using Context::o;", 1)[0]
fields = "const int64_t source_ram_before_runtime;" + fields

# Runtime construction follows successful validation and precedes execute(), not just its serving loop.
load = (MODEL / "load/prompt_split.cpp").read_text()
assert load.index("if (!step(err))") < load.index("return dispatch(context)")
dispatch = (MODEL / "load/dispatch.cpp").read_text()
assert "serve::run(" in dispatch
commands = finish
assert commands.index("Engine engine(context)") < commands.index("engine.serve()")
assert "e_.report_source_counts(hits)" in (MODEL / "serve/session.cpp").read_text()
assert "report_expert_source_counts(dc.hits)" in (ROOT / "src/program/serve/session_runtime.hpp").read_text()
assert "report_expert_source_counts(sl.sum_hits + lc.hits)" in (ROOT / "src/program/serve/slot_window.cpp").read_text()
# The check still compares the GPU bytes with the source after the load pass.
cache = (MODEL / "load/cache_fill.cpp").read_text()
assert "xcache.verify_slot(" in cache and "srcp->blob(profile[0].first, profile[0].second)" in cache

fixture = r'''
#include "basalt/log.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
struct Source {
    int64_t ram = 0, files = 0;
    uint64_t bytes = 0;
    bool ready = true;
    int64_t ram_reads() const { return ram; }
    int64_t file_reads() const { return files; }
    uint64_t file_read_bytes() const { return bytes; }
    bool complement_ready() const { return ready; }
    uint64_t resident_bytes() const { return 0; }
    int64_t exchanges() const { return 0; }
};
struct Context { Source& src; Source* srcp; };
struct Engine {
    Source& src;
    Source* srcp;
    explicit Engine(Context& context) : src(context.src), srcp(context.srcp),
''' + initializers + " {}\n" + fields + "};\n" + report + r'''
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const int mode = std::atoi(argv[1]);
    Source s;
    // Nonzero baselines, zero baselines, and bytes with no counted lookups.
    if (mode == 1) { s.ram = 4; s.files = 1; s.bytes = 2764816; }
    if (mode == 2) { s.bytes = 2764816; s.ready = false; }
    const Source baseline = s;
    Context ctx{s, &s};
    Engine runtime(ctx);
    runtime.report_source_counts(7);
    // Mode 2 models pre-planning mapped lookups/copies without complement lookup counts.
    s.ram += 3; s.files += mode == 2 ? 0 : 2; s.bytes += 5529632;
    runtime.report_source_counts(8);
    runtime.report_source_counts(9); // reporting must not reset counters or move the baseline
    if (mode == 1) {
        const Source later = s;
        s.ram = baseline.ram - 1;
        runtime.report_source_counts(10); // RAM decrease alone
        s = later; s.files = baseline.files - 1;
        runtime.report_source_counts(11); // lookup decrease alone
        s = later; s.bytes = baseline.bytes - 1;
        runtime.report_source_counts(12); // unsigned byte decrease alone
        s = {}; // a complete reset must not look like a zero interval
        runtime.report_source_counts(13);
        s = later;
        runtime.report_source_counts(14); // reporting never rebases, even after a decrease
    }
    Source arena;
    runtime.srcp = &arena;
    s.ready = false;
    runtime.report_source_counts(15); // no mmap-source report in arena mode
}
'''
parser = argparse.ArgumentParser()
parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
parser.add_argument("--msvc", action="store_true")
args = parser.parse_args()
with tempfile.TemporaryDirectory(prefix="basalt-source-accounting-") as tmp:
    cpp = Path(tmp) / "test.cpp"
    exe = Path(tmp) / ("test.exe" if os.name == "nt" else "test")
    cpp.write_text(fixture)
    flags = (["/std:c++17", "/W4", "/WX", "/EHsc", "/I" + str(ROOT / "include"), str(cpp), str(ROOT / "src/platform/log.cpp"), "/Fe:" + str(exe)]
             if args.msvc else ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "include"), str(cpp), str(ROOT / "src/platform/log.cpp"), "-o", str(exe)])
    subprocess.run([args.cxx, *flags], check=True, cwd=tmp)
    for mode in (0, 1, 2):
        run = subprocess.run([str(exe), str(mode)], check=True, capture_output=True, text=True)
        assert run.stdout == ""
        base_ram, base_files, base_bytes = (4, 1, 2764816) if mode == 1 else (0, 0, 2764816 if mode == 2 else 0)
        later = (base_ram + 3, base_files + (0 if mode == 2 else 2), base_bytes + 5529632)
        samples = [(base_ram, base_files, base_bytes), later, later]
        if mode == 1:
            samples += [(base_ram - 1, later[1], later[2]), (later[0], base_files - 1, later[2]),
                        (later[0], later[1], base_bytes - 1), (0, 0, 0), later]
        expected = []
        for i, (ram, files, byte_count) in enumerate(samples):
            ready = mode != 2
            if ready:
                expected.append("basalt serve: resident RAM: 0.00 GiB of experts in RAM, 0 exchanged with the "
                                f"VRAM tier, {files} blob reads from the file")
            # Preserve both existing cumulative log formats, including their reset values.
            expected.append(f"basalt serve: expert tiers: GPU {7+i} hits this request; since the start RAM "
                            f"{ram} blobs, files {files} blobs {byte_count / 1e6:.1f} MB read")
            if ram < base_ram or files < base_files or byte_count < base_bytes:
                since = "unavailable (counter decrease/reset)"
            else:
                since = (f"RAM {ram-base_ram} blobs, post-complement mapped lookups {files-base_files}, "
                         f"file-source {(byte_count-base_bytes) / 1e6:.1f} MB")
            expected.append(
                "basalt serve: expert source accounting: approximate independent counter snapshots; "
                f"before runtime construction (includes startup validation) RAM {base_ram} blobs, "
                f"post-complement mapped lookups {base_files}, file-source {base_bytes / 1e6:.1f} MB; "
                f"since runtime construction {since}; "
                "file-source MB includes pre-planning mapped lookups and file copies; "
                "logical accesses, not physical disk I/O or per-request counts")
        assert run.stderr.splitlines() == expected, run.stderr
print("source_accounting_test: PASS (construction/zero baselines, independent byte scope, no complement, "
      "repeated reports, each counter decrease/reset, arena suppression; CPU fixture only)")
