"""Exercise the production exclusive-eviction block with deterministic CUDA failures."""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[2] / 'src/core/peer_experts.cpp').read_text()

def block_at(start):
    opening = source.index('{', start)
    depth = 0
    for i in range(opening, len(source)):
        depth += (source[i] == '{') - (source[i] == '}')
        if not depth:
            return source[start:i + 1]
    raise ValueError('unclosed block')

adapt = source.index('bool PeerExperts::adapt(')
exclusive = block_at(source.index('    if (fsrc_ != nullptr) {', adapt))
abort = block_at(source.index('bool PeerExperts::abort_evictions()'))
prefix = r'''
#include <vector>
#include <cstdint>
#include <string>
#include <cassert>
using std::size_t;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaMemcpyDeviceToHost = 1;
int copies = 0, fail_copy = 0, event_fail = 0, drain_fail = 0, drains = 0;
int cudaMemcpyAsync(void*, const void*, size_t, int, int) { return ++copies == fail_copy ? 1 : 0; }
int cudaEventRecord(int, int) { return event_fail; }
int cudaStreamSynchronize(int) { ++drains; return drain_fail; }
struct Fatal {};
[[noreturn]] void peer_fail_stop(const char*, int) { throw Fatal{}; }
bool ck(int error, const char*, std::string& err) { if (!error) return true; err = "failure"; return false; }
struct Source {
    uint8_t mem[4]{};
    std::vector<uint64_t> returned;
    bool has_resident(int, int e) const { return e < 2; }
    uint8_t* spare_take(int, int e, uint64_t& off) { off = e; return &mem[e]; }
    void spare_return(int, uint64_t off) { returned.push_back(off); }
};
struct Swap { int layer, in, out; };
struct PeerExperts {
    static constexpr uint64_t kHasPlace = ~uint64_t{0};
    struct Evict { int layer, in, out, slot; uint64_t off; };
    std::vector<Evict> evicting_;
    bool evict_abort_pending_ = false;
    Source* fsrc_;
    int n_expert_ = 4, refill_ = 0, evict_ev_ = 0;
    std::vector<int> res_{-1,-1,0,1};
    struct Cache { const void* device_slot(int) { return nullptr; } } cache_;
    struct Layout { size_t blob_size(int, int) const { return 1; } } lay;
    bool abort_evictions();
    bool run(const std::vector<Swap>& swaps, std::string& err) EXCLUSIVE
};
'''.replace('EXCLUSIVE', '{' + exclusive + ' return true; }')
main = r'''
int main() {
    Source s; PeerExperts p; p.fsrc_ = &s; std::string err;
    std::vector<Swap> swaps{{0,0,2},{0,1,3}};
    fail_copy = 2;
    assert(!p.run(swaps, err));
    assert(drains == 1 && s.returned.size() == 2 && p.evicting_.empty() && !p.evict_abort_pending_);
    s.returned.clear(); copies = drains = 0; fail_copy = 0; event_fail = 1;
    assert(!p.run(swaps, err));
    assert(drains == 1 && s.returned.size() == 2 && p.evicting_.empty());
    s.returned.clear(); copies = drains = 0; fail_copy = 2; event_fail = 0; drain_fail = 1;
    bool fatal = false;
    try { (void) p.run(swaps, err); } catch (const Fatal&) { fatal = true; }
    assert(fatal && drains == 1 && s.returned.empty() && p.evicting_.size() == 2 && p.evict_abort_pending_);
    drain_fail = 0;
    assert(p.abort_evictions());
    assert(s.returned.size() == 2 && p.evicting_.empty() && !p.evict_abort_pending_);
}
'''
with tempfile.TemporaryDirectory(prefix='basalt-peer-evict-') as d:
    cpp, exe = Path(d)/'test.cpp', Path(d)/'test'
    cpp.write_text(prefix + abort + main)
    subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', str(cpp), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print('expert_peer_eviction_failure_test: PASS (production eviction block with CUDA stubs)')
