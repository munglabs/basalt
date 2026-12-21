"""Failure injection for production peer publication and fail-stop fencing."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
src = (root / 'src/core/peer_experts.cpp').read_text()
tiers = (root / 'src/models/qwen4exp/serve/tiers.cpp').read_text()
def method(signature):
    start = src.index(signature)
    opening = src.index('{', start)
    depth = 0
    for i in range(opening, len(src)):
        depth += (src[i] == '{') - (src[i] == '}')
        if depth == 0:
            return src[start:i+1]
    raise ValueError(signature)

close = method('void PeerExperts::close()')
assert close.index('peer_fail_stop("refill stream teardown"') < close.index('cache_.close()')
teardown_check = close[close.index('        const cudaError_t drain ='):close.index('        if (fsrc_ != nullptr)')]
assert 'peer.has_pending() && peer.issue_pending(true)' in tiers
assert 'x.has_pending() && x.issue_pending(true)' in tiers
prefix = r'''
#include <vector>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cassert>
using std::size_t;
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaErrorNotReady=2, cudaMemcpyHostToDevice=1, kNotResident=-1;
int rec=0, sync_err=0, query_err=0;
const char* cudaGetErrorString(int) { return "injected"; }
int cudaEventRecord(int, int) { return rec; }
int cudaEventSynchronize(int) { return sync_err; }
int cudaEventQuery(int) { return query_err; }
int cudaStreamSynchronize(int) { return sync_err; }
int cudaMemcpyAsync(void*,const void*,size_t,int,int) { return 0; }
struct On { explicit On(int) {} };
namespace basalt::core { struct ExpertFileTraceScope { explicit ExpertFileTraceScope(const char*) {} }; }
namespace basalt::log { template<class... T> void warn(const char*,const char*,T...) {} template<class... T> void error(const char*,const char* fmt,T... args) { std::fprintf(stderr, fmt, args...); } }
namespace basalt::kernels::cpu {
struct Layout { size_t blob_size(int,int) const { return 1; } };
const Layout& expert_layout() { static Layout l; return l; }
}
struct Source {
    int releases=0; uint8_t mem[8]{};
    const uint8_t* blob(int,int) { return mem; }
    bool has_resident(int,int) { return false; }
    bool spare_land(int,int,uint64_t) { return true; }
    void spare_return(int,uint64_t) {}
    void spare_release(int,int) { ++releases; }
};
struct PeerExperts {
    static constexpr uint64_t kHasPlace=~uint64_t{0};
    struct Evict { int layer,in,out,slot; uint64_t off; };
    std::vector<Evict> evicting_;
    std::vector<std::pair<int32_t,int32_t>> pending_;
    std::vector<int> res_{-1,0};
    Source* src_; Source* fsrc_;
    int device_=0, n_expert_=2, evict_ev_=0, refill_ev_=0, refill_=0, swaps_=0;
    bool evict_abort_pending_=false;
    struct Cache { uint8_t data[4]{}; void* device_slot(int) { return data; } } cache_;
    bool abort_evictions() { return false; }
    bool issue_pending(bool);
    void apply_pending(bool);
};
struct Sentinel { ~Sentinel() { std::fprintf(stderr,"DESTRUCTOR RAN\n"); } };
'''
main = r'''
int main(int argc, char** argv) {
    assert(argc == 2);
    Sentinel sentinel;
    Source s; PeerExperts p; p.src_ = p.fsrc_ = &s;
    if (std::string(argv[1]) == "teardown") {
        int refill_ = 1; sync_err = 1;
        TEARDOWN_CHECK
        std::fprintf(stderr, "CACHE FREED\n"); return 9;
    }
    if (std::string(argv[1]) == "record") {
        p.evicting_.push_back({0,0,1,0,0}); rec=1; p.issue_pending(true); return 9;
    }
    if (std::string(argv[1]) == "sync") {
        p.pending_.push_back({0,0}); sync_err=1; p.apply_pending(true); return 9;
    }
    if (std::string(argv[1]) == "query-error") {
        p.pending_.push_back({0,0}); query_err=1; p.apply_pending(false); return 9;
    }
    p.pending_.push_back({0,0}); query_err=cudaErrorNotReady; p.apply_pending(false);
    assert(p.res_[0] == -1 && s.releases == 0 && p.pending_.size() == 1);
    query_err=0; p.apply_pending(false);
    assert(p.res_[0] == 0 && s.releases == 1 && p.pending_.empty());
}
'''
with tempfile.TemporaryDirectory(prefix='basalt-peer-publish-') as d:
    cpp, exe = Path(d)/'test.cpp', Path(d)/'test'
    cpp.write_text(prefix + method('[[noreturn]] void peer_fail_stop') + method('bool PeerExperts::issue_pending') + method('void PeerExperts::apply_pending') + main.replace('TEARDOWN_CHECK', teardown_check))
    subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror',str(cpp),'-o',str(exe)],check=True)
    for mode in ('record', 'sync', 'query-error', 'teardown'):
        result = subprocess.run([str(exe), mode], capture_output=True, text=True)
        assert result.returncode == 1 and 'terminating without teardown' in result.stderr and 'DESTRUCTOR RAN' not in result.stderr and 'CACHE FREED' not in result.stderr, (mode,result)
    subprocess.run([str(exe),'ready'],check=True,capture_output=True)
print('expert_peer_publication_test: PASS (4 fail-stop cases; not-ready and completion; caller checks)')
