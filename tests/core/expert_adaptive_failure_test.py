"""Failure-inject real generation fences and primary adaptive refill bookkeeping."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
decode = (root / 'src/models/qwen4exp/load/decode.cpp').read_text()
tiers = (root / 'src/models/qwen4exp/serve/tiers.cpp').read_text()
def lambda_text(source, marker):
    start = source.index(marker)
    opening = source.index('{', start)
    depth = 0
    for i in range(opening, len(source)):
        depth += (source[i] == '{') - (source[i] == '}')
        if depth == 0:
            return source[start:i+2]
    raise ValueError(marker)

apply = lambda_text(decode, 'auto apply_pending =')
cleanup = lambda_text(decode, 'auto cleanup_adapt =')
record_block = lambda_text(decode, 'if (!swaps.empty())')[:-1]
loop = tiers[tiers.index('    const auto abandon =', tiers.index('bool Engine::adapt()')):]
loop = loop[:loop.index('    if (!swaps.empty())')]
assert 'pending_spare.push_back(pair)' in loop and loop.index('cudaMemcpyAsync(') < loop.index('pending_spare.push_back(pair)')
assert 'generation adaptive refill enqueue' in decode and 'generation adaptive event record' in decode
fences = tiers[tiers.index('    if (wait) {', tiers.index('void Engine::apply_pending')):]
fences = fences[:fences.index('    for (auto& st : stages) st->adapt_live = false;')]
prefix = r'''
#include "basalt/core/dma_fail_stop.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <memory>
#include <vector>
#include <utility>
using std::size_t;
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaErrorNotReady=2,cudaErrorInvalidValue=3,cudaMemcpyHostToDevice=1;
int sync_status=0, query_status=0, copy_count=0, fail_copy=0, record_status=0;
std::vector<std::pair<int32_t,int32_t>>* observed_spares=nullptr;
size_t queued_spares=0;
template<class T> int cudaEventSynchronize(T) { return sync_status; }
template<class T> int cudaEventQuery(T) { return query_status; }
template<class T> int cudaStreamSynchronize(T) { if (observed_spares) queued_spares=observed_spares->size(); return sync_status; }
template<class T, class U> int cudaEventRecord(T,U) { return record_status; }
template<class T> int cudaEventDestroy(T) { return 0; }
template<class T> int cudaStreamDestroy(T) { return 0; }
int cudaMemcpyAsync(void*,const void*,size_t,int,int) { return ++copy_count==fail_copy ? 1:0; }
int cudaGetLastError() { return 1; }
const char* cudaGetErrorString(int) { return "injected"; }
namespace basalt::log { template<class... T> void error(const char*,const char*,T...) {} }
namespace basalt::core {
constexpr int kNotResident=-1;
struct OnDevice { explicit OnDevice(int) {} };
}
namespace basalt::kernels::cpu {
struct Layout { size_t blob_size(int,int) const { return 1; } };
const Layout& expert_layout() { static Layout l; return l; }
}
struct Source { int commits=0,releases=0; uint8_t data[8]{};
 void commit_exchanges(){++commits;} void release(int,int){++releases;} void prefetch(int,int){}
 const uint8_t* blob(int,int){return data;}
};
struct Cache { uint8_t data[4]{}; void* device_slot(int){return data;} };
struct GpuStage { int dev=0,adapt_stream=0,adapt_ev=0; bool adapt_live=false; Cache cache; };
struct Peer { bool valid(){return false;} bool has(int,int){return false;} };
struct Swap { int layer,in,out; };
struct Sentinel { ~Sentinel(){std::fprintf(stderr,"DESTRUCTOR\n");} };
'''
generation = r'''
int gen(const std::string& mode) {
 Sentinel sentinel; Source src; Source* srcp=&src;
 struct { int n_expert=2; } g;
 void* adapt_ev=(void*)1; void* adapt_stream=(void*)1; bool adapt_ev_live=true;
 std::vector<std::pair<int32_t,int32_t>> pending{{0,0}};
 std::vector<int> host_res{-1,0}; int* d_res=nullptr;
 auto res_put=[](int*){};
 APPLY
 CLEANUP
 if(mode=="gen-sync") { sync_status=1; apply_pending(true); return 9; }
 if(mode=="gen-query") { query_status=1; apply_pending(false); return 9; }
 if(mode=="gen-clean") { pending.clear(); adapt_ev_live=false; sync_status=1; cleanup_adapt(); return 9; }
 if(mode=="gen-record") { std::vector<int> swaps{1}; record_status=1; RECORD_BLOCK return 9; }
 query_status=cudaErrorNotReady; apply_pending(false); assert(src.commits==0 && pending.size()==1);
 query_status=0; apply_pending(false); assert(src.commits==1 && src.releases==1 && pending.empty());
 return 0;
}
'''.replace('APPLY',apply).replace('CLEANUP',cleanup).replace('RECORD_BLOCK',record_block)
serving = r'''
bool serve(const std::vector<Swap>& swaps, std::vector<std::pair<int32_t,int32_t>>& pending_spare) {
 std::vector<std::pair<int32_t,int32_t>> planned_spare{{0,0},{0,1}}, pending;
 struct { int n_expert=4; } g;
 std::vector<int> host_res{-1,-1,0,1}; Source source; Source* srcp=&source;
 Cache xcache; bool multi_gpu=false,timing=false; int adapt_stream=1;
 std::vector<std::unique_ptr<GpuStage>> stages; Peer peer; std::vector<std::vector<int>> promoted;
 struct Counter { void fetch_add(size_t,std::memory_order){} } adapt_in_bytes;
 auto stage_of=[](int){return 0;};
 auto res_upload=[](){};
 observed_spares=&pending_spare;
 LOOP
 return true;
}
'''.replace('LOOP',loop)
serving += r'''
bool sync_event(int, const char*) { return sync_status == 0; }
void serve_fences(bool wait, bool stage) {
 Sentinel sentinel; int adapt_ev=1;
 std::vector<std::unique_ptr<GpuStage>> stages;
 if (stage) { stages.emplace_back(new GpuStage); stages[0]->adapt_live=true; }
 FENCES
}
'''.replace('FENCES', fences)
main = r'''
int main(int argc,char**argv) {
 assert(argc==2); std::string mode=argv[1];
 if(mode.compare(0,3,"gen")==0) return gen(mode);
 if(mode == "serve-sync" || mode == "serve-query") {
   if(mode == "serve-sync") sync_status=1; else query_status=1;
   serve_fences(mode == "serve-sync", false); return 9;
 }
 if(mode == "serve-not-ready") { query_status=cudaErrorNotReady; serve_fences(false, true); return 0; }
 if(mode == "serve-drain") { Sentinel sentinel; sync_status=1; fail_copy=1; std::vector<std::pair<int32_t,int32_t>> p; serve({{0,0,2}},p); return 9; }
 std::vector<std::pair<int32_t,int32_t>> pending;
 fail_copy = mode == "partial-first" ? 1 : mode == "partial-second" ? 2 : 0;
 bool result=serve({{0,0,2},{0,1,3}},pending);
 if (mode == "partial-first") assert(!result && pending.empty());
 else if (mode == "partial-second") assert(!result && pending.empty() && queued_spares==1);
 else assert(result && pending.size()==2);
}
'''
with tempfile.TemporaryDirectory(prefix='basalt-adapt-failure-') as d:
    cpp, exe = Path(d)/'test.cpp',Path(d)/'test'
    cpp.write_text('#include <atomic>\n'+prefix+generation+serving+main)
    subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-I',str(root/'include'),str(cpp),'-o',str(exe)],check=True)
    for mode in ('gen-sync','gen-query','gen-clean','gen-record','serve-sync','serve-query','serve-drain'):
        result=subprocess.run([str(exe),mode],capture_output=True,text=True)
        assert result.returncode==1 and 'DMA completion uncertain' in result.stderr and 'DESTRUCTOR' not in result.stderr,(mode,result)
    for mode in ('gen-ok','partial-first','partial-second','all','serve-not-ready'):
        subprocess.run([str(exe),mode],check=True,capture_output=True)
print('expert_adaptive_failure_test: PASS (generation fences and partial refill bookkeeping)')
