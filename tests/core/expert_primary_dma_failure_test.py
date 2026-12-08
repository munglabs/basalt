"""Inject failures into the production primary-tier spare-swap template."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
source = (root / 'src/models/qwen4exp/serve/tiers.cpp').read_text()
start = source.index('template <class Swap, class CopyBack, class Wait>')
opening = source.index('{', start)
depth = 0
for i in range(opening, len(source)):
    depth += (source[i] == '{') - (source[i] == '}')
    if depth == 0:
        template = source[start:i+1]
        break
else:
    raise ValueError('template not closed')
prefix = r'''
#include "basalt/core/dma_fail_stop.hpp"
#include <vector>
#include <utility>
#include <cstdint>
#include <string>
#include <cassert>
using std::size_t;
int cudaPeekAtLastError() { return 1; }
const char* cudaGetErrorString(int) { return "injected"; }
namespace basalt::log { template<class... T> void error(const char*, const char*, T...) {} }
namespace basalt::core {
struct FileExpertSource {
    uint8_t data[4]{}; int returned=0, landed=0;
    bool resident[4]{true,true,false,false};
    bool complement_ready() const { return true; }
    bool has_resident(int,int e) const { return resident[e]; }
    uint8_t* spare_take(int,int e,uint64_t& off) { off=e; return &data[e]; }
    void spare_return(int,uint64_t) { ++returned; std::fprintf(stderr,"RETURNED\n"); }
    bool spare_land(int,int e,uint64_t) { ++landed; resident[e]=true; return true; }
    void spare_release(int,int e) { assert(resident[e]); resident[e]=false; }
};
}
struct Swap { int layer,in,out; };
struct Sentinel { ~Sentinel() { std::fprintf(stderr,"DESTRUCTOR\n"); } };
'''
main = r'''
int main(int argc,char** argv) {
    assert(argc==2); Sentinel guard;
    basalt::core::FileExpertSource src;
    std::vector<int32_t> res{-1,-1,0,1};
    std::vector<Swap> swaps{{0,0,2},{0,1,3}};
    std::vector<std::pair<int32_t,int32_t>> released;
    int copies=0;
    const std::string mode=argv[1];
    bool result=resident_spare_swaps(src,res,4,swaps,
        [&](int,int,int,uint8_t*) { return ++copies != 2 || (mode != "copy" && mode != "copy-drained"); },
        [&]() { return mode != "wait" && mode != "copy"; },released);
    if(mode == "retry") {
        assert(result && src.landed==2 && released.size()==2);
        // Only the first refill queued and landed; the second victim already has a RAM home.
        src.spare_release(0,0);
        swaps={{0,1,3}}; released.clear(); copies=0;
        assert(resident_spare_swaps(src,res,4,swaps,
            [&](int,int,int,uint8_t*) { ++copies; return true; },
            []() { return true; },released));
        assert(copies==0 && released.size()==1 && released[0]==std::make_pair(0,1));
        src.spare_release(released[0].first,released[0].second);
        assert(!src.has_resident(0,1) && src.has_resident(0,3));
    }
    else if(mode == "success") assert(result && src.landed==2 && src.returned==0 && released.size()==2);
    else if(mode == "copy-drained") assert(!result && src.returned==2 && released.empty());
    else return 9;
}
'''
with tempfile.TemporaryDirectory(prefix='basalt-primary-dma-') as d:
    cpp, exe = Path(d)/'test.cpp',Path(d)/'test'
    cpp.write_text(prefix+template+main)
    subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror','-I',str(root/'include'),str(cpp),'-o',str(exe)],check=True)
    for mode in ('wait','copy'):
        result=subprocess.run([str(exe),mode],capture_output=True,text=True)
        assert result.returncode==1 and 'DMA completion uncertain' in result.stderr and 'RETURNED' not in result.stderr and 'DESTRUCTOR' not in result.stderr,(mode,result)
    for mode in ('success', 'copy-drained', 'retry'):
        subprocess.run([str(exe),mode],check=True,capture_output=True)
print('expert_primary_dma_failure_test: PASS (wait and rollback fail-stop; successful landing)')
