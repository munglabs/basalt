"""CPU regression exercising extracted production spare and exchange methods.

The harness substitutes storage and device dependencies, not the algorithms under test.
"""
from pathlib import Path
import argparse
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--cxx', default='c++')
parser.add_argument('--msvc', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
source = (root / 'src/core/expert_source_homes.cpp').read_text()

def method(signature):
    start = source.index(signature)
    pos = source.index('{', start)
    depth = 0
    for i in range(pos, len(source)):
        if source[i] == '{':
            depth += 1
        elif source[i] == '}':
            depth -= 1
            if depth == 0:
                return source[start:i + 1]
    raise ValueError(signature)

prefix = r'''
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <unordered_map>
#include <utility>
#include <cassert>
#include "basalt/core/dma_fail_stop.hpp"
using std::size_t;
struct FileExpertSource {
    static constexpr uint64_t kNoComplement = ~uint64_t{0};
    bool complement_ready_ = true;
    struct PrivateArena { bool valid() const { return false; } } complement_shared_;
    uint64_t complement_bytes_ = 0;
    int64_t n_layers_ = 1, n_expert_ = 4;
    std::vector<uint64_t> sizes{4, 8, 4, 8}, layer_blob_bytes_{8};
    std::unordered_map<uint64_t, uint64_t> spare_cap_;
    std::vector<uint64_t> complement_offsets_{0, kNoComplement, 4, kNoComplement};
    std::vector<std::pair<uint64_t,uint64_t>> spare_free_, spare_taken_;
    std::vector<const uint8_t*> override_;
    struct Exchange { size_t in, out; int64_t q; uint64_t bytes; };
    std::vector<Exchange> staged_;
    struct ExchangeRequest { int32_t layer, in, out; int64_t q; };
    uint8_t arena[64] = {}, buffers[4][16] = {};
    uint64_t blob_bytes_at(int64_t, int64_t e) const { return sizes[e]; }
    uint64_t homes_start() const { return 64; }
    const uint8_t* host_at(uint64_t off, uint64_t bytes) const { return off <= 64 && bytes <= 64-off ? arena+off : nullptr; }
    bool has_resident(int64_t l, int64_t e) const { return l == 0 && e >= 0 && e < n_expert_ && complement_offsets_[e] != kNoComplement; }
    uint8_t* exchange_buffer(int64_t q) const { return q >= 0 && q < 4 ? const_cast<uint8_t*>(buffers[q]) : nullptr; }
    int64_t exchanges_ = 0, blobs_ = 4;
    int64_t exchange_capacity() const { return 4; }
    bool complement_ready() const { return complement_ready_; }
    uint8_t* spare_take(int64_t, uint64_t&, int64_t);
    bool spare_land(int64_t, int64_t, uint64_t);
    bool spare_release(int64_t, int64_t);
    void spare_return(int64_t, uint64_t);
    bool stage_exchange(int64_t, int64_t, int64_t, int64_t);
    bool stage_exchange_batch(const std::vector<ExchangeRequest>&);
};
'''
names = ['uint8_t* FileExpertSource::spare_take', 'bool FileExpertSource::spare_land',
         'bool FileExpertSource::spare_release', 'void FileExpertSource::spare_return',
         'bool FileExpertSource::stage_exchange(', 'bool FileExpertSource::stage_exchange_batch']
helpers = (root / 'src/models/qwen4exp/load/helpers.hpp').read_text()
start = helpers.index('template <class Swap, class CopyBack, class Wait>')
end = helpers.index('\n}\n', start) + 2
helper_prefix = r'''
namespace basalt::core { using FileExpertSource = ::FileExpertSource; }
namespace basalt::kernels::cpu {
struct Layout { bool has_per_expert(int64_t) const { return true; } uint64_t blob_size(int64_t, int64_t e) const { return e == 1 ? 8 : 4; } };
const Layout& expert_layout() { static Layout value; return value; }
}
struct Swap { int32_t layer, in, out; };
'''
helper = helpers[start:end]
main = r'''
int main() {
    FileExpertSource s;
    s.spare_free_.push_back({16, 8});
    uint64_t off = 0;
    assert(s.spare_take(0, off, 0) && off == 16);
    s.spare_return(0, off);
    assert(s.spare_free_.size() == 1 && s.spare_free_[0].second == 8);
    assert(s.spare_take(0, off, 1) && off == 16);
    assert(s.spare_land(0, 1, off));
    assert(s.spare_release(0, 1));
    assert(s.spare_free_[0].second == 8);
    assert(s.spare_take(0, off, 0));
    assert(s.spare_land(0, 3, off));
    assert(s.spare_release(0, 3));
    assert(s.spare_free_[0].second == 8); // expert 3 is eight bytes
    assert(s.spare_take(0, off, 0));
    s.sizes[3] = 4;
    assert(s.spare_land(0, 3, off));
    assert(s.spare_release(0, 3));
    assert(s.spare_free_[0].second == 8); // the allocation retains its recorded capacity
    assert(s.spare_take(0, off, 1));
    s.spare_return(0, off);
    s.sizes[3] = 8;
    assert(!s.stage_exchange_batch({{0, 0, 3, 0}})); // 4 cannot hold 8
    assert(s.staged_.empty() && (s.override_.empty() || s.override_[3] == nullptr));
    // First exchange is valid, second is not: batch must roll back the first.
    s.sizes[3] = 4;
    assert(!s.stage_exchange_batch({{0, 0, 3, 0}, {0, 2, 1, 1}}));
    assert(s.staged_.empty() && s.override_[3] == nullptr);
    assert(s.stage_exchange_batch({{0, 0, 3, 0}}));
    assert(s.staged_.size() == 1 && s.override_[3] != nullptr);
    FileExpertSource t;
    t.sizes[3] = 4;
    std::vector<int32_t> host{-1, 0, -1, 1};
    std::vector<Swap> swaps{{0, 0, 3}, {0, 2, 1}};
    int copies = 0, waits = 0;
    assert(resident_stage_swaps(t, host, 4, swaps,
        [&](int32_t, int32_t, int32_t, uint8_t*) { ++copies; return true; },
        [&]() { ++waits; return true; }));
    assert(copies == 1 && waits == 1 && swaps.size() == 1 && t.staged_.size() == 1);
    FileExpertSource failure;
    failure.sizes[3] = 4;
    std::vector<Swap> failed{{0, 0, 3}};
    int drained = 0;
    assert(!resident_stage_swaps(failure, host, 4, failed,
        [](int32_t, int32_t, int32_t, uint8_t*) { return false; },
        [&]() { ++drained; return true; }));
    assert(drained == 1 && failure.staged_.empty());
}
'''
with tempfile.TemporaryDirectory(prefix='basalt-variable-swap-') as d:
    cpp, exe = Path(d) / 'test.cpp', Path(d) / 'test'
    cpp.write_text(prefix + '\n'.join(method(n) for n in names) + helper_prefix + helper + main)
    flags = (['/std:c++17', '/W4', '/WX', '/EHsc', '/I' + str(root / 'include'), str(cpp), '/Fe:' + str(exe)] if args.msvc
             else ['-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'include'), str(cpp), '-o', str(exe)])
    subprocess.run([args.cxx, *flags], check=True, cwd=d)
    subprocess.run([str(exe)], check=True)
print('expert_variable_swap_test: PASS (production methods with CPU fixture)')
