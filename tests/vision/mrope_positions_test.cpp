// tests/vision/mrope_positions_test.cpp - prompt positions with pictures and video groups against the reference
// (transformers 5.22.2 Qwen4ExpModel.get_rope_index on the same token runs; 900 a picture's pad, 901 a video group's,
// 5 text). CPU only.
#include "basalt/vision/mrope_positions.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::vision;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("mrope %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

struct Case {
    const char* name;
    std::vector<int64_t> ids;
    std::vector<int32_t> want;   // t, h, w per token
    std::vector<MediaGrid> grids;
};
}  // namespace

int main() {
    const std::vector<Case> cases = {
        // Hand-derived small grids exercise each axis and record order independently of chunking.
        {"text", {5,5,5}, {0,0,0,1,1,1,2,2,2}, {}},
        {"single cell", {5,900,5}, {0,0,0,1,1,1,2,2,2}, {{1,1,1}}},
        {"wide", {900,900,900,5}, {0,0,0,0,0,1,0,0,2,3,3,3}, {{3,3,1}}},
        {"tall", {900,900,900,5}, {0,0,0,0,1,0,0,2,0,3,3,3}, {{3,1,3}}},
        {"adjacent unequal pictures", {900,900,900,900,900,900,900,900,5},
         {0,0,0,0,0,1,0,0,2,0,1,0,0,1,1,0,1,2,3,3,3,3,4,3,5,5,5}, {{6,3,2},{2,1,2}}},
        // a 2x3 picture (grid 1x4x6)
        {"picture", {5,5,5,900,900,900,900,900,900,5,5,5,5},
         {0,0,0,1,1,1,2,2,2,3,3,3,3,3,4,3,3,5,3,4,3,3,4,4,3,4,5,6,6,6,7,7,7,8,8,8,9,9,9},
         {{6, 3, 2}}},
        // a video of three 2x3 groups (grid 3x4x6), each after three timestamp tokens and its start, before its end
        {"video", {5,5,5,5,5,5,901,901,901,901,901,901,5,5,5,5,5,901,901,901,901,901,901,5,5,5,5,5,901,901,901,901,901,901,5,5,5},
         {0,0,0,1,1,1,2,2,2,3,3,3,4,4,4,5,5,5,6,6,6,6,6,7,6,6,8,6,7,6,6,7,7,6,7,8,9,9,9,10,10,10,11,11,11,12,12,12,13,13,13,
          14,14,14,14,14,15,14,14,16,14,15,14,14,15,15,14,15,16,17,17,17,18,18,18,19,19,19,20,20,20,21,21,21,22,22,22,22,22,
          23,22,22,24,22,23,22,22,23,23,22,23,24,25,25,25,26,26,26,27,27,27},
         {{6, 3, 2}, {6, 3, 2}, {6, 3, 2}}},
        // a 2x3 picture of 3 rows (grid 1x6x4), then a video of two 4x1 groups (grid 2x2x8)
        {"picture and video", {5,5,900,900,900,900,900,900,5,5,5,5,5,901,901,901,901,5,5,5,901,901,901,901,5,5},
         {0,0,0,1,1,1,2,2,2,2,2,3,2,3,2,2,3,3,2,4,2,2,4,3,5,5,5,6,6,6,7,7,7,8,8,8,9,9,9,10,10,10,10,10,11,10,10,12,10,10,13,
          14,14,14,15,15,15,16,16,16,17,17,17,17,17,18,17,17,19,17,17,20,21,21,21,22,22,22},
         {{6, 2, 3}, {4, 4, 1}, {4, 4, 1}}},
    };
    const std::vector<int64_t> pads = {900, 901};
    for (const Case& c : cases) {
        const int64_t n = (int64_t) c.ids.size();
        std::vector<int32_t> pos((size_t) (n + 4) * 3, -1);
        std::vector<int64_t> runs;
        const std::string err = mrope_positions(c.ids.data(), n, pads, c.grids, n + 4, pos.data(), runs);
        check(err.empty(), std::string(c.name) + ": accepted" + (err.empty() ? "" : " (" + err + ")"));
        check(std::vector<int32_t>(pos.begin(), pos.begin() + n * 3) == c.want, std::string(c.name) + ": expected positions");
        const int32_t last = c.want[(size_t) (n - 1) * 3];
        bool suffix = true;
        for (int64_t cell = n; cell < n + 4; ++cell)
            for (int a = 0; a < 3; ++a) suffix = suffix && pos[(size_t) cell * 3 + a] == last + 1 + cell - n;
        check(suffix, std::string(c.name) + ": every future axis continues");
        check(runs.size() == c.grids.size(), std::string(c.name) + ": one run per grid");

    }
    // mismatches are refused
    std::vector<int32_t> pos(64 * 3);
    std::vector<int64_t> runs;
    const std::vector<int64_t> two = {5, 900, 900, 5, 901, 901, 5};
    check(mrope_positions(two.data(), 7, pads, {{2, 2, 1}}, 64, pos.data(), runs).find("more images than the embeddings") != std::string::npos,
          "a run with no grid left");
    check(mrope_positions(two.data(), 7, pads, {{2, 2, 1}, {2, 2, 1}, {2, 2, 1}}, 64, pos.data(), runs).find("more images than the prompt") != std::string::npos,
          "a grid with no run left");
    check(mrope_positions(two.data(), 7, pads, {{3, 3, 1}, {2, 2, 1}}, 64, pos.data(), runs).find("fewer pad tokens") != std::string::npos,
          "a run shorter than its grid");
    const std::vector<int64_t> tail = {5, 901, 901};
    check(mrope_positions(tail.data(), 3, pads, {{2, 2, 1}}, 64, pos.data(), runs).find("cannot end") != std::string::npos,
          "a prompt ending in a run");
    const std::vector<int64_t> mixed = {900,901,5};
    check(!mrope_positions(mixed.data(), 3, pads, {{2,2,1}}, 64, pos.data(), runs).empty(),
          "a grid cannot cross image/video pad types");
    for (const MediaGrid grid : {MediaGrid{0,1,1}, {2,0,2}, {2,2,0}, {2,2,2},
                                 {2,std::numeric_limits<int64_t>::max(),2}}) {
        std::fill(pos.begin(), pos.end(), -7);
        check(!mrope_positions(two.data(), 7, pads, {grid}, 64, pos.data(), runs).empty(), "invalid grid refused");
        check(pos == std::vector<int32_t>(64 * 3, -7), "invalid grid writes no positions");
    }
    check(!mrope_positions(two.data(), 7, pads, {}, 6, pos.data(), runs).empty(), "short capacity refused");
    check(!mrope_positions(two.data(), -1, pads, {}, 64, pos.data(), runs).empty(), "negative length refused");
    check(!mrope_positions(nullptr, 1, pads, {}, 64, pos.data(), runs).empty(), "missing tokens refused");
    check(!mrope_positions(two.data(), 7, pads, {}, 64, nullptr, runs).empty(), "missing table refused");
    check(!mrope_positions(nullptr, 0, pads, {}, int64_t{1} + std::numeric_limits<int32_t>::max(), nullptr, runs).empty(),
          "positions must fit int32");
    // A failed media mapping followed by text and different media reuses the buffer without stale axes/runs.
    const std::vector<int64_t> text(7, 5);
    check(mrope_positions(text.data(), 7, pads, {}, 64, pos.data(), runs).empty() && runs.empty(), "text resets media runs");
    bool identity = true;
    for (int c = 0; c < 64; ++c)
        for (int a = 0; a < 3; ++a) identity = identity && pos[c * 3 + a] == c;
    check(identity, "text restores every future cell to identity");
    check(mrope_positions(two.data(), 7, pads, {{2,1,2},{2,2,1}}, 64, pos.data(), runs).empty() &&
          runs == std::vector<int64_t>({1,4}) && pos[2*3+1] == 2 && pos[5*3+2] == 5,
          "different image/video grids after reset keep record order");
    {
        std::vector<int64_t> ids(17297, 5);
        std::fill(ids.begin() + 4095, ids.begin() + 4101, 900);
        std::fill(ids.begin() + 8191, ids.begin() + 8197, 900);
        std::vector<int32_t> tab((ids.size() + 64) * 3, -1);
        check(mrope_positions(ids.data(), (int64_t) ids.size(), pads, {{6,3,2},{6,2,3}},
                              (int64_t) ids.size() + 64, tab.data(), runs).empty(), "17297 cells with boundary-crossing images");
        auto at = [&](int c, int t, int h, int w) {
            return tab[c*3] == t && tab[c*3+1] == h && tab[c*3+2] == w;
        };
        check(runs == std::vector<int64_t>({4095,8191}), "boundary images retain absolute starts");
        check(at(4094,4094,4094,4094) && at(4095,4095,4095,4095) && at(4096,4095,4095,4096) &&
              at(4100,4095,4096,4097) && at(4101,4098,4098,4098), "first image across 4096");
        check(at(8191,8188,8188,8188) && at(8192,8188,8188,8189) && at(8196,8188,8190,8189) &&
              at(8197,8191,8191,8191), "second image across 8192 keeps compressed prefix");
        check(at(16384,16378,16378,16378) && at(17296,17290,17290,17290) &&
              at(17360,17354,17354,17354), "later chunk and decode suffix keep both image offsets");
    }
    const std::vector<int64_t> bad = {5, 900, 900, 5};
    check(!mrope_positions(bad.data(), 4, pads, {{2, 0, 2}}, 64, pos.data(), runs).empty(), "nx == 0 grid is refused");
    check(!mrope_positions(bad.data(), 4, pads, {{2, 2, 0}}, 64, pos.data(), runs).empty(), "ny == 0 grid is refused");
    check(!mrope_positions(bad.data(), 4, pads, {{0, 2, 1}}, 64, pos.data(), runs).empty(), "rows == 0 grid is refused");
    check(!mrope_positions(bad.data(), 4, pads, {{-1, 2, 1}}, 64, pos.data(), runs).empty(), "negative rows grid is refused");
    return failures ? 1 : 0;
}