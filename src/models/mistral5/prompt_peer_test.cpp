// src/models/mistral5/prompt_peer_test.cpp - the peer prompt path's pure split of a layer's router choices.
#include "models/mistral5/prompt_peer.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::models::mistral5::PromptPeer;
using basalt::models::mistral5::split_prompt_ids;

static int check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "prompt_peer_test: %s\n", what);
        return 1;
    }
    return 0;
}

int main() {
    int bad = 0;
    // Two rows, k=3, experts 0..4; the peer owns 1 and 3.
    const int rows = 2, k = 3;
    const int32_t ids[] = {0, 1, 3, 2, 1, -1};
    const uint8_t owner[] = {0, 1, 0, 1, 0};
    int32_t main_ids[rows * k], peer_ids[rows * k];
    split_prompt_ids(ids, owner, rows, k, main_ids, peer_ids);
    const int32_t want_main[] = {0, -1, -1, 2, -1, -1};
    const int32_t want_peer[] = {-1, 1, 3, -1, 1, -1};
    for (int i = 0; i < rows * k; ++i) {
        bad |= check(main_ids[i] == want_main[i], "the main card keeps the experts it owns");
        bad |= check(peer_ids[i] == want_peer[i], "the peer keeps the experts it owns");
        bad |= check((main_ids[i] >= 0) + (peer_ids[i] >= 0) <= 1, "a pair belongs to one card at most");
    }
    // Missing output arrays are allowed (only one side is needed), and a negative original choice stays dropped.
    int32_t only_main[] = {0, 0, 0, 0, 0, 0};
    split_prompt_ids(ids, owner, rows, k, only_main, nullptr);
    bad |= check(only_main[1] == -1 && only_main[2] == -1 && only_main[5] == -1, "only the main share is written");
    int32_t only_peer[] = {0, 0, 0, 0, 0, 0};
    split_prompt_ids(ids, owner, rows, k, nullptr, only_peer);
    bad |= check(only_peer[0] == -1 && only_peer[1] == 1 && only_peer[5] == -1, "only the peer share is written");
    // Two peers share this layer. Each valid choice must appear exactly once.
    const uint8_t split[] = {0, 1, 0, 2, 0};
    split_prompt_ids(ids, split, rows, k, main_ids, nullptr);
    using basalt::models::mistral5::peer_prompt_id;
    for (int i = 0; i < rows * k; ++i) {
        const auto a = peer_prompt_id(ids[i], 5, split, 0);
        const auto b = peer_prompt_id(ids[i], 5, split, 1);
        bad |= check(main_ids[i] == want_main[i], "main excludes both peer shares");
        bad |= check(a == (ids[i] == 1 ? 1 : -1) && b == (ids[i] == 3 ? 3 : -1), "only the owning peer receives a pair");
        bad |= check((a >= 0) + (b >= 0) + (main_ids[i] >= 0) == (ids[i] >= 0), "one destination per valid choice");
    }
    bad |= check(peer_prompt_id(5, 5, split, 0) == -1, "an out-of-range choice is ignored");
    // No owner: everything stays on the main card.
    const uint8_t none[] = {0, 0, 0, 0, 0};
    split_prompt_ids(ids, none, rows, k, main_ids, peer_ids);
    for (int i = 0; i < rows * k; ++i)
        bad |= check(main_ids[i] == ids[i] && peer_ids[i] == -1, "an unowned pair stays on the main card");
    // No active peers: the helper object holds no cards.
    PromptPeer p;
    bad |= check(!p.any() && !p.active(0) && p.tile_rows(0) == 0, "a fresh peer prompt runs no cards");
    return bad ? 1 : 0;
}
