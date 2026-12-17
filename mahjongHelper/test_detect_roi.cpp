#include "detectROI.hpp"
#include "tile_tracker.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

using agariCalculator::fuuro;
using agariCalculator::fuuro_sig;
using agariCalculator::hai;
using agariCalculator::hai_equal;
using mahjongROI::ROIContext;
using mahjongROI::TFind;

std::map<int64_t, std::string> make_data_map() {
    std::map<int64_t, std::string> m;
    int64_t id = 0;
    for (const char suit : {'m', 'p', 's'}) {
        for (char d = '0'; d <= '9'; ++d) {
            m[id++] = std::string{d, suit};
        }
    }
    for (char d = '1'; d <= '7'; ++d) {
        m[id++] = std::string{d, 'z'};
    }
    m[id++] = "back";
    return m;
}

int label_for(const std::map<int64_t, std::string>& data_map,
              const std::string& name) {
    for (const auto& [k, v] : data_map) {
        if (v == name) {
            return static_cast<int>(k);
        }
    }
    assert(false && "Label not found in data_map");
    return -1;
}

yolo::obb make_tile(float cx, float cy, float w, float h, int label) {
    yolo::obb t;
    t.box = cv::RotatedRect(cv::Point2f(cx, cy), cv::Size2f(w, h), 0.0f);
    t.conf = 0.9f;
    t.label = label;
    return t;
}

constexpr float kVW = 40.0f;
constexpr float kVH = 56.0f;
constexpr float kHW = 56.0f;
constexpr float kHH = 40.0f;

void test_init_label_map(const std::map<int64_t, std::string>& data_map) {
    mahjongROI::init_label_map(data_map);
    const int id_1m = label_for(data_map, "1m");
    const int id_0m = label_for(data_map, "0m");
    const int id_5p = label_for(data_map, "5p");
    const int id_0s = label_for(data_map, "0s");
    const int id_9s = label_for(data_map, "9s");
    const int id_1z = label_for(data_map, "1z");
    const int id_7z = label_for(data_map, "7z");
    const int id_back = label_for(data_map, "back");

    assert(hai_equal(mahjongROI::label_map.at(id_1m), hai{0, 0}));
    assert(hai_equal(mahjongROI::label_map.at(id_0m), hai{4, 0}));
    assert(hai_equal(mahjongROI::label_map.at(id_5p), hai{4, 1}));
    assert(hai_equal(mahjongROI::label_map.at(id_0s), hai{4, 2}));
    assert(hai_equal(mahjongROI::label_map.at(id_9s), hai{8, 2}));
    assert(hai_equal(mahjongROI::label_map.at(id_1z), hai{0, 3}));
    assert(hai_equal(mahjongROI::label_map.at(id_7z), hai{6, 3}));
    assert(mahjongROI::label_map.find(id_back) == mahjongROI::label_map.end());
}

void test_single_melds(const std::map<int64_t, std::string>& data_map) {
    // 1. Chi: unordered sequence 8s(H) 7s(V) 9s(V) -> chi 7s
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "8s")));
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "7s")));
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "9s")));
        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::chi);
        assert(hai_equal(f[0].start_hai, hai{6, 2}));
    }

    // 2. Chi with red five and horizontal in middle: 4s(V) 0s(H) 6s(V) -> chi 4s
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "4s")));
        ctx.add(make_tile(152, 200, kHW, kHH, label_for(data_map, "0s")));
        ctx.add(make_tile(204, 192, kVW, kVH, label_for(data_map, "6s")));
        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::chi);
        assert(hai_equal(f[0].start_hai, hai{3, 2}));
    }

    // 3. Pon of honor tile: 1z(V) 1z(V) 1z(H)
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "1z")));
        ctx.add(make_tile(144, 192, kVW, kVH, label_for(data_map, "1z")));
        ctx.add(make_tile(196, 200, kHW, kHH, label_for(data_map, "1z")));
        auto f = ctx.convertTo_fuuro(2);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::pon);
        assert(hai_equal(f[0].start_hai, hai{0, 3}));
    }

    // 4. Daiminkan: 1 horizontal + 3 vertical -> kang
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(152, 200, kHW, kHH, label_for(data_map, "3p")));
        ctx.add(make_tile(204, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(248, 192, kVW, kVH, label_for(data_map, "3p")));
        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::kang);
        assert(hai_equal(f[0].start_hai, hai{2, 1}));
    }

    // 5. Kakan (cross-row orphan top tile)
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "5m")));  // 0: bot H
        ctx.add(make_tile(100, 155, kHW, kHH, label_for(data_map, "5m")));  // 1: top H
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "5m")));  // 2: V
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "5m")));  // 3: V
        assert(ctx.find(0, TFind::row) != ctx.find(1, TFind::row));
        assert(ctx.find(0, TFind::column) == ctx.find(1, TFind::column));
        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::kang);
        assert(hai_equal(f[0].start_hai, hai{4, 0}));
    }

    // 6. Kakan (same-row merged top tile)
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "0m")));  // 0: bot H (red 5m)
        ctx.add(make_tile(100, 182, kHW, kHH, label_for(data_map, "5m")));  // 1: top H (5m)
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "5m")));  // 2: V
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "5m")));  // 3: V
        assert(ctx.find(0, TFind::row) == ctx.find(1, TFind::row));
        assert(ctx.find(0, TFind::column) == ctx.find(1, TFind::column));
        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::kang);
        assert(hai_equal(f[0].start_hai, hai{4, 0}));
    }

    // 7. Ankan: back 5s 5s back -> ankang 5s
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "back")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "5s")));
        ctx.add(make_tile(188, 200, kVW, kVH, label_for(data_map, "5s")));
        ctx.add(make_tile(232, 200, kVW, kVH, label_for(data_map, "back")));
        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::ankang);
        assert(hai_equal(f[0].start_hai, hai{4, 2}));
    }

    // 8. Ankan: back back 2z 2z -> ankang 2z
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "back")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "back")));
        ctx.add(make_tile(188, 200, kVW, kVH, label_for(data_map, "2z")));
        ctx.add(make_tile(232, 200, kVW, kVH, label_for(data_map, "2z")));
        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::ankang);
        assert(hai_equal(f[0].start_hai, hai{1, 3}));
    }
}

void test_multi_melds(const std::map<int64_t, std::string>& data_map) {
    // 1. Two vertically stacked rows in same group (chi 2m top, pon 7z bottom)
    {
        ROIContext ctx;
        // Row 1 (y=140): 2m(H) 3m(V) 4m(V)
        ctx.add(make_tile(100, 148, kHW, kHH, label_for(data_map, "2m")));
        ctx.add(make_tile(152, 140, kVW, kVH, label_for(data_map, "3m")));
        ctx.add(make_tile(196, 140, kVW, kVH, label_for(data_map, "4m")));
        // Row 2 (y=200): 7z(V) 7z(V) 7z(H) (gap_y ~ 4 < 0.3*40=12 so same group, dy=60 > 0.5*56 so diff row)
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "7z")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "7z")));
        ctx.add(make_tile(196, 208, kHW, kHH, label_for(data_map, "7z")));

        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 2);
        assert(f[0].sig == fuuro_sig::chi);
        assert(hai_equal(f[0].start_hai, hai{1, 0}));
        assert(f[1].sig == fuuro_sig::pon);
        assert(hai_equal(f[1].start_hai, hai{6, 3}));
    }

    // 2. Side-by-side touching in one row: chi 1p + pon 6z
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "1p")));
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "2p")));
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(240, 192, kVW, kVH, label_for(data_map, "6z")));
        ctx.add(make_tile(284, 192, kVW, kVH, label_for(data_map, "6z")));
        ctx.add(make_tile(336, 200, kHW, kHH, label_for(data_map, "6z")));

        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 2);
        assert(f[0].sig == fuuro_sig::chi);
        assert(hai_equal(f[0].start_hai, hai{0, 1}));
        assert(f[1].sig == fuuro_sig::pon);
        assert(hai_equal(f[1].start_hai, hai{5, 3}));
    }

    // 3. Side-by-side touching in one row: ankan 4z + chi 7s + kakan 9p
    {
        ROIContext ctx;
        // Ankan 4z (x: 100..232)
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "back")));
        ctx.add(make_tile(144, 192, kVW, kVH, label_for(data_map, "4z")));
        ctx.add(make_tile(188, 192, kVW, kVH, label_for(data_map, "4z")));
        ctx.add(make_tile(232, 192, kVW, kVH, label_for(data_map, "back")));
        // Chi 7s (x: 276..380)
        ctx.add(make_tile(276, 192, kVW, kVH, label_for(data_map, "7s")));
        ctx.add(make_tile(328, 200, kHW, kHH, label_for(data_map, "8s")));
        ctx.add(make_tile(380, 192, kVW, kVH, label_for(data_map, "9s")));
        // Kakan 9p (x: 424..520, cross-row top tile at y=155)
        ctx.add(make_tile(424, 192, kVW, kVH, label_for(data_map, "9p")));
        ctx.add(make_tile(468, 192, kVW, kVH, label_for(data_map, "9p")));
        ctx.add(make_tile(520, 200, kHW, kHH, label_for(data_map, "9p")));
        ctx.add(make_tile(520, 155, kHW, kHH, label_for(data_map, "9p")));

        auto f = ctx.convertTo_fuuro(0);
        assert(f.size() == 3);
        assert(f[0].sig == fuuro_sig::ankang);
        assert(hai_equal(f[0].start_hai, hai{3, 3}));
        assert(f[1].sig == fuuro_sig::chi);
        assert(hai_equal(f[1].start_hai, hai{6, 2}));
        assert(f[2].sig == fuuro_sig::kang);
        assert(hai_equal(f[2].start_hai, hai{8, 1}));
    }
}

void test_negative_cases(const std::map<int64_t, std::string>& data_map) {
    // 1. 2-tile dora group with near-square boxes (82x80) must NOT be fuuro
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 100, 82, 80, label_for(data_map, "7p")));
        ctx.add(make_tile(184, 100, 82, 80, label_for(data_map, "7m")));
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 2. 6-tile riichi river (5 vertical + 1 horizontal) must NOT be fuuro
    {
        ROIContext ctx;
        const char* names[] = {"1m", "9p", "3s", "5z", "2m", "8p"};
        float x = 100.0f;
        for (int i = 0; i < 6; ++i) {
            if (i == 2) {
                ctx.add(make_tile(x + 8, 200, kHW, kHH, label_for(data_map, names[i])));
                x += 52.0f;
            } else {
                ctx.add(make_tile(x, 192, kVW, kVH, label_for(data_map, names[i])));
                x += 44.0f;
            }
        }
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 3. 3-tile invalid meld (1m(H) 7p(V) 3s(V))
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "1m")));
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "7p")));
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "3s")));
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 4. 4-tile all-back wall must NOT be ankang
    {
        ROIContext ctx;
        for (int i = 0; i < 4; ++i) {
            ctx.add(make_tile(100 + i * 44.0f, 200, kVW, kVH,
                              label_for(data_map, "back")));
        }
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 5. 14-tile pure vertical hand (4 triplets + pair) must NOT be fuuro
    {
        ROIContext ctx;
        const char* hand_tiles[] = {
            "1m", "1m", "1m", "2p", "2p", "2p", "3s",
            "3s", "3s", "1z", "1z", "1z", "5z", "5z"};
        for (int i = 0; i < 14; ++i) {
            ctx.add(make_tile(100 + i * 44.0f, 300, kVW, kVH,
                              label_for(data_map, hand_tiles[i])));
        }
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 6. Single horizontal tile
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "1m")));
        assert(ctx.convertTo_fuuro(0).empty());
        assert(ctx.convertTo_fuuro(99).empty());
    }
}

void test_hand_hais(const std::map<int64_t, std::string>& data_map) {
    // 1. 11-tile hand with 0 horizontal tiles added out of x-order
    {
        ROIContext ctx;
        const std::vector<std::string> ordered = {
            "6p", "7p", "8p", "5s", "5s", "0s", "6s", "6s", "7s", "7s", "8s"};
        const std::vector<size_t> insert_order = {5, 0, 10, 2, 7, 1, 9, 4, 8, 3, 6};
        for (size_t idx : insert_order) {
            ctx.add(make_tile(100.0f + idx * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, ordered[idx])));
        }
        std::optional<hai> agari = hai{0, 0};  // pre-seed to verify reset
        auto hand = ctx.convertTo_hand_hais(0, &agari);
        assert(hand.size() == ordered.size());
        assert(!agari.has_value());
        for (size_t i = 0; i < ordered.size(); ++i) {
            const auto expected =
                mahjongROI::label_map.at(label_for(data_map, ordered[i]));
            assert(hai_equal(hand[i], expected));
        }
    }

    // 2. 14-tile winning hand with 1 horizontal tile (rightmost 8s)
    {
        ROIContext ctx;
        const std::vector<std::string> ordered = {
            "1m", "2m", "3m", "4p", "5p", "6p", "7s",
            "7s", "7s", "1z", "1z", "1z", "8s", "8s"};
        for (size_t i = 0; i < 13; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, ordered[i])));
        }
        ctx.add(make_tile(100.0f + 13 * 44.0f + 8.0f, 308.0f, kHW, kHH,
                          label_for(data_map, ordered[13])));
        std::optional<hai> agari;
        auto hand = ctx.convertTo_hand_hais(0, &agari);
        assert(hand.size() == 14);
        assert(agari.has_value());
        assert(hai_equal(*agari, hai{7, 2}));
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 3. 2-tile winning hand (5p(V) 5p(H))
    {
        ROIContext ctx;
        ctx.add(make_tile(100.0f, 300.0f, kVW, kVH, label_for(data_map, "5p")));
        ctx.add(make_tile(152.0f, 308.0f, kHW, kHH, label_for(data_map, "5p")));
        std::optional<hai> agari;
        auto hand = ctx.convertTo_hand_hais(0, &agari);
        assert(hand.size() == 2);
        assert(agari.has_value());
        assert(hai_equal(*agari, hai{4, 1}));
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 4. 4-tile & 13-tile waiting hands (size % 3 == 1) are rejected by convertTo_hand_hais
    {
        ROIContext ctx;
        const char* tiles4[] = {"2m", "3m", "4m", "5p"};
        for (int i = 0; i < 4; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, tiles4[i])));
        }
        std::optional<hai> agari = hai{0, 0};
        assert(ctx.convertTo_hand_hais(0, &agari).empty());
        assert(!agari.has_value());
        assert(ctx.convertTo_fuuro(0).empty());
    }
    {
        ROIContext ctx;
        const char* tiles13[] = {
            "1m", "2m", "3m", "4p", "5p", "6p", "7s",
            "7s", "7s", "1z", "1z", "1z", "8s"};
        for (int i = 0; i < 13; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, tiles13[i])));
        }
        std::optional<hai> agari = hai{0, 0};
        assert(ctx.convertTo_hand_hais(0, &agari).empty());
        assert(!agari.has_value());
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 5. Mutual exclusion: 3-tile chi and 4-tile daiminkan pass convertTo_fuuro and fail convertTo_hand_hais
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "7s")));
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "8s")));
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "9s")));
        auto fuuros = ctx.convertTo_fuuro(0);
        assert(fuuros.size() == 1);
        assert(fuuros[0].sig == fuuro_sig::chi);
        std::optional<hai> agari = hai{0, 0};
        assert(ctx.convertTo_hand_hais(0, &agari).empty());
        assert(!agari.has_value());
        assert(ctx.convertTo_hand_hais(99).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(152, 200, kHW, kHH, label_for(data_map, "3p")));
        ctx.add(make_tile(204, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(248, 192, kVW, kVH, label_for(data_map, "3p")));
        auto fuuros = ctx.convertTo_fuuro(0);
        assert(fuuros.size() == 1);
        assert(fuuros[0].sig == fuuro_sig::kang);
        std::optional<hai> agari = hai{0, 0};
        assert(ctx.convertTo_hand_hais(0, &agari).empty());
        assert(!agari.has_value());
    }

    // 6. Rejects 3-tile vertical, 1-tile horizontal, and 13-tile with 1 horizontal
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "1m")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "2m")));
        ctx.add(make_tile(188, 200, kVW, kVH, label_for(data_map, "3m")));
        assert(ctx.convertTo_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "1m")));
        // Include a separate vertical group in the frame so horizontal threshold has vertical reference
        ctx.add(make_tile(300, 200, kVW, kVH, label_for(data_map, "2m")));
        ctx.add(make_tile(344, 200, kVW, kVH, label_for(data_map, "3m")));
        std::optional<hai> agari = hai{0, 0};
        assert(ctx.convertTo_hand_hais(0, &agari).empty());
        assert(!agari.has_value());
    }
    {
        ROIContext ctx;
        const char* tiles13[] = {
            "1m", "2m", "3m", "4p", "5p", "6p", "7s",
            "7s", "7s", "1z", "1z", "1z", "8s"};
        for (int i = 0; i < 12; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, tiles13[i])));
        }
        ctx.add(make_tile(100.0f + 12 * 44.0f + 8.0f, 308.0f, kHW, kHH,
                          label_for(data_map, tiles13[12])));
        std::optional<hai> agari = hai{0, 0};
        assert(ctx.convertTo_hand_hais(0, &agari).empty());
        assert(!agari.has_value());
    }

    // 7. Rejects >= 2 horizontal tiles
    {
        ROIContext ctx;
        ctx.add(make_tile(100.0f, 300.0f, kVW, kVH, label_for(data_map, "1m")));
        ctx.add(make_tile(152.0f, 308.0f, kHW, kHH, label_for(data_map, "2m")));
        ctx.add(make_tile(204.0f, 300.0f, kVW, kVH, label_for(data_map, "3m")));
        ctx.add(make_tile(256.0f, 308.0f, kHW, kHH, label_for(data_map, "4m")));
        std::optional<hai> agari = hai{0, 0};
        assert(ctx.convertTo_hand_hais(0, &agari).empty());
        assert(!agari.has_value());
    }

    // 8. Rejects back tile (ankan), multi-row group, and >14 tiles
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "back")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "5s")));
        ctx.add(make_tile(188, 200, kVW, kVH, label_for(data_map, "5s")));
        ctx.add(make_tile(232, 200, kVW, kVH, label_for(data_map, "back")));
        assert(ctx.convertTo_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 140, kVW, kVH, label_for(data_map, "1m")));
        ctx.add(make_tile(144, 140, kVW, kVH, label_for(data_map, "2m")));
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "3m")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "4m")));
        assert(ctx.convertTo_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        for (int i = 0; i < 15; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, "1m")));
        }
        assert(ctx.convertTo_hand_hais(0).empty());
    }
}

void test_tile_tracker() {
    using mahjongROI::TileTracker;
    using mahjongROI::TileTrackerConfig;

    // 1. 1-frame false positive rejection & confirmation at min_hits=2
    {
        TileTracker tracker;
        const yolo::obb noise = make_tile(500.0f, 100.0f, kVW, kVH, 3);
        auto out1 = tracker.update({noise});
        assert(out1.empty());
        // Next frame without noise: unconfirmed noise track is pruned immediately.
        auto out2 = tracker.update({});
        assert(out2.empty());
        assert(tracker.active_track_count() == 0);
    }

    // 2. Intermittent dropout recovery across 14 tiles
    {
        TileTrackerConfig cfg;
        cfg.min_hits = 2;
        cfg.max_miss = 5;
        TileTracker tracker(cfg);

        std::vector<yolo::obb> full_hand;
        for (int i = 0; i < 14; ++i) {
            full_hand.push_back(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH, i));
        }

        assert(tracker.update(full_hand).empty());
        auto out2 = tracker.update(full_hand);
        assert(out2.size() == 14);

        // Drop tile 0 on frame 3
        std::vector<yolo::obb> drop0(full_hand.begin() + 1, full_hand.end());
        auto out3 = tracker.update(drop0);
        assert(out3.size() == 14);

        // Drop tile 5 on frame 4
        std::vector<yolo::obb> drop5;
        for (size_t i = 0; i < full_hand.size(); ++i) {
            if (i != 5) {
                drop5.push_back(full_hand[i]);
            }
        }
        auto out4 = tracker.update(drop5);
        assert(out4.size() == 14);
    }

    // 3. Confidence-weighted label voting & 4. Geometry EMA smoothing
    {
        TileTrackerConfig cfg;
        cfg.ema_alpha = 0.4f;
        cfg.min_hits = 2;
        cfg.label_window = 7;
        TileTracker tracker(cfg);

        auto det = make_tile(100.0f, 200.0f, kVW, kVH, 10);
        det.conf = 0.9f;
        assert(tracker.update({det}).empty());

        auto det2 = make_tile(110.0f, 200.0f, kVW, kVH, 10);
        det2.conf = 0.9f;
        auto out2 = tracker.update({det2});
        assert(out2.size() == 1);
        assert(out2[0].label == 10);
        // EMA center x: 0.6 * 100 + 0.4 * 110 = 104
        assert(std::abs(out2[0].box.center.x - 104.0f) < 1e-3f);

        auto out3 = tracker.update({det2});
        assert(out3.size() == 1 && out3[0].label == 10);

        // Single low-conf misread should not flip label from 10 to 11
        auto misread = det2;
        misread.label = 11;
        misread.conf = 0.55f;
        auto out4 = tracker.update({misread});
        assert(out4.size() == 1);
        assert(out4[0].label == 10);
    }

    // 5. Ghost overlap suppression & 6. Expiration after max_miss
    {
        TileTrackerConfig cfg;
        cfg.min_hits = 2;
        cfg.max_miss = 2;
        cfg.ghost_suppress_iou = 0.30f;
        cfg.match_iou_thresh = 0.95f;  // Force new shifted detection not to match old track
        TileTracker tracker(cfg);

        const auto old_box = make_tile(200.0f, 300.0f, kVW, kVH, 1);
        const auto shifted_box = make_tile(210.0f, 300.0f, kVW, kVH, 2);
        // Check overlap IoU exceeds ghost_suppress_iou
        assert(mahjongROI::compute_obb_iou(old_box.box, shifted_box.box) >= 0.30f);

        assert(tracker.update({old_box}).empty());
        assert(tracker.update({old_box}).size() == 1);  // old_box confirmed

        // Now only shifted_box appears: frame 1 unconfirmed -> old_box still coasts
        auto out_a = tracker.update({shifted_box});
        assert(out_a.size() == 1 && out_a[0].label == 1);

        // Frame 2: shifted_box confirms (hits=2, matched_this_frame=true), suppressing old_box ghost
        auto out_b = tracker.update({shifted_box});
        assert(out_b.size() == 1 && out_b[0].label == 2);
        assert(tracker.active_track_count() == 1);

        // Disappear for max_miss=2 frames (still emitted) then 3rd missed frame -> expired
        assert(tracker.update({}).size() == 1);
        assert(tracker.update({}).size() == 1);
        assert(tracker.update({}).empty());
        assert(tracker.active_track_count() == 0);
    }
}

void test_waiting_hand_hais(const std::map<int64_t, std::string>& data_map) {
    // 1. Valid 1, 4, 7, 10, 13 tile waiting hands (all upright, no back)
    const int counts[] = {1, 4, 7, 10, 13};
    const char* sample_tiles[] = {
        "1m", "2m", "3m", "4p", "5p", "6p", "7s",
        "8s", "9s", "1z", "2z", "3z", "4z"};
    for (int cnt : counts) {
        ROIContext ctx;
        for (int i = 0; i < cnt; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, sample_tiles[i])));
        }
        auto waiting = ctx.convertTo_waiting_hand_hais(0);
        assert(waiting.size() == static_cast<size_t>(cnt));
        assert(hai_equal(waiting.front(), hai{0, 0}));
        assert(ctx.convertTo_hand_hais(0).empty());
        assert(ctx.convertTo_fuuro(0).empty());
    }

    // 2. Rejects 14-tile & 2-tile winning hands
    {
        ROIContext ctx;
        for (int i = 0; i < 14; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, "1m")));
        }
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100.0f, 300.0f, kVW, kVH, label_for(data_map, "7z")));
        ctx.add(make_tile(144.0f, 300.0f, kVW, kVH, label_for(data_map, "7z")));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }

    // 3. Rejects 3-tile chi/pon, 4-tile daiminkan, 4-tile kakan, 4-tile ankan
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 208, kHW, kHH, label_for(data_map, "2p")));
        ctx.add(make_tile(152, 200, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(196, 200, kVW, kVH, label_for(data_map, "4p")));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(152, 200, kHW, kHH, label_for(data_map, "3p")));
        ctx.add(make_tile(204, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(248, 192, kVW, kVH, label_for(data_map, "3p")));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "6s")));
        ctx.add(make_tile(152, 200, kHW, kHH, label_for(data_map, "6s")));
        ctx.add(make_tile(152, 156, kHW, kHH, label_for(data_map, "6s")));
        ctx.add(make_tile(204, 192, kVW, kVH, label_for(data_map, "6s")));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "back")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "5s")));
        ctx.add(make_tile(188, 200, kVW, kVH, label_for(data_map, "5s")));
        ctx.add(make_tile(232, 200, kVW, kVH, label_for(data_map, "back")));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }

    // 4. Rejects standalone 1-tile horizontal tile (NO extra vertical reference tiles!),
    //    13-tile hand with 1 horizontal tile, multi-row 4-tile group, out-of-range index
    {
        ROIContext ctx;
        ctx.add(make_tile(100.0f, 300.0f, kHW, kHH, label_for(data_map, "1m")));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        for (int i = 0; i < 12; ++i) {
            ctx.add(make_tile(100.0f + i * 44.0f, 300.0f, kVW, kVH,
                              label_for(data_map, sample_tiles[i])));
        }
        ctx.add(make_tile(100.0f + 12 * 44.0f + 8.0f, 308.0f, kHW, kHH,
                          label_for(data_map, sample_tiles[12])));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
    }
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 140, kVW, kVH, label_for(data_map, "1m")));
        ctx.add(make_tile(144, 140, kVW, kVH, label_for(data_map, "2m")));
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "3m")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "4m")));
        assert(ctx.convertTo_waiting_hand_hais(0).empty());
        assert(ctx.convertTo_waiting_hand_hais(99).empty());
    }
}

void test_rotated_90(const std::map<int64_t, std::string>& data_map) {
    // Normal rotated tile (upright in rotated frame): wide (kHW x kHH) arranged vertically along Y
    // Sideways rotated tile (horizontal in rotated frame): tall (kVW x kVH)

    // 1. Rotated 90 deg fuuros: chi, pon, daiminkan, kakan (cross-col & same-col), ankan, multi-col, stacked
    {
        // Chi: 2p (sideways/tall), 3p, 4p arranged along Y
        ROIContext ctx;
        ctx.add(make_tile(208, 100, kVW, kVH, label_for(data_map, "2p")));
        ctx.add(make_tile(200, 152, kHW, kHH, label_for(data_map, "3p")));
        ctx.add(make_tile(200, 196, kHW, kHH, label_for(data_map, "4p")));
        auto f = ctx.convertTo_fuuro(0, true);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::chi);
        assert(hai_equal(f[0].start_hai, hai{1, 1}));
        // Orientation mismatch rejection
        assert(ctx.convertTo_fuuro(0, false).empty());
    }
    {
        // Pon: 7z arranged along Y with middle sideways (tall)
        ROIContext ctx;
        ctx.add(make_tile(200, 100, kHW, kHH, label_for(data_map, "7z")));
        ctx.add(make_tile(208, 152, kVW, kVH, label_for(data_map, "7z")));
        ctx.add(make_tile(200, 204, kHW, kHH, label_for(data_map, "7z")));
        auto f = ctx.convertTo_fuuro(0, true);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::pon);
        assert(hai_equal(f[0].start_hai, hai{6, 3}));
        assert(ctx.convertTo_fuuro(0, false).empty());
    }
    {
        // Normal (non-rotated) pon must be rejected when rotated_90 = true
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "7z")));
        ctx.add(make_tile(152, 208, kHW, kHH, label_for(data_map, "7z")));
        ctx.add(make_tile(204, 200, kVW, kVH, label_for(data_map, "7z")));
        assert(ctx.convertTo_fuuro(0, true).empty());
        assert(ctx.convertTo_fuuro(0, false).size() == 1);
    }
    {
        // Rotated Daiminkan
        ROIContext ctx;
        ctx.add(make_tile(192, 100, kHW, kHH, label_for(data_map, "9m")));
        ctx.add(make_tile(192, 144, kHW, kHH, label_for(data_map, "9m")));
        ctx.add(make_tile(200, 196, kVW, kVH, label_for(data_map, "9m")));
        ctx.add(make_tile(192, 248, kHW, kHH, label_for(data_map, "9m")));
        auto f = ctx.convertTo_fuuro(0, true);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::kang);
        assert(hai_equal(f[0].start_hai, hai{8, 0}));
        assert(ctx.convertTo_waiting_hand_hais(0, true).empty());
    }
    {
        // Rotated Kakan (cross-column orphan merge)
        ROIContext ctx;
        ctx.add(make_tile(192, 100, kHW, kHH, label_for(data_map, "6s")));
        ctx.add(make_tile(200, 152, kVW, kVH, label_for(data_map, "6s")));
        ctx.add(make_tile(156, 152, kVW, kVH, label_for(data_map, "6s")));
        ctx.add(make_tile(192, 204, kHW, kHH, label_for(data_map, "6s")));
        auto f = ctx.convertTo_fuuro(0, true);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::kang);
        assert(hai_equal(f[0].start_hai, hai{5, 2}));
    }
    {
        // Rotated Kakan (same-column merge within tight y centers)
        ROIContext ctx;
        ctx.add(make_tile(192, 100, kHW, kHH, label_for(data_map, "4p")));
        ctx.add(make_tile(200, 152, kVW, kVH, label_for(data_map, "4p")));
        ctx.add(make_tile(174, 152, kVW, kVH, label_for(data_map, "4p")));
        ctx.add(make_tile(192, 204, kHW, kHH, label_for(data_map, "4p")));
        auto f = ctx.convertTo_fuuro(0, true);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::kang);
        assert(hai_equal(f[0].start_hai, hai{3, 1}));
    }
    {
        // Rotated Ankan along Y
        ROIContext ctx;
        ctx.add(make_tile(200, 100, kHW, kHH, label_for(data_map, "back")));
        ctx.add(make_tile(200, 144, kHW, kHH, label_for(data_map, "5s")));
        ctx.add(make_tile(200, 188, kHW, kHH, label_for(data_map, "5s")));
        ctx.add(make_tile(200, 232, kHW, kHH, label_for(data_map, "back")));
        auto f = ctx.convertTo_fuuro(0, true);
        assert(f.size() == 1);
        assert(f[0].sig == fuuro_sig::ankang);
        assert(hai_equal(f[0].start_hai, hai{4, 2}));
    }
    {
        // Multi-column rotated fuuros (side-by-side in X) + stacked 2-meld vertical column (along Y)
        ROIContext ctx;
        // Left column: pon 1z
        ctx.add(make_tile(150, 100, kHW, kHH, label_for(data_map, "1z")));
        ctx.add(make_tile(158, 152, kVW, kVH, label_for(data_map, "1z")));
        ctx.add(make_tile(150, 204, kHW, kHH, label_for(data_map, "1z")));
        // Right column: stacked chi 1m2m3m + pon 5z
        ctx.add(make_tile(202, 100, kVW, kVH, label_for(data_map, "2m")));
        ctx.add(make_tile(194, 152, kHW, kHH, label_for(data_map, "1m")));
        ctx.add(make_tile(194, 196, kHW, kHH, label_for(data_map, "3m")));
        ctx.add(make_tile(194, 240, kHW, kHH, label_for(data_map, "5z")));
        ctx.add(make_tile(202, 292, kVW, kVH, label_for(data_map, "5z")));
        ctx.add(make_tile(194, 344, kHW, kHH, label_for(data_map, "5z")));
        auto f = ctx.convertTo_fuuro(0, true);
        assert(f.size() == 3);
        assert(f[0].sig == fuuro_sig::pon && hai_equal(f[0].start_hai, hai{0, 3}));
        assert(f[1].sig == fuuro_sig::chi && hai_equal(f[1].start_hai, hai{0, 0}));
        assert(f[2].sig == fuuro_sig::pon && hai_equal(f[2].start_hai, hai{4, 3}));
    }

    // 2. Mixed-orientation table in a single ROIContext:
    //    self 14-tile horizontal hand + kamicha 3-tile rotated fuuro + shimocha 4-tile rotated kakan
    {
        ROIContext ctx;
        const char* self14[] = {
            "1m", "2m", "3m", "4p", "5p", "6p", "7s",
            "8s", "9s", "1z", "1z", "1z", "2z", "2z"};
        const size_t hand_idx = ctx.size();
        for (int i = 0; i < 14; ++i) {
            ctx.add(make_tile(150.0f + i * 44.0f, 520.0f, kVW, kVH,
                              label_for(data_map, self14[i])));
        }
        const size_t kamicha_idx = ctx.size();
        ctx.add(make_tile(68, 100, kVW, kVH, label_for(data_map, "2s")));
        ctx.add(make_tile(60, 152, kHW, kHH, label_for(data_map, "3s")));
        ctx.add(make_tile(60, 196, kHW, kHH, label_for(data_map, "4s")));

        const size_t shimocha_idx = ctx.size();
        ctx.add(make_tile(820, 100, kHW, kHH, label_for(data_map, "6z")));
        ctx.add(make_tile(828, 152, kVW, kVH, label_for(data_map, "6z")));
        ctx.add(make_tile(784, 152, kVW, kVH, label_for(data_map, "6z")));
        ctx.add(make_tile(820, 204, kHW, kHH, label_for(data_map, "6z")));

        auto hand = ctx.convertTo_hand_hais(hand_idx, nullptr, false);
        assert(hand.size() == 14);
        auto kami = ctx.convertTo_fuuro(kamicha_idx, true);
        assert(kami.size() == 1 && kami[0].sig == fuuro_sig::chi &&
               hai_equal(kami[0].start_hai, hai{1, 2}));
        auto shimo = ctx.convertTo_fuuro(shimocha_idx, true);
        assert(shimo.size() == 1 && shimo[0].sig == fuuro_sig::kang &&
               hai_equal(shimo[0].start_hai, hai{5, 3}));
    }

    // 3. Rotated 90 deg 14-tile winning hand & 13/4/1-tile waiting hands
    {
        ROIContext ctx;
        const char* tiles14[] = {
            "1m", "2m", "3m", "4p", "5p", "6p", "7s",
            "8s", "9s", "3z", "3z", "3z", "6z", "6z"};
        for (int i = 0; i < 13; ++i) {
            ctx.add(make_tile(150.0f, 100.0f + i * 44.0f, kHW, kHH,
                              label_for(data_map, tiles14[i])));
        }
        ctx.add(make_tile(158.0f, 100.0f + 13 * 44.0f + 8.0f, kVW, kVH,
                          label_for(data_map, tiles14[13])));

        std::optional<hai> agari;
        auto hand = ctx.convertTo_hand_hais(0, &agari, true);
        assert(hand.size() == 14);
        assert(agari.has_value() && hai_equal(*agari, hai{5, 3}));
        assert(ctx.convertTo_waiting_hand_hais(0, true).empty());
        assert(ctx.convertTo_fuuro(0, true).empty());
        assert(ctx.convertTo_hand_hais(0, nullptr, false).empty());
    }
    for (int cnt : {1, 4, 13}) {
        ROIContext ctx;
        for (int i = 0; i < cnt; ++i) {
            ctx.add(make_tile(150.0f, 100.0f + i * 44.0f, kHW, kHH,
                              label_for(data_map, "3p")));
        }
        auto waiting = ctx.convertTo_waiting_hand_hais(0, true);
        assert(waiting.size() == static_cast<size_t>(cnt));
        assert(ctx.convertTo_hand_hais(0, nullptr, true).empty());
        assert(ctx.convertTo_fuuro(0, true).empty());
        assert(ctx.convertTo_waiting_hand_hais(0, false).empty());
    }
}

void test_dora_indicator_finder(const std::map<int64_t, std::string>& data_map) {
    mahjongROI::init_label_map(data_map);
    const int id_back = label_for(data_map, "back");

    auto make_rot_tile = [](float cx, float cy, float w, float h, float angle,
                            int label) {
        yolo::obb t;
        t.box = cv::RotatedRect(cv::Point2f(cx, cy), cv::Size2f(w, h), angle);
        t.conf = 0.9f;
        t.label = label;
        return t;
    };

    auto assert_labels = [&](const std::vector<yolo::obb>& found,
                             const std::vector<std::string>& expected) {
        assert(found.size() == expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            assert(found[i].label == label_for(data_map, expected[i]));
        }
    };

    // 1. Standard horizontal walls with 1, 3, and 5 dora indicators flanked by backs.
    for (const std::vector<std::string>& indicators :
         {std::vector<std::string>{"3m"},
          std::vector<std::string>{"3m", "7p", "1z"},
          std::vector<std::string>{"2m", "5p", "8s", "4z", "7z"}}) {
        ROIContext ctx;
        float x = 100.0f;
        for (int i = 0; i < 4; ++i) {
            ctx.add(make_tile(x, 200.0f, kVW, kVH, id_back));
            x += kVW + 2.0f;
        }
        for (const auto& s : indicators) {
            ctx.add(make_tile(x, 200.0f, kVW, kVH, label_for(data_map, s)));
            x += kVW + 2.0f;
        }
        for (int i = 0; i < 4; ++i) {
            ctx.add(make_tile(x, 200.0f, kVW, kVH, id_back));
            x += kVW + 2.0f;
        }
        assert_labels(ctx.dora_indicator_finder(), indicators);
    }

    // 2. Interrupted wall with 2- and 3-tile back dropouts.
    {
        ROIContext ctx;
        // Back at slots 0,1; missing 2,3; back at 4; indicators at 5,6;
        // missing 7,8,9; backs at 10,11,12.
        const float step = kVW + 2.0f;
        for (int slot : {0, 1, 4}) {
            ctx.add(make_tile(100.0f + slot * step, 220.0f, kVW, kVH, id_back));
        }
        ctx.add(make_tile(100.0f + 5 * step, 220.0f, kVW, kVH,
                          label_for(data_map, "6s")));
        ctx.add(make_tile(100.0f + 6 * step, 220.0f, kVW, kVH,
                          label_for(data_map, "0p")));
        for (int slot : {10, 11, 12}) {
            ctx.add(make_tile(100.0f + slot * step, 220.0f, kVW, kVH, id_back));
        }
        assert_labels(ctx.dora_indicator_finder(), {"6s", "0p"});
    }

    // 3. Single-sided clamping on left ([back x4, 3m, 4m]) and on right ([7p, back x4]).
    {
        ROIContext ctx;
        const float step = kVW + 2.0f;
        for (int i = 0; i < 4; ++i) {
            ctx.add(make_tile(100.0f + i * step, 240.0f, kVW, kVH, id_back));
        }
        ctx.add(make_tile(100.0f + 4 * step, 240.0f, kVW, kVH,
                          label_for(data_map, "3m")));
        ctx.add(make_tile(100.0f + 5 * step, 240.0f, kVW, kVH,
                          label_for(data_map, "4m")));
        assert_labels(ctx.dora_indicator_finder(), {"3m", "4m"});
    }
    {
        ROIContext ctx;
        const float step = kVW + 2.0f;
        ctx.add(make_tile(100.0f, 240.0f, kVW, kVH, label_for(data_map, "7p")));
        for (int i = 1; i <= 4; ++i) {
            ctx.add(make_tile(100.0f + i * step, 240.0f, kVW, kVH, id_back));
        }
        assert_labels(ctx.dora_indicator_finder(), {"7p"});
    }

    // 4. Oblique perspective slanted walls ('/' and '\', ~25-30 deg) with ~1.8x
    // near-to-far scale shrink and missing back tiles, for both rotated OBBs
    // and angle == 0 boxes.
    for (float angle_deg : {-28.0f, 26.0f}) {
        for (bool use_rotated_box : {true, false}) {
            ROIContext ctx;
            const float rad = angle_deg * static_cast<float>(M_PI) / 180.0f;
            const cv::Point2f dir(std::cos(rad), std::sin(rad));
            const int total_slots = 11;
            std::vector<cv::Point2f> centers;
            std::vector<float> scales;
            cv::Point2f cur(200.0f, angle_deg < 0 ? 480.0f : 160.0f);
            for (int s = 0; s < total_slots; ++s) {
                const float frac = static_cast<float>(s) / (total_slots - 1);
                // ~1.8x near-to-far shrink along wall.
                const float scale = 1.35f - 0.60f * frac;
                const float w = 32.0f * scale;
                const float h = 44.0f * scale;
                scales.push_back(scale);
                centers.push_back(cur);
                const float next_frac =
                    static_cast<float>(s + 1) / (total_slots - 1);
                const float next_scale = 1.35f - 0.60f * next_frac;
                cur += dir * (0.5f * (32.0f * scale + 32.0f * next_scale) + 2.0f);
                (void)w;
                (void)h;
            }
            // Drop back detections at slots 2 and 7; place indicators at 4, 5.
            for (int s : {0, 1, 3, 6, 8, 9, 10}) {
                const float w = 32.0f * scales[s];
                const float h = 44.0f * scales[s];
                const float obb_angle = use_rotated_box ? angle_deg : 0.0f;
                ctx.add(make_rot_tile(centers[s].x, centers[s].y, w, h,
                                      obb_angle, id_back));
            }
            const float obb_angle = use_rotated_box ? angle_deg : 0.0f;
            ctx.add(make_rot_tile(centers[4].x, centers[4].y, 32.0f * scales[4],
                                  44.0f * scales[4], obb_angle,
                                  label_for(data_map, "1m")));
            ctx.add(make_rot_tile(centers[5].x, centers[5].y, 32.0f * scales[5],
                                  44.0f * scales[5], obb_angle,
                                  label_for(data_map, "9s")));
            assert_labels(ctx.dora_indicator_finder(), {"1m", "9s"});
        }
    }

    // 5. Oblique foreshortened top wall (24x20) alongside large自家 14-tile hand (48x68).
    {
        ROIContext ctx;
        const std::vector<std::string> hand14 = {
            "1m", "2m", "3m", "4p", "5p", "6p", "2s",
            "3s", "4s", "6s", "7s", "8s", "1z", "1z"};
        for (int i = 0; i < 14; ++i) {
            ctx.add(make_tile(120.0f + i * 50.0f, 650.0f, 48.0f, 68.0f,
                              label_for(data_map, hand14[i])));
        }
        const float top_step = 26.0f;
        for (int i : {0, 1, 2, 5, 6, 7}) {
            ctx.add(make_tile(260.0f + i * top_step, 120.0f, 24.0f, 20.0f, id_back));
        }
        ctx.add(make_tile(260.0f + 3 * top_step, 120.0f, 24.0f, 20.0f,
                          label_for(data_map, "5m")));
        ctx.add(make_tile(260.0f + 4 * top_step, 120.0f, 24.0f, 20.0f,
                          label_for(data_map, "2z")));
        assert_labels(ctx.dora_indicator_finder(), {"5m", "2z"});
    }

    // 6. False-positive rejection.
    // 6a. Horizontal ankan [back, 5m, 5m, back] -> empty.
    {
        ROIContext ctx;
        ctx.add(make_tile(100.0f, 200.0f, kVW, kVH, id_back));
        ctx.add(make_tile(142.0f, 200.0f, kVW, kVH, label_for(data_map, "5m")));
        ctx.add(make_tile(184.0f, 200.0f, kVW, kVH, label_for(data_map, "5m")));
        ctx.add(make_tile(226.0f, 200.0f, kVW, kVH, id_back));
        assert(ctx.dora_indicator_finder().empty());
    }
    // 6b. Slanted 30-deg ankan [back, 9p, 9p, back] -> empty.
    {
        ROIContext ctx;
        const float rad = 30.0f * static_cast<float>(M_PI) / 180.0f;
        const cv::Point2f dir(std::cos(rad), std::sin(rad));
        const float step = 42.0f;
        const std::vector<int> labels = {
            id_back, label_for(data_map, "9p"), label_for(data_map, "9p"), id_back};
        for (int i = 0; i < 4; ++i) {
            const cv::Point2f p = cv::Point2f(200.0f, 200.0f) + dir * (i * step);
            ctx.add(make_rot_tile(p.x, p.y, kVW, kVH, 30.0f, labels[i]));
        }
        assert(ctx.dora_indicator_finder().empty());
    }
    // 6c. Slanted wall pair [back, back, 5s, 5s, back, back] -> accepted!
    {
        ROIContext ctx;
        const float rad = 30.0f * static_cast<float>(M_PI) / 180.0f;
        const cv::Point2f dir(std::cos(rad), std::sin(rad));
        const float step = 42.0f;
        const int id_5s = label_for(data_map, "5s");
        const std::vector<int> labels = {
            id_back, id_back, id_5s, id_5s, id_back, id_back};
        for (int i = 0; i < 6; ++i) {
            const cv::Point2f p = cv::Point2f(200.0f, 200.0f) + dir * (i * step);
            ctx.add(make_rot_tile(p.x, p.y, kVW, kVH, 30.0f, labels[i]));
        }
        assert_labels(ctx.dora_indicator_finder(), {"5s", "5s"});
    }
    // 6d. 6-tile face-up run flanked by backs -> empty.
    {
        ROIContext ctx;
        const float step = kVW + 2.0f;
        ctx.add(make_tile(100.0f, 200.0f, kVW, kVH, id_back));
        ctx.add(make_tile(100.0f + step, 200.0f, kVW, kVH, id_back));
        for (int i = 0; i < 6; ++i) {
            ctx.add(make_tile(100.0f + (2 + i) * step, 200.0f, kVW, kVH,
                              label_for(data_map, "4s")));
        }
        ctx.add(make_tile(100.0f + 8 * step, 200.0f, kVW, kVH, id_back));
        ctx.add(make_tile(100.0f + 9 * step, 200.0f, kVW, kVH, id_back));
        assert(ctx.dora_indicator_finder().empty());
    }
    // 6e. All-back wall with a parallel discard river nearby (dy = 70 px) -> empty.
    {
        ROIContext ctx;
        const float step = kVW + 2.0f;
        for (int i = 0; i < 6; ++i) {
            ctx.add(make_tile(200.0f + i * step, 200.0f, kVW, kVH, id_back));
        }
        for (int i = 0; i < 4; ++i) {
            ctx.add(make_tile(480.0f + i * step, 270.0f, kVW, kVH,
                              label_for(data_map, "2p")));
        }
        assert(ctx.dora_indicator_finder().empty());
    }
    // 6f. All face-up tiles with no backs -> empty.
    {
        ROIContext ctx;
        for (int i = 0; i < 6; ++i) {
            ctx.add(make_tile(100.0f + i * (kVW + 2.0f), 200.0f, kVW, kVH,
                              label_for(data_map, "8m")));
        }
        assert(ctx.dora_indicator_finder().empty());
    }

    // 7. Mixed-table frame: 自家 hand + 上家 rotated 90-deg chi + 下家 slanted 30-deg
    // ankan + 对家 foreshortened wall with 2 dora indicators and dropped backs.
    {
        ROIContext ctx;
        // 自家 14-tile hand at bottom.
        const std::vector<std::string> hand14 = {
            "1m", "2m", "3m", "4m", "5m", "6m", "2p",
            "3p", "4p", "7s", "8s", "9s", "5z", "5z"};
        for (int i = 0; i < 14; ++i) {
            ctx.add(make_tile(100.0f + i * 50.0f, 680.0f, 48.0f, 66.0f,
                              label_for(data_map, hand14[i])));
        }
        // 上家 rotated 90-deg chi on left.
        ctx.add(make_tile(90.0f, 260.0f, kVW, kVH, label_for(data_map, "1s")));
        ctx.add(make_tile(90.0f, 310.0f, kHW, kHH, label_for(data_map, "2s")));
        ctx.add(make_tile(90.0f, 352.0f, kHW, kHH, label_for(data_map, "3s")));

        // 下家 slanted 30-deg ankan on right.
        const float rad = 30.0f * static_cast<float>(M_PI) / 180.0f;
        const cv::Point2f dir(std::cos(rad), std::sin(rad));
        const int ankan_labels[4] = {
            id_back, label_for(data_map, "7z"), label_for(data_map, "7z"), id_back};
        for (int i = 0; i < 4; ++i) {
            const cv::Point2f p = cv::Point2f(740.0f, 320.0f) + dir * (i * 40.0f);
            ctx.add(make_rot_tile(p.x, p.y, 38.0f, 52.0f, 30.0f, ankan_labels[i]));
        }

        // 对家 foreshortened wall with dropped backs (missing slots 2, 5).
        const float top_step = 26.0f;
        for (int slot : {0, 1, 6, 7, 8}) {
            ctx.add(make_tile(280.0f + slot * top_step, 110.0f, 24.0f, 20.0f,
                              id_back));
        }
        ctx.add(make_tile(280.0f + 3 * top_step, 110.0f, 24.0f, 20.0f,
                          label_for(data_map, "6z")));
        ctx.add(make_tile(280.0f + 4 * top_step, 110.0f, 24.0f, 20.0f,
                          label_for(data_map, "0m")));

        assert_labels(ctx.dora_indicator_finder(), {"6z", "0m"});
    }
}

void test_convert_to_mahjong_melds(const std::map<int64_t, std::string>& data_map) {
    mahjongROI::init_label_map(data_map);
    assert(mahjongROI::tile_label_map.at(label_for(data_map, "0m")) == mahjong::Tile::RedManzu5);
    assert(mahjongROI::tile_label_map.at(label_for(data_map, "0p")) == mahjong::Tile::RedPinzu5);
    assert(mahjongROI::tile_label_map.at(label_for(data_map, "0s")) == mahjong::Tile::RedSouzu5);
    assert(mahjongROI::tile_label_map.at(label_for(data_map, "5m")) == mahjong::Tile::Manzu5);
    assert(mahjongROI::tile_label_map.at(label_for(data_map, "1z")) == mahjong::Tile::East);
    assert(mahjongROI::tile_label_map.at(label_for(data_map, "7z")) == mahjong::Tile::RedDragon);
    assert(mahjongROI::tile_label_map.find(label_for(data_map, "back")) ==
           mahjongROI::tile_label_map.end());

    // 1. Chi with red five: 4s(V) 0s(H) 6s(V) -> sorted ascending, discarded RedSouzu5
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "4s")));
        ctx.add(make_tile(152, 200, kHW, kHH, label_for(data_map, "0s")));
        ctx.add(make_tile(204, 192, kVW, kVH, label_for(data_map, "6s")));
        std::vector<mahjong::Meld> melds;
        assert(ctx.convertTo_fuuro(0, melds));
        assert(melds.size() == 1);
        assert(melds[0].type == mahjong::MeldType::Chi);
        assert((melds[0].tiles == std::vector<int>{
            mahjong::Tile::Souzu4, mahjong::Tile::RedSouzu5, mahjong::Tile::Souzu6}));
        assert(melds[0].discarded_tile == mahjong::Tile::RedSouzu5);
        assert(melds[0].from == mahjong::SeatType::Kamicha);
    }

    // 2. Chi unordered: 8s(H) 7s(V) 9s(V) -> sorted ascending 7s 8s 9s
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "8s")));
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "7s")));
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "9s")));
        std::vector<mahjong::Meld> melds;
        assert(ctx.convertTo_fuuro(0, melds));
        assert(melds.size() == 1);
        assert(melds[0].type == mahjong::MeldType::Chi);
        assert((melds[0].tiles == std::vector<int>{
            mahjong::Tile::Souzu7, mahjong::Tile::Souzu8, mahjong::Tile::Souzu9}));
        assert(melds[0].discarded_tile == mahjong::Tile::Souzu8);
        assert(melds[0].from == mahjong::SeatType::Kamicha);
    }

    // 3. Pon with red five: 5p(V) 0p(V) 5p(H) -> normal before red, Shimocha
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "5p")));
        ctx.add(make_tile(144, 192, kVW, kVH, label_for(data_map, "0p")));
        ctx.add(make_tile(196, 200, kHW, kHH, label_for(data_map, "5p")));
        std::vector<mahjong::Meld> melds;
        assert(ctx.convertTo_fuuro(2, melds));
        assert(melds.size() == 1);
        assert(melds[0].type == mahjong::MeldType::Pon);
        assert((melds[0].tiles == std::vector<int>{
            mahjong::Tile::Pinzu5, mahjong::Tile::Pinzu5, mahjong::Tile::RedPinzu5}));
        assert(melds[0].discarded_tile == mahjong::Tile::Pinzu5);
        assert(melds[0].from == mahjong::SeatType::Shimocha);
    }

    // 4. Daiminkan: 3p(V) 3p(H) 3p(V) 3p(V) -> Daiminkan, Toimen
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(152, 200, kHW, kHH, label_for(data_map, "3p")));
        ctx.add(make_tile(204, 192, kVW, kVH, label_for(data_map, "3p")));
        ctx.add(make_tile(248, 192, kVW, kVH, label_for(data_map, "3p")));
        std::vector<mahjong::Meld> melds;
        assert(ctx.convertTo_fuuro(0, melds));
        assert(melds.size() == 1);
        assert(melds[0].type == mahjong::MeldType::Daiminkan);
        assert((melds[0].tiles == std::vector<int>{
            mahjong::Tile::Pinzu3, mahjong::Tile::Pinzu3,
            mahjong::Tile::Pinzu3, mahjong::Tile::Pinzu3}));
        assert(melds[0].discarded_tile == mahjong::Tile::Pinzu3);
        assert(melds[0].from == mahjong::SeatType::Toimen);
    }

    // 5. Kakan with red five: 0m(H) + 5m(H) stacked + 5m(V) 5m(V) -> Kakan, Kamicha
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kHW, kHH, label_for(data_map, "0m")));
        ctx.add(make_tile(100, 155, kHW, kHH, label_for(data_map, "5m")));
        ctx.add(make_tile(152, 192, kVW, kVH, label_for(data_map, "5m")));
        ctx.add(make_tile(196, 192, kVW, kVH, label_for(data_map, "5m")));
        std::vector<mahjong::Meld> melds;
        assert(ctx.convertTo_fuuro(0, melds));
        assert(melds.size() == 1);
        assert(melds[0].type == mahjong::MeldType::Kakan);
        assert((melds[0].tiles == std::vector<int>{
            mahjong::Tile::Manzu5, mahjong::Tile::Manzu5,
            mahjong::Tile::Manzu5, mahjong::Tile::RedManzu5}));
        assert(melds[0].discarded_tile == mahjong::Tile::RedManzu5);
        assert(melds[0].from == mahjong::SeatType::Kamicha);
    }

    // 6. Ankan with red five: back 5s 0s back -> Ankan, 4 tiles, Self
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "back")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "5s")));
        ctx.add(make_tile(188, 200, kVW, kVH, label_for(data_map, "0s")));
        ctx.add(make_tile(232, 200, kVW, kVH, label_for(data_map, "back")));
        std::vector<mahjong::Meld> melds;
        assert(ctx.convertTo_fuuro(0, melds));
        assert(melds.size() == 1);
        assert(melds[0].type == mahjong::MeldType::Ankan);
        assert((melds[0].tiles == std::vector<int>{
            mahjong::Tile::Souzu5, mahjong::Tile::Souzu5,
            mahjong::Tile::Souzu5, mahjong::Tile::RedSouzu5}));
        assert(melds[0].discarded_tile == mahjong::Tile::Null);
        assert(melds[0].from == mahjong::SeatType::Self);
    }

    // 7. Negative case clears out_melds and returns false
    {
        ROIContext ctx;
        ctx.add(make_tile(100, 200, kVW, kVH, label_for(data_map, "1m")));
        ctx.add(make_tile(144, 200, kVW, kVH, label_for(data_map, "1m")));
        std::vector<mahjong::Meld> melds = {
            mahjong::Meld{mahjong::MeldType::Pon,
                          {mahjong::Tile::East, mahjong::Tile::East, mahjong::Tile::East},
                          mahjong::Tile::East, mahjong::SeatType::Kamicha}};
        assert(!ctx.convertTo_fuuro(0, melds));
        assert(melds.empty());
    }
}

}  // namespace

int main() {
    const auto data_map = make_data_map();
    test_init_label_map(data_map);
    test_single_melds(data_map);
    test_multi_melds(data_map);
    test_negative_cases(data_map);
    test_hand_hais(data_map);
    test_waiting_hand_hais(data_map);
    test_rotated_90(data_map);
    test_dora_indicator_finder(data_map);
    test_convert_to_mahjong_melds(data_map);
    test_tile_tracker();
    std::cout << "All detectROI tests passed." << std::endl;
    return 0;
}
