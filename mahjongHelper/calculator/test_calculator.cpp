#include "calculator.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <iostream>
#include <vector>

using namespace agariCalculator;

namespace {

constexpr hai man(uint8_t rank1to9) {
    return hai{static_cast<uint8_t>(rank1to9 - 1), 0};
}
constexpr hai pin(uint8_t rank1to9) {
    return hai{static_cast<uint8_t>(rank1to9 - 1), 1};
}
constexpr hai sou(uint8_t rank1to9) {
    return hai{static_cast<uint8_t>(rank1to9 - 1), 2};
}
constexpr hai zi(uint8_t idx0to6) {
    return hai{idx0to6, 3};
}

constexpr hai kEast = zi(0);
constexpr hai kSouth = zi(1);
constexpr hai kWest = zi(2);
constexpr hai kNorth = zi(3);
constexpr hai kHaku = zi(4);
constexpr hai kHatsu = zi(5);
constexpr hai kChun = zi(6);

bool has_yaku(const std::vector<YakuEntry>& yakus, YakuType target) {
    return std::any_of(yakus.begin(), yakus.end(), [&](const YakuEntry& y) {
        return y.type == target;
    });
}

int count_yaku(const std::vector<YakuEntry>& yakus, YakuType target) {
    return static_cast<int>(std::count_if(
        yakus.begin(), yakus.end(), [&](const YakuEntry& y) {
            return y.type == target;
        }));
}

decodedhais decode_unique(const std::vector<hai>& hais,
                          const std::vector<fuuro>& fuuros) {
    std::vector<decodedhais> res;
    bool ok = hais2mianzi(hais, fuuros, res);
    assert(ok && !res.empty());
    return res.front();
}

void test_regular_hand_yaku() {
    // 1. 平和 + 断幺九 + 一杯口 + 三色同顺 (234m 234p 234p 234s + 66s, 荣和 4m)
    {
        std::vector<hai> h = {man(2), man(3), man(4), pin(2), pin(3),
                              pin(4), pin(2), pin(3), pin(4), sou(2),
                              sou(3), sou(4), sou(6), sou(6)};
        decodedhais d = decode_unique(h, {});
        auto y = calc_mianzi_hand_yaku(d, man(4), false, 1, 0);
        assert(y.yakuman_multiplier == 0);
        assert(y.is_pinfu);
        assert(has_yaku(y.yakus, YakuType::Tanyao));
        assert(has_yaku(y.yakus, YakuType::Pinfu));
        assert(has_yaku(y.yakus, YakuType::Iipeikou));
        assert(has_yaku(y.yakus, YakuType::SanshokuDoujun));
        assert(y.total_han == 5);  // 1 + 1 + 1 + 2
        assert(calc_mianzi_fu(d, man(4), false, 1, 0) == 30);
    }

    // 2. 二杯口 vs 一杯口互斥 (112233m 445566p 88s, 荣和 4p 为两面平和二杯口，荣和 3m 为边张无平和)
    {
        std::vector<hai> h = {man(1), man(1), man(2), man(2), man(3),
                              man(3), pin(4), pin(4), pin(5), pin(5),
                              pin(6), pin(6), sou(8), sou(8)};
        decodedhais d = decode_unique(h, {});
        auto y_pinfu = calc_mianzi_hand_yaku(d, pin(4), false, 1, 0);
        assert(has_yaku(y_pinfu.yakus, YakuType::Ryanpeikou));
        assert(!has_yaku(y_pinfu.yakus, YakuType::Iipeikou));
        assert(has_yaku(y_pinfu.yakus, YakuType::Pinfu));
        assert(y_pinfu.total_han == 4);

        auto y_penchan = calc_mianzi_hand_yaku(d, man(3), false, 1, 0);
        assert(has_yaku(y_penchan.yakus, YakuType::Ryanpeikou));
        assert(!has_yaku(y_penchan.yakus, YakuType::Pinfu));
        assert(y_penchan.total_han == 3);
    }

    // 3. 副露食断 + 副露三色减番 + 一气通贯减番
    {
        std::vector<hai> h = {man(1), man(2), man(3), man(4), man(5),
                              man(6), man(7), man(8), man(9), sou(5),
                              sou(5)};
        std::vector<fuuro> f = {{pin(1), fuuro_sig::chi}};  // 123p
        decodedhais d = decode_unique(h, f);
        auto y = calc_mianzi_hand_yaku(d, man(6), false, 1, 0);
        assert(has_yaku(y.yakus, YakuType::Ittsuu));
        assert(y.total_han == 1);  // 食下 1 番
        assert(!has_yaku(y.yakus, YakuType::Pinfu));
        assert(!has_yaku(y.yakus, YakuType::Tanyao));

        // 副露断幺九（食断）
        std::vector<hai> h_tan = {man(2), man(3), man(4), pin(4), pin(5),
                                  pin(6), sou(7), sou(7), sou(6), sou(6),
                                  sou(6)};
        std::vector<fuuro> f_tan = {{man(6), fuuro_sig::chi}};
        decodedhais dt = decode_unique(h_tan, f_tan);
        auto yt = calc_mianzi_hand_yaku(dt, sou(7), false, 1, 0);
        assert(has_yaku(yt.yakus, YakuType::Tanyao));
        assert(yt.total_han == 1);
    }

    // 4. 混全带幺九 vs 纯全带幺九 vs 混老头
    {
        // 混全带幺九（门清 2 番）：123m 789p 111s WWW + 99m（客风西不计役牌）
        std::vector<hai> h = {man(1), man(2), man(3), pin(7), pin(8),
                              pin(9), sou(1), sou(1), sou(1), kWest,
                              kWest,  kWest,  man(9), man(9)};
        decodedhais d = decode_unique(h, {});
        auto y = calc_mianzi_hand_yaku(d, man(2), true, 1, 0);
        assert(has_yaku(y.yakus, YakuType::Chanta));
        assert(!has_yaku(y.yakus, YakuType::Junchan));
        assert(!has_yaku(y.yakus, YakuType::Honroutou));
        assert(y.total_han == 2);

        // 纯全带幺九（副露 2 番）：123m 789m 111p 99s + 789s(chi)
        std::vector<hai> hj = {man(1), man(2), man(3), man(7), man(8),
                               man(9), pin(1), pin(1), pin(1), sou(9),
                               sou(9)};
        std::vector<fuuro> fj = {{sou(7), fuuro_sig::chi}};
        decodedhais dj = decode_unique(hj, fj);
        auto yj = calc_mianzi_hand_yaku(dj, man(8), false, 1, 0);
        assert(has_yaku(yj.yakus, YakuType::Junchan));
        assert(yj.total_han == 2);

        // 混老头 + 对对和 + 小三元 + 役牌（白、发）
        std::vector<hai> h_hr = {man(1), man(1), man(1), pin(9),  pin(9),
                                 pin(9), kHatsu, kHatsu, kHatsu, kChun,
                                 kChun};
        std::vector<fuuro> f_hr = {{kHaku, fuuro_sig::pon}};
        decodedhais d_hr = decode_unique(h_hr, f_hr);
        auto y_hr = calc_mianzi_hand_yaku(d_hr, man(1), false, 1, 0);
        assert(has_yaku(y_hr.yakus, YakuType::Honroutou));
        assert(has_yaku(y_hr.yakus, YakuType::Toitoihou));
        assert(has_yaku(y_hr.yakus, YakuType::Shousangen));
        assert(has_yaku(y_hr.yakus, YakuType::YakuhaiHaku));
        assert(has_yaku(y_hr.yakus, YakuType::YakuhaiHatsu));
        // 2 + 2 + 2 + 1 + 1 = 8 番
        assert(y_hr.total_han == 8);
    }

    // 5. 三暗刻（自摸成立 vs 双碰荣和降明刻）+ 三杠子 + 三色同刻
    {
        std::vector<hai> h = {man(2), man(2), man(2), pin(2), pin(2),
                              pin(2), sou(2), sou(2), sou(2), man(4),
                              man(5), man(6), pin(9), pin(9)};
        decodedhais d = decode_unique(h, {});
        // 自摸 2s -> 三暗刻 + 三色同刻 = 4 番
        auto yt = calc_mianzi_hand_yaku(d, sou(2), true, 1, 0);
        assert(has_yaku(yt.yakus, YakuType::Sanankou));
        assert(has_yaku(yt.yakus, YakuType::SanshokuDoukou));
        assert(yt.total_han == 4);
        // 荣和 2s -> 222s 降明刻，只剩 2 暗刻 -> 无三暗刻，仅三色同刻 2 番
        auto yr = calc_mianzi_hand_yaku(d, sou(2), false, 1, 0);
        assert(!has_yaku(yr.yakus, YakuType::Sanankou));
        assert(has_yaku(yr.yakus, YakuType::SanshokuDoukou));
        assert(yr.total_han == 2);

        // 三杠子（含 1 暗杠 + 2 明杠，带 123m 避免食断）
        std::vector<hai> hk = {man(1), man(2), man(3), pin(5), pin(5)};
        std::vector<fuuro> fk = {
            {sou(7), fuuro_sig::ankang},
            {pin(8), fuuro_sig::kang},
            {sou(3), fuuro_sig::kang},
        };
        decodedhais dk = decode_unique(hk, fk);
        auto yk = calc_mianzi_hand_yaku(dk, man(1), false, 1, 0);
        assert(has_yaku(yk.yakus, YakuType::Sankantsu));
        assert(yk.total_han == 2);
    }

    // 6. 役牌：连风刻子计 2 番 + 混一色 vs 清一色
    {
        std::vector<hai> h = {man(1), man(2), man(3), man(2), man(3),
                              man(4), man(9), man(9)};
        std::vector<fuuro> f = {{kEast, fuuro_sig::pon}, {man(7), fuuro_sig::chi}};
        decodedhais d = decode_unique(h, f);
        auto y = calc_mianzi_hand_yaku(d, man(9), false, 0, 0);  // 东场东家
        assert(has_yaku(y.yakus, YakuType::YakuhaiSeatWind));
        assert(has_yaku(y.yakus, YakuType::YakuhaiRoundWind));
        assert(has_yaku(y.yakus, YakuType::Honitsu));
        assert(y.total_han == 4);  // 1 + 1 + 2(副露混一色)

        std::vector<hai> hc = {pin(1), pin(1), pin(1), pin(2), pin(3),
                               pin(4), pin(5), pin(6), pin(7), pin(8),
                               pin(8), pin(8), pin(9), pin(9)};
        decodedhais dc = decode_unique(hc, {});
        auto yc = calc_mianzi_hand_yaku(dc, pin(9), true, 1, 0);
        assert(has_yaku(yc.yakus, YakuType::Chinitsu));
        assert(!has_yaku(yc.yakus, YakuType::Honitsu));
    }

    // 7. 七对子 & 门前清自摸不包含在手役中
    {
        std::vector<hai> hq = {man(2), man(2), man(5), man(5), pin(3),
                               pin(3), pin(7), pin(7), sou(4), sou(4),
                               sou(6), sou(6), sou(8), sou(8)};
        auto yq = calc_qidui_hand_yaku(hq);
        assert(has_yaku(yq.yakus, YakuType::Chiitoitsu));
        assert(has_yaku(yq.yakus, YakuType::Tanyao));
        assert(yq.total_han == 3);
    }
}

void test_yakuman_and_rules() {
    // 1. 国士无双 vs 国士十三面（Majsoul 2x vs MLeague 1x）
    {
        std::vector<hai> h1 = {man(1), man(9), pin(1), pin(9), sou(1),
                               sou(9), kEast,  kSouth, kWest,  kNorth,
                               kHaku,  kHatsu, kChun,  man(1)};
        // 胡 1m（听 13 面）
        auto ym13 = calc_kokushi_hand_yaku(h1, man(1), RuleConfig::Majsoul);
        assert(ym13.yakuman_multiplier == 2);
        assert(has_yaku(ym13.yakus, YakuType::KokushiMusou13));

        auto yl13 = calc_kokushi_hand_yaku(h1, man(1), RuleConfig::MLeague);
        assert(yl13.yakuman_multiplier == 1);
        assert(has_yaku(yl13.yakus, YakuType::KokushiMusou13));

        // 胡 9m（普通单面国士）
        auto ym1 = calc_kokushi_hand_yaku(h1, man(9), RuleConfig::Majsoul);
        assert(ym1.yakuman_multiplier == 1);
        assert(has_yaku(ym1.yakus, YakuType::KokushiMusou));
    }

    // 2. 四暗刻 vs 四暗刻单骑（荣和仅单骑成立）
    {
        std::vector<hai> h = {man(2), man(2), man(2), pin(3), pin(3),
                              pin(3), sou(4), sou(4), sou(4), sou(6),
                              sou(6), sou(6), man(8), man(8)};
        decodedhais d = decode_unique(h, {});
        // 荣和 8m -> 四暗刻单骑：Majsoul 2x, MLeague 1x
        auto yt_ms = calc_mianzi_hand_yaku(d, man(8), false, 1, 0, RuleConfig::Majsoul);
        auto yt_ml = calc_mianzi_hand_yaku(d, man(8), false, 1, 0, RuleConfig::MLeague);
        assert(yt_ms.yakuman_multiplier == 2);
        assert(yt_ml.yakuman_multiplier == 1);
        assert(has_yaku(yt_ms.yakus, YakuType::SuuankouTanki));

        // 自摸 2m -> 普通四暗刻 1x
        auto ys_tsumo = calc_mianzi_hand_yaku(d, man(2), true, 1, 0, RuleConfig::Majsoul);
        assert(ys_tsumo.yakuman_multiplier == 1);
        assert(has_yaku(ys_tsumo.yakus, YakuType::Suuankou));

        // 荣和 2m -> 降为三暗刻 + 对对和，不是四暗刻！
        auto ys_ron = calc_mianzi_hand_yaku(d, man(2), false, 1, 0, RuleConfig::Majsoul);
        assert(ys_ron.yakuman_multiplier == 0);
        assert(has_yaku(ys_ron.yakus, YakuType::Sanankou));
        assert(has_yaku(ys_ron.yakus, YakuType::Toitoihou));
    }

    // 3. 九莲宝灯 vs 纯正九莲宝灯
    {
        std::vector<hai> h = {man(1), man(1), man(1), man(2), man(3),
                              man(4), man(5), man(5), man(6), man(7),
                              man(8), man(9), man(9), man(9)};
        decodedhais d = decode_unique(h, {});
        auto jp_ms = calc_mianzi_hand_yaku(d, man(5), false, 1, 0, RuleConfig::Majsoul);
        auto jp_ml = calc_mianzi_hand_yaku(d, man(5), false, 1, 0, RuleConfig::MLeague);
        assert(jp_ms.yakuman_multiplier == 2);
        assert(jp_ml.yakuman_multiplier == 1);
        assert(has_yaku(jp_ms.yakus, YakuType::JunseiChuurenPoutou));

        auto ch = calc_mianzi_hand_yaku(d, man(4), false, 1, 0, RuleConfig::Majsoul);
        assert(ch.yakuman_multiplier == 1);
        assert(has_yaku(ch.yakus, YakuType::ChuurenPoutou));
    }

    // 4. 大四喜 + 字一色 复合役满（Majsoul 3x vs MLeague 2x），以及大三元、小四喜、清老头、绿一色（有/无发）、四杠子
    {
        std::vector<hai> h_dai = {kNorth, kNorth, kNorth, kHaku, kHaku};
        std::vector<fuuro> f_dai = {
            {kEast, fuuro_sig::pon},
            {kSouth, fuuro_sig::pon},
            {kWest, fuuro_sig::ankang},
        };
        decodedhais d_dai = decode_unique(h_dai, f_dai);
        auto y_ms = calc_mianzi_hand_yaku(d_dai, kHaku, false, 1, 0, RuleConfig::Majsoul);
        auto y_ml = calc_mianzi_hand_yaku(d_dai, kHaku, false, 1, 0, RuleConfig::MLeague);
        assert(has_yaku(y_ms.yakus, YakuType::Daisuushii));
        assert(has_yaku(y_ms.yakus, YakuType::Tsuuiisou));
        assert(y_ms.yakuman_multiplier == 3);  // 大四喜 2 + 字一色 1
        assert(y_ml.yakuman_multiplier == 2);  // 大四喜 1 + 字一色 1

        // 绿一色（无发亦成立）
        std::vector<hai> h_g = {sou(2), sou(3), sou(4), sou(2), sou(3),
                                sou(4), sou(6), sou(6), sou(6), sou(8),
                                sou(8), sou(8), sou(2), sou(2)};
        decodedhais dg = decode_unique(h_g, {});
        auto yg = calc_mianzi_hand_yaku(dg, sou(8), true, 1, 0);
        assert(yg.yakuman_multiplier == 1);
        assert(has_yaku(yg.yakus, YakuType::Ryuuiisou));

        // 绿一色（含发）
        std::vector<hai> h_gf = {sou(2), sou(3), sou(4), sou(6), sou(6),
                                 sou(6), sou(8), sou(8), sou(8), kHatsu,
                                 kHatsu, kHatsu, sou(2), sou(2)};
        decodedhais dgf = decode_unique(h_gf, {});
        auto ygf = calc_mianzi_hand_yaku(dgf, kHatsu, false, 1, 0);
        assert(ygf.yakuman_multiplier == 1);
        assert(has_yaku(ygf.yakus, YakuType::Ryuuiisou));

        // 清老头 + 四杠子
        std::vector<hai> h_cr = {sou(1), sou(1)};
        std::vector<fuuro> f_cr = {
            {man(1), fuuro_sig::ankang},
            {man(9), fuuro_sig::kang},
            {pin(1), fuuro_sig::kang},
            {pin(9), fuuro_sig::kang},
        };
        decodedhais d_cr = decode_unique(h_cr, f_cr);
        auto y_cr = calc_mianzi_hand_yaku(d_cr, sou(1), false, 1, 0);
        assert(has_yaku(y_cr.yakus, YakuType::Chinroutou));
        assert(has_yaku(y_cr.yakus, YakuType::Suukantsu));
        assert(y_cr.yakuman_multiplier == 2);

        // 大三元 + 字一色（两套规则均 2x）
        std::vector<hai> h_d3 = {kHaku, kHaku, kHaku, kHatsu, kHatsu,
                                 kHatsu, kEast, kEast};
        std::vector<fuuro> f_d3 = {{kChun, fuuro_sig::pon}, {kWest, fuuro_sig::pon}};
        decodedhais dd3 = decode_unique(h_d3, f_d3);
        assert(calc_mianzi_hand_yaku(dd3, kEast, false, 1, 0, RuleConfig::Majsoul).yakuman_multiplier == 2);
        assert(calc_mianzi_hand_yaku(dd3, kEast, false, 1, 0, RuleConfig::MLeague).yakuman_multiplier == 2);

        // 小四喜
        std::vector<hai> h_xs = {kEast, kEast, kEast, kSouth, kSouth,
                                 kSouth, kWest, kWest, kWest, kNorth,
                                 kNorth, man(2), man(3), man(4)};
        decodedhais dxs = decode_unique(h_xs, {});
        assert(has_yaku(calc_mianzi_hand_yaku(dxs, kNorth, false, 1, 0).yakus, YakuType::Shousuushii));

        // 字一色七对子
        std::vector<hai> h_qzi = {kEast, kEast, kSouth, kSouth, kWest, kWest, kNorth,
                                  kNorth, kHaku, kHaku, kHatsu, kHatsu, kChun, kChun};
        assert(calc_qidui_hand_yaku(h_qzi).yakuman_multiplier == 1);
    }
}

void test_fu_calculations() {
    // 1. 平和自摸 20 符
    {
        std::vector<hai> h = {man(2), man(3), man(4), pin(3), pin(4),
                              pin(5), sou(5), sou(6), sou(7), pin(6),
                              pin(7), pin(8), man(8), man(8)};
        decodedhais d = decode_unique(h, {});
        assert(calc_mianzi_fu(d, man(2), true, 1, 0) == 20);
        // 门清荣和两面 30 符
        assert(calc_mianzi_fu(d, man(2), false, 1, 0) == 30);
        // 嵌张荣和：20 + 10 + 2 = 32 -> 40 符
        assert(calc_mianzi_fu(d, man(3), false, 1, 0) == 40);
    }

    // 2. 副露平和型：荣和强制进位 30 符，自摸 20+2=22 进位 30 符
    {
        std::vector<hai> h = {man(2), man(3), man(4), pin(3), pin(4),
                              pin(5), man(8), man(8)};
        std::vector<fuuro> f = {{sou(2), fuuro_sig::chi}, {pin(6), fuuro_sig::chi}};
        decodedhais d = decode_unique(h, f);
        assert(calc_mianzi_fu(d, man(2), false, 1, 0) == 30);
        assert(calc_mianzi_fu(d, man(2), true, 1, 0) == 30);
    }

    // 3. 暗杠 vs 明杠 符数（16/32 vs 8/16）
    {
        std::vector<hai> h = {man(2), man(3), man(4), pin(3), pin(4),
                              pin(5), sou(5), sou(6), sou(7), man(8),
                              man(8)};
        // 幺九暗杠：20(底) + 10(门清荣) + 32(暗杠) = 62 -> 70 符
        decodedhais d_ank = decode_unique(h, {{man(9), fuuro_sig::ankang}});
        assert(calc_mianzi_fu(d_ank, man(2), false, 1, 0) == 70);
        // 幺九明杠：20(底) + 16(明杠) = 36 -> 40 符
        decodedhais d_min = decode_unique(h, {{man(9), fuuro_sig::kang}});
        assert(calc_mianzi_fu(d_min, man(2), false, 1, 0) == 40);
    }

    // 4. 连风雀头：雀魂 4 符 vs M-League 2 符
    {
        // 门清荣和东，东场东家，东雀头 + 222m(暗4) + 333p(暗4) + 456s + 789s
        // Majsoul: 20 + 10 + 4 + 4 + 4 = 42 -> 50 符
        // MLeague: 20 + 10 + 2 + 4 + 4 = 40 -> 40 符
        std::vector<hai> h = {man(2), man(2), man(2), pin(3), pin(3),
                              pin(3), sou(4), sou(5), sou(6), sou(7),
                              sou(8), sou(9), kEast,  kEast};
        decodedhais d = decode_unique(h, {});
        assert(calc_mianzi_fu(d, sou(4), false, 0, 0, RuleConfig::Majsoul) == 50);
        assert(calc_mianzi_fu(d, sou(4), false, 0, 0, RuleConfig::MLeague) == 40);
    }

    // 5. wait_target 消歧：222m + 234m 荣和 2m 应归入 234m 保留 222m 暗刻 (+4符) 且成立三暗刻
    {
        std::vector<hai> h = {man(2), man(2), man(2), man(2), man(3),
                              man(4), pin(5), pin(5), pin(5), sou(6),
                              sou(6), sou(6), pin(9), pin(9)};
        decodedhais d = decode_unique(h, {});
        // mianzis 中存在 222m 和 234m，归入 234m 时算边张/两面，222m 仍是暗刻 -> 三暗刻成立
        auto y_best = calc_mianzi_hand_yaku(d, man(2), false, 1, 0);
        assert(has_yaku(y_best.yakus, YakuType::Sanankou));
    }
}

void test_point_table() {
    // 非法番符组合
    assert(!lookup_points(1, 20, false, true).valid);
    assert(!lookup_points(2, 20, false, false).valid);
    assert(!lookup_points(1, 25, false, false).valid);
    assert(!lookup_points(2, 25, false, true).valid);

    // 子家 30符 1~4 番荣和（Majsoul）
    assert(lookup_points(1, 30, false, false, RuleConfig::Majsoul).ron_pay == 1000);
    assert(lookup_points(2, 30, false, false, RuleConfig::Majsoul).ron_pay == 2000);
    assert(lookup_points(3, 30, false, false, RuleConfig::Majsoul).ron_pay == 3900);
    assert(lookup_points(4, 30, false, false, RuleConfig::Majsoul).ron_pay == 7700);

    // 切上满贯（30符4番 & 60符3番）
    assert(lookup_points(4, 30, false, false, RuleConfig::MLeague).ron_pay == 8000);
    assert(lookup_points(4, 30, true, false, RuleConfig::MLeague).ron_pay == 12000);
    assert(lookup_points(3, 60, false, false, RuleConfig::Majsoul).ron_pay == 7700);
    assert(lookup_points(3, 60, false, false, RuleConfig::MLeague).ron_pay == 8000);

    // 20符自摸（平和自摸）
    auto p20_2 = lookup_points(2, 20, false, true);
    assert(p20_2.valid && p20_2.tsumo_ko_pay == 400 && p20_2.tsumo_oya_pay == 700);
    auto p20_3_oya = lookup_points(3, 20, true, true);
    assert(p20_3_oya.valid && p20_3_oya.tsumo_ko_pay == 1300);

    // 25符（七对子）
    assert(lookup_points(2, 25, false, false).ron_pay == 1600);
    auto p25_3 = lookup_points(3, 25, false, true);
    assert(p25_3.tsumo_ko_pay == 800 && p25_3.tsumo_oya_pay == 1600);

    // 满贯~三倍满与累计役满对比
    assert(lookup_points(5, 30, false, false).ron_pay == 8000);
    assert(lookup_points(6, 30, true, true).tsumo_ko_pay == 6000);
    assert(lookup_points(8, 30, false, false).ron_pay == 16000);
    assert(lookup_points(11, 30, false, false).ron_pay == 24000);

    auto p13_ms = lookup_points(13, 30, false, false, RuleConfig::Majsoul);
    auto p13_ml = lookup_points(13, 30, false, false, RuleConfig::MLeague);
    assert(p13_ms.tier == ScoreTier::KazoeYakuman && p13_ms.ron_pay == 32000);
    assert(p13_ml.tier == ScoreTier::Sanbaiman && p13_ml.ron_pay == 24000);

    // 役满 + 本场 + 立直棒
    auto py = lookup_points(0, 0, true, true, RuleConfig::Majsoul, 2, 1, 2);
    assert(py.tier == ScoreTier::Yakuman && py.tsumo_ko_pay == 32100);
    assert(py.total_gain == 32100 * 3 + 2000);
    assert(py.label.find("亲家双倍役满") != std::string::npos);

    // 边界保护：负符数、过大役满倍数、超大符数不溢出
    assert(!lookup_points(5, -10, false, false).valid);
    assert(!lookup_points(0, 0, false, false, RuleConfig::Majsoul, 101).valid);
    assert(!lookup_points(1, 30, false, false, RuleConfig::Majsoul, 0, -1, 0).valid);
    auto p_hi1 = lookup_points(1, 150, false, false);
    assert(p_hi1.valid && p_hi1.tier == ScoreTier::Normal && p_hi1.ron_pay == 4800);
    auto p_hi2 = lookup_points(1, 250, false, false);
    assert(p_hi2.valid && p_hi2.tier == ScoreTier::Mangan && p_hi2.ron_pay == 8000);
    auto p_hi3 = lookup_points(1, 1000000, false, false);
    assert(p_hi3.valid && p_hi3.tier == ScoreTier::Mangan && p_hi3.ron_pay == 8000);
    auto p_hi4 = lookup_points(1, INT_MAX, false, false);
    assert(p_hi4.valid && p_hi4.tier == ScoreTier::Mangan && p_hi4.ron_pay == 8000);
}

void test_full_agari_score() {
    // 1. 高点法：同时可作七对子与二杯口（112233m 445566p 88s，自摸 8s）
    // 七对子：七对(2) + 门清自摸(1) = 3番25符 (1600/3200=6400? wait 800/1600 -> 3200? 3番25符子家自摸 800/1600=3200)
    // 二杯口：二杯口(3) + 门清自摸(1) = 4番30符（单骑+2符 -> 20+2+2=24->30）(Majsoul 2000/3900 = 7900)
    {
        AgariContext ctx;
        ctx.hais = {man(1), man(1), man(2), man(2), man(3), man(3), pin(4),
                    pin(4), pin(5), pin(5), pin(6), pin(6), sou(8), sou(8)};
        ctx.agari_hai = sou(8);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;
        ctx.rule = RuleConfig::Majsoul;
        auto res = calc_agari_score(ctx);
        assert(res.valid);
        assert(has_yaku(res.yakus, YakuType::Ryanpeikou));
        assert(has_yaku(res.yakus, YakuType::MenzenTsumo));
        assert(res.han == 4 && res.fu == 30);
        assert(res.points.total_gain == 7900);
    }

    // 2. 高点法：123m + 345m 荣和 3m，应归为 345m 两面拿平和+立直(2番30符 2000)而非 123m 边张(1番40符 1300)
    {
        AgariContext ctx;
        ctx.hais = {man(1), man(2), man(3), man(3), man(4), man(5), pin(4),
                    pin(5), pin(6), sou(6), sou(7), sou(8), sou(9), sou(9)};
        ctx.agari_hai = man(3);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = false;
        ctx.extra_yaku.riichi = true;
        auto res = calc_agari_score(ctx);
        assert(res.valid && has_yaku(res.yakus, YakuType::Pinfu));
        assert(res.han == 2 && res.fu == 30 && res.points.ron_pay == 2000);
    }

    // 3. 宝牌不能起和（无役仅带宝牌+赤宝牌：123m 456p 789s + 客风南刻 + 99p，嵌张荣和 5p）
    {
        AgariContext ctx;
        ctx.hais = {man(1), man(2), man(3), pin(4), pin(5), pin(6), sou(7),
                    sou(8), sou(9), kSouth, kSouth, kSouth, pin(9), pin(9)};
        ctx.agari_hai = pin(5);
        ctx.seat_wind = 2;   // 西家
        ctx.round_wind = 0;  // 东场 -> 南为客风
        ctx.is_tsumo = false;
        ctx.dora_indicators = {pin(8)};  // dora 为 9p（手上有 2 张）
        ctx.akadora_count = 1;
        auto res = calc_agari_score(ctx);
        assert(!res.valid);
        assert(res.error_reason == "no yaku");
    }

    // 4. 暗杠 4 张宝牌全计 + 未立直忽略里宝牌 + 岭上开花
    {
        AgariContext ctx;
        ctx.hais = {man(2), man(3), man(4), pin(4), pin(5), pin(6), sou(3),
                    sou(4), sou(5), sou(8), sou(8)};
        ctx.fuuros = {{man(6), fuuro_sig::ankang}};
        ctx.agari_hai = sou(8);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;
        ctx.extra_yaku.rinshan = true;
        ctx.dora_indicators = {man(5)};     // dora=6m -> 暗杠 4 张！
        ctx.uradora_indicators = {sou(7)};  // 未立直不计里宝！
        ctx.akadora_count = 1;
        auto res = calc_agari_score(ctx);
        assert(res.valid);
        assert(res.dora == 4);
        assert(res.uradora == 0);
        assert(res.akadora == 1);
        // 断幺(1) + 门前清自摸和(1) + 岭上(1) + 宝4 + 赤1 = 8 番（倍满）
        assert(has_yaku(res.yakus, YakuType::MenzenTsumo));
        assert(has_yaku(res.yakus, YakuType::Rinshan));
        assert(res.han == 8);
        assert(res.points.tier == ScoreTier::Baiman);
    }

    // 5. 立直时里宝牌生效 & 天和/地和复合累计
    {
        AgariContext ctx;
        ctx.hais = {man(2), man(3), man(4), pin(3), pin(4), pin(5), sou(5),
                    sou(6), sou(7), pin(6), pin(7), pin(8), man(9), man(9)};
        ctx.agari_hai = man(2);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;
        ctx.extra_yaku.double_riichi = true;
        ctx.extra_yaku.riichi = true;  // 与 double_riichi 不叠加
        ctx.extra_yaku.ippatsu = true;
        ctx.uradora_indicators = {man(8)};  // uradora=9m (2张)
        auto res = calc_agari_score(ctx);
        assert(res.valid);
        assert(count_yaku(res.yakus, YakuType::Riichi) == 0);
        assert(count_yaku(res.yakus, YakuType::DoubleRiichi) == 1);
        assert(res.uradora == 2);
        // 两立(2) + 一发(1) + 门自(1) + 平和(1) + 里2 = 7 番（跳满 3000/6000）
        assert(res.han == 7 && res.points.tier == ScoreTier::Haneman);

        // 亲家天和 + 任意四暗刻 -> 双倍役满
        AgariContext ctx_ten;
        ctx_ten.hais = {man(2), man(2), man(2), pin(3), pin(3), pin(3), sou(4),
                        sou(4), sou(4), sou(6), sou(6), sou(6), man(8), man(8)};
        ctx_ten.agari_hai = sou(4);
        ctx_ten.seat_wind = 0;  // 亲家
        ctx_ten.is_tsumo = true;
        ctx_ten.extra_yaku.tenhou = true;
        auto rten = calc_agari_score(ctx_ten);
        assert(rten.valid && rten.yakuman_multiplier == 2);
        assert(has_yaku(rten.yakus, YakuType::Tenhou));
        assert(has_yaku(rten.yakus, YakuType::Suuankou));
    }

    // 6. 累计役满（13番）与常规役在 Majsoul vs M-League 差异
    {
        AgariContext ctx;
        ctx.hais = {man(1), man(1), man(2), man(2), man(3), man(3), man(4),
                    man(5), man(6), man(7), man(8), man(9), man(5), man(5)};
        ctx.agari_hai = man(4);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;
        ctx.extra_yaku.riichi = true;
        ctx.extra_yaku.ippatsu = true;
        ctx.dora_indicators = {man(9), man(9)};  // dora=1m (2*2=4)
        // 清一色(6) + 平和(1) + 一杯口(1) + 门自(1) + 立直(1) + 一发(1) + 宝4 = 15 番
        ctx.rule = RuleConfig::Majsoul;
        auto ms = calc_agari_score(ctx);
        assert(ms.valid && ms.points.tier == ScoreTier::KazoeYakuman);
        assert(ms.points.total_gain == 32000);

        ctx.rule = RuleConfig::MLeague;
        auto ml = calc_agari_score(ctx);
        assert(ml.valid && ml.points.tier == ScoreTier::Sanbaiman);
        assert(ml.points.total_gain == 24000);
    }
}

void test_api_contracts() {
    // 1. hais2mianzi 任何失败路径都不修改 result（合法但不成和 / 牌面非法 / 张数不对）
    {
        std::vector<decodedhais> r;
        std::vector<hai> good = {man(2), man(2), man(2), pin(3), pin(3),
                                 pin(3), sou(4), sou(4), sou(4), man(5),
                                 man(6), man(7), pin(9), pin(9)};
        assert(hais2mianzi(good, {}, r));
        const size_t n = r.size();
        assert(n > 0);
        const hai quetou_before = r.front().quetou;

        // 14 张合法牌但不成和：111m 222m 333p 444s + 东 西（单张字牌无法成对也无法成刻）
        std::vector<hai> dead = {man(1), man(1), man(1), man(2), man(2),
                                 man(2), pin(3), pin(3), pin(3), sou(4),
                                 sou(4), sou(4), kEast,  kWest};
        assert(!hais2mianzi(dead, {}, r));
        assert(r.size() == n);
        assert(hai_equal(r.front().quetou, quetou_before));

        // 牌面非法（num==9 的数牌）
        std::vector<hai> illegal = {hai{9, 0}, man(2), man(3), man(4),
                                    pin(3),  pin(4), pin(5), sou(5),
                                    sou(6),  sou(7), pin(6), pin(7),
                                    pin(8),  man(8)};
        assert(!hais2mianzi(illegal, {}, r));
        assert(r.size() == n);

        // 张数不对
        assert(!hais2mianzi({man(1)}, {}, r));
        assert(r.size() == n);
    }

    // 2. num==9 的万/筒/索必须被拒绝，不再被静默别名成下一花色的 1
    {
        std::vector<decodedhais> r;
        std::vector<hai> tail = {man(2), man(3), man(4), pin(3), pin(4),
                                 pin(5), sou(5), sou(6), sou(7), pin(6),
                                 pin(7), pin(8), man(8)};
        for (uint8_t cls = 0; cls < 3; ++cls) {
            std::vector<hai> h = tail;
            h.insert(h.begin(), hai{9, cls});
            assert(!hais2mianzi(h, {}, r));
        }
    }

    // 3. 手牌 + 副露合计同牌超过 4 张必须被拒绝
    {
        std::vector<decodedhais> r;
        std::vector<hai> h = {man(1), man(2), man(3), pin(5), pin(5)};
        std::vector<fuuro> f = {{man(2), fuuro_sig::ankang},
                                {pin(8), fuuro_sig::kang},
                                {sou(3), fuuro_sig::kang}};
        assert(!hais2mianzi(h, f, r));
    }

    // 4. 1111m2222m3333m 55m 仍须能拆出 {123m x4}（去重不得丢掉这个拆解）
    {
        std::vector<hai> h = {man(1), man(1), man(1), man(1), man(2),
                              man(2), man(2), man(2), man(3), man(3),
                              man(3), man(3), man(5), man(5)};
        std::vector<decodedhais> r;
        assert(hais2mianzi(h, {}, r));
        bool found_four_seq = false;
        for (const auto& d : r) {
            if (d.mianzis.size() == 4) {
                bool all_seq = true;
                for (const auto& m : d.mianzis) {
                    if (m.is_kezi) {
                        all_seq = false;
                    }
                }
                if (all_seq) {
                    found_four_seq = true;
                }
            }
        }
        assert(found_four_seq);

        AgariContext ctx;
        ctx.hais = h;
        ctx.agari_hai = man(3);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;
        auto res = calc_agari_score(ctx);
        assert(res.valid);
        assert(has_yaku(res.yakus, YakuType::Ryanpeikou));
    }

    // 5. 场况役互斥与前置条件校验
    {
        AgariContext ctx;
        ctx.hais = {man(2), man(3), man(4), pin(3), pin(4), pin(5), sou(5),
                    sou(6), sou(7), pin(6), pin(7), pin(8), man(8), man(8)};
        ctx.agari_hai = man(2);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;

        // 互斥组合拒绝
        ctx.extra_yaku.haitei = true;
        ctx.extra_yaku.rinshan = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.houtei = true;
        ctx.extra_yaku.chankan = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.tenhou = true;
        ctx.extra_yaku.chiihou = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.tenhou = true;
        ctx.extra_yaku.riichi = true;
        assert(!calc_agari_score(ctx).valid);

        // 前置条件不满足拒绝：海底荣和、河底自摸、抢杠自摸、无杠岭上、无立直一发、子家天和、亲家地和
        ctx.extra_yaku = SituationalYaku{};
        ctx.is_tsumo = false;
        ctx.extra_yaku.haitei = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.is_tsumo = true;
        ctx.extra_yaku.houtei = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.chankan = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.rinshan = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.ippatsu = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.seat_wind = 1;
        ctx.extra_yaku.tenhou = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.seat_wind = 0;
        ctx.extra_yaku.chiihou = true;
        assert(!calc_agari_score(ctx).valid);

        ctx.extra_yaku = SituationalYaku{};
        ctx.seat_wind = 0;
        ctx.is_tsumo = false;
        ctx.extra_yaku.tenhou = true;
        assert(!calc_agari_score(ctx).valid);

        // 合法组合放行：立直 + 一发 + 抢杠（荣和），以及立直 + 一发 + 海底（自摸）
        ctx.seat_wind = 1;
        ctx.is_tsumo = false;
        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.riichi = true;
        ctx.extra_yaku.ippatsu = true;
        ctx.extra_yaku.chankan = true;
        auto r_chankan = calc_agari_score(ctx);
        assert(r_chankan.valid);
        assert(has_yaku(r_chankan.yakus, YakuType::Riichi));
        assert(has_yaku(r_chankan.yakus, YakuType::Ippatsu));
        assert(has_yaku(r_chankan.yakus, YakuType::Chankan));

        ctx.is_tsumo = true;
        ctx.extra_yaku = SituationalYaku{};
        ctx.extra_yaku.riichi = true;
        ctx.extra_yaku.ippatsu = true;
        ctx.extra_yaku.haitei = true;
        auto r_haitei = calc_agari_score(ctx);
        assert(r_haitei.valid);
        assert(has_yaku(r_haitei.yakus, YakuType::Ippatsu));
        assert(has_yaku(r_haitei.yakus, YakuType::Haitei));

        // 暗杠下立直 + 一发 + 岭上开花互斥（开杠破一发）
        AgariContext ctx_kan;
        ctx_kan.hais = {man(2), man(3), man(4), pin(4), pin(5), pin(6),
                        sou(3), sou(4), sou(5), sou(8), sou(8)};
        ctx_kan.fuuros = {{man(6), fuuro_sig::ankang}};
        ctx_kan.agari_hai = sou(8);
        ctx_kan.seat_wind = 1;
        ctx_kan.is_tsumo = true;
        ctx_kan.extra_yaku.riichi = true;
        ctx_kan.extra_yaku.ippatsu = true;
        ctx_kan.extra_yaku.rinshan = true;
        assert(!calc_agari_score(ctx_kan).valid);

        // 暗杠下不允许天和
        ctx_kan.seat_wind = 0;
        ctx_kan.extra_yaku = SituationalYaku{};
        ctx_kan.extra_yaku.tenhou = true;
        assert(!calc_agari_score(ctx_kan).valid);

        // 副露立直必须拒绝
        AgariContext ctx_open = ctx_kan;
        ctx_open.fuuros = {{man(6), fuuro_sig::pon}};
        ctx_open.extra_yaku = SituationalYaku{};
        ctx_open.extra_yaku.riichi = true;
        assert(!calc_agari_score(ctx_open).valid);
    }

    // 6. riichi + double_riichi 不得被互斥校验误伤（两立直优先，不叠加）
    {
        AgariContext ctx;
        ctx.hais = {man(2), man(3), man(4), pin(3), pin(4), pin(5), sou(5),
                    sou(6), sou(7), pin(6), pin(7), pin(8), man(9), man(9)};
        ctx.agari_hai = man(2);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;
        ctx.extra_yaku.double_riichi = true;
        ctx.extra_yaku.riichi = true;
        auto res = calc_agari_score(ctx);
        assert(res.valid);
        assert(count_yaku(res.yakus, YakuType::DoubleRiichi) == 1);
        assert(count_yaku(res.yakus, YakuType::Riichi) == 0);
    }

    // 7. 赤宝牌上限：同时受规则上限与手牌+副露实际 5m/5p/5s 持有数约束
    {
        // 手牌仅含 5p 与 5s（无 5m），最多 2 张赤宝牌
        AgariContext ctx;
        ctx.hais = {man(2), man(3), man(4), pin(3), pin(4), pin(5), sou(5),
                    sou(6), sou(7), pin(6), pin(7), pin(8), man(8), man(8)};
        ctx.agari_hai = man(2);
        ctx.seat_wind = 1;
        ctx.round_wind = 0;
        ctx.is_tsumo = true;
        ctx.akadora_count = 4;
        assert(!calc_agari_score(ctx).valid);
        ctx.akadora_count = 3;
        assert(!calc_agari_score(ctx).valid);
        ctx.akadora_count = 2;
        assert(calc_agari_score(ctx).valid);

        // 手牌同时含 5m、5p、5s，允许 3 张赤宝牌，拒绝 4 张
        ctx.hais = {man(3), man(4), man(5), pin(3), pin(4), pin(5), sou(5),
                    sou(6), sou(7), pin(6), pin(7), pin(8), man(8), man(8)};
        ctx.agari_hai = man(3);
        ctx.akadora_count = 3;
        assert(calc_agari_score(ctx).valid);
        ctx.akadora_count = 4;
        assert(!calc_agari_score(ctx).valid);

        // 手牌不含任何 5，拒绝 1 张赤宝牌
        ctx.hais = {man(1), man(2), man(3), pin(2), pin(3), pin(4), sou(6),
                    sou(7), sou(8), pin(7), pin(8), pin(9), man(9), man(9)};
        ctx.agari_hai = man(1);
        ctx.akadora_count = 1;
        assert(!calc_agari_score(ctx).valid);

        // 副露吃牌中包含 5m（345m），允许 1 张赤宝牌、拒绝 2 张
        AgariContext ctx_f;
        ctx_f.hais = {man(2), man(3), man(4), pin(2), pin(3), pin(4),
                      sou(6), sou(7), sou(8), man(8), man(8)};
        ctx_f.fuuros = {{man(3), fuuro_sig::chi}};  // 345m
        ctx_f.agari_hai = man(2);
        ctx_f.seat_wind = 1;
        ctx_f.is_tsumo = false;
        ctx_f.akadora_count = 1;
        assert(calc_agari_score(ctx_f).valid);
        ctx_f.akadora_count = 2;
        assert(!calc_agari_score(ctx_f).valid);
    }

    // 8. 宝牌/里宝牌指示牌数量上限（最多 5 张）
    {
        AgariContext ctx;
        ctx.hais = {man(2), man(3), man(4), pin(3), pin(4), pin(5), sou(5),
                    sou(6), sou(7), pin(6), pin(7), pin(8), man(8), man(8)};
        ctx.agari_hai = man(2);
        ctx.seat_wind = 1;
        ctx.is_tsumo = true;
        ctx.extra_yaku.riichi = true;
        ctx.dora_indicators = {man(1), man(1), man(1), man(1), man(1)};
        ctx.uradora_indicators = {pin(1), pin(1), pin(1), pin(1), pin(1)};
        assert(calc_agari_score(ctx).valid);

        ctx.dora_indicators.push_back(man(1));
        assert(!calc_agari_score(ctx).valid);

        ctx.dora_indicators.pop_back();
        ctx.uradora_indicators.push_back(pin(1));
        assert(!calc_agari_score(ctx).valid);
    }

    // 9. 手工构造非法 decodedhais / 非法 fuuro_sig 防御校验
    {
        decodedhais bad_sig;
        bad_sig.quetou = man(8);
        bad_sig.mianzis = {
            mianzi{man(2), false},
            mianzi{pin(3), false},
            mianzi{sou(5), false},
        };
        bad_sig.fuuros = {fuuro{pin(6), static_cast<fuuro_sig>(99)}};
        assert(calc_mianzi_fu(bad_sig, man(2), false, 1, 0) == 0);
        auto y_sig = calc_mianzi_hand_yaku(bad_sig, man(2), false, 1, 0);
        assert(y_sig.total_han == 0 && y_sig.yakuman_multiplier == 0 &&
               y_sig.yakus.empty());

        // 同牌超过 4 张（暗杠 2m + 顺子 123m = 5 张 2m）
        decodedhais bad_over4;
        bad_over4.quetou = man(8);
        bad_over4.mianzis = {
            mianzi{man(1), false},
            mianzi{pin(3), false},
            mianzi{sou(5), false},
        };
        bad_over4.fuuros = {fuuro{man(2), fuuro_sig::ankang}};
        assert(calc_mianzi_fu(bad_over4, man(1), false, 1, 0) == 0);
        auto y_over4 = calc_mianzi_hand_yaku(bad_over4, man(1), false, 1, 0);
        assert(y_over4.total_han == 0 && y_over4.yakus.empty());

        // 越界吃牌（num == 7，对应 8-9-10）
        decodedhais bad_chi;
        bad_chi.quetou = man(8);
        bad_chi.mianzis = {
            mianzi{man(2), false},
            mianzi{pin(3), false},
            mianzi{sou(5), false},
        };
        bad_chi.fuuros = {fuuro{hai{7, 0}, fuuro_sig::chi}};
        assert(calc_mianzi_fu(bad_chi, man(2), false, 1, 0) == 0);
        assert(calc_mianzi_hand_yaku(bad_chi, man(2), false, 1, 0).yakus.empty());

        // hais2mianzi 拒绝非法 fuuro_sig 与超过 4 组副露
        std::vector<decodedhais> out;
        std::vector<hai> h11 = {man(2), man(3), man(4), pin(3), pin(4), pin(5),
                                sou(5), sou(6), sou(7), man(8), man(8)};
        assert(!hais2mianzi(h11, {fuuro{pin(6), static_cast<fuuro_sig>(99)}}, out));
        std::vector<fuuro> f5(5, fuuro{man(1), fuuro_sig::pon});
        assert(!hais2mianzi({}, f5, out));
    }
}

void test_yaku_name_lookup() {
    assert(kYakuTypeCount == 45);
    for (size_t i = 0; i < kYakuTypeCount; ++i) {
        assert(yaku_name(i) == std::string(yaku_name(static_cast<YakuType>(i))));
        const std::string romaji = yaku_name_romaji(i);
        assert(!romaji.empty());
        assert(romaji ==
               std::string(yaku_name_romaji(static_cast<YakuType>(i))));
        for (char c : romaji) {
            assert(static_cast<unsigned char>(c) < 128);
        }
    }
    assert(yaku_name(kYakuTypeCount) == "未知役种");
    assert(yaku_name(static_cast<size_t>(-1)) == "未知役种");
    assert(yaku_name_romaji(kYakuTypeCount) == "Unknown");
    assert(yaku_name_romaji(static_cast<size_t>(-1)) == "Unknown");
    assert(std::string(yaku_name_romaji(static_cast<YakuType>(255))) ==
           "Unknown");

    assert(kScoreTierCount == 8);
    for (size_t i = 0; i < kScoreTierCount; ++i) {
        const std::string tier_romaji = score_tier_name_romaji(i);
        assert(!tier_romaji.empty());
        assert(tier_romaji ==
               std::string(score_tier_name_romaji(static_cast<ScoreTier>(i))));
        for (char c : tier_romaji) {
            assert(static_cast<unsigned char>(c) < 128);
        }
    }
    assert(std::string(score_tier_name_romaji(ScoreTier::Mangan)) == "Mangan");
    assert(std::string(score_tier_name_romaji(ScoreTier::KazoeYakuman)) ==
           "Kazoe Yakuman");
    assert(score_tier_name_romaji(kScoreTierCount) == "Unknown");
    assert(score_tier_name_romaji(static_cast<size_t>(-1)) == "Unknown");
    assert(std::string(score_tier_name_romaji(static_cast<ScoreTier>(255))) ==
           "Unknown");

    SituationalYaku sy{};
    assert(kSituationalYakuFields.size() == 9);
    for (const auto& f : kSituationalYakuFields) {
        assert(f.name != nullptr && f.name[0] != '\0');
        assert(!(sy.*(f.member)));
        sy.*(f.member) = true;
        assert(sy.*(f.member));
    }
    assert(sy.riichi && sy.double_riichi && sy.ippatsu && sy.haitei &&
           sy.houtei && sy.rinshan && sy.chankan && sy.tenhou && sy.chiihou);
    for (const auto& f : kSituationalYakuFields) {
        sy.*(f.member) = !(sy.*(f.member));
    }
    assert(!sy.riichi && !sy.double_riichi && !sy.ippatsu && !sy.haitei &&
           !sy.houtei && !sy.rinshan && !sy.chankan && !sy.tenhou && !sy.chiihou);
}

}  // namespace

int main() {
    test_regular_hand_yaku();
    test_yakuman_and_rules();
    test_fu_calculations();
    test_point_table();
    test_full_agari_score();
    test_api_contracts();
    test_yaku_name_lookup();
    std::cout << "ALL MAHJONG CALCULATOR TESTS PASSED!" << std::endl;
    return 0;
}
