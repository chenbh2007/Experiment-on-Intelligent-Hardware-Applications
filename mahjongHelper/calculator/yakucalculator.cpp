#include "calculator.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace agariCalculator {

namespace {

struct GroupInfo {
    hai start_hai{};
    bool is_kezi = false;
    bool is_kan = false;
    bool is_concealed = true;
};

bool group_contains_tile(const GroupInfo& g, hai target) noexcept {
    if (g.is_kezi) {
        return hai_equal(g.start_hai, target);
    }
    return g.start_hai.haiClass == target.haiClass && g.start_hai.haiClass < 3 &&
           target.num >= g.start_hai.num && target.num <= g.start_hai.num + 2;
}

bool group_has_yaochuu(const GroupInfo& g) noexcept {
    if (g.is_kezi) {
        return is_yaochuu(g.start_hai);
    }
    return g.start_hai.num == 0 || g.start_hai.num == 6;
}

void add_yakuman(std::vector<YakuEntry>& list, YakuType type, int mult) {
    list.push_back(YakuEntry{.type = type, .han = 0, .yakuman_multiplier = mult});
}

void add_yaku(HandYakuResult& res, YakuType type, int han) {
    res.yakus.push_back(
        YakuEntry{.type = type, .han = han, .yakuman_multiplier = 0});
    res.total_han += han;
}

HandYakuResult finalize_yakuman(std::vector<YakuEntry> yakumans,
                                const RuleSpec& spec) {
    HandYakuResult res;
    if (yakumans.empty()) {
        return res;
    }
    if (!spec.allow_composite_yakuman) {
        auto best_it = std::max_element(
            yakumans.begin(),
            yakumans.end(),
            [](const YakuEntry& a, const YakuEntry& b) {
                return a.yakuman_multiplier < b.yakuman_multiplier;
            });
        YakuEntry best = *best_it;
        res.yakus.push_back(best);
        res.yakuman_multiplier = best.yakuman_multiplier;
        return res;
    }
    for (const auto& y : yakumans) {
        res.yakuman_multiplier += y.yakuman_multiplier;
    }
    res.yakus = std::move(yakumans);
    return res;
}

HandYakuResult calc_mianzi_for_wait(const decodedhais& hand,
                                    hai agari_hai,
                                    bool is_tsumo,
                                    uint8_t seat_wind,
                                    uint8_t round_wind,
                                    const RuleSpec& spec,
                                    int wait_target) {
    HandYakuResult res;
    const WaitType wait_type = classify_wait(hand, agari_hai, wait_target);
    if (wait_type == WaitType::Unknown) {
        return res;
    }

    const bool menzen = is_menzen(hand.fuuros);

    std::array<GroupInfo, 4> groups{};
    size_t g_idx = 0;
    for (size_t i = 0; i < hand.mianzis.size(); ++i) {
        const auto& m = hand.mianzis[i];
        const bool broken_by_ron =
            (!is_tsumo && m.is_kezi && wait_target == static_cast<int>(i));
        groups[g_idx++] = GroupInfo{
            .start_hai = m.start_hai,
            .is_kezi = m.is_kezi,
            .is_kan = false,
            .is_concealed = !broken_by_ron,
        };
    }
    for (const auto& f : hand.fuuros) {
        groups[g_idx++] = GroupInfo{
            .start_hai = f.start_hai,
            .is_kezi = (f.sig != fuuro_sig::chi),
            .is_kan = (f.sig == fuuro_sig::kang || f.sig == fuuro_sig::ankang),
            .is_concealed = (f.sig == fuuro_sig::ankang),
        };
    }

    // 统计全部牌特征与 14 张直方图（杠牌在牌型/清一色/绿一色等统计中同构于刻子，九莲要求无副露）
    int tile_counts[34] = {0};
    bool has_suit[3] = {false, false, false};
    bool has_honor = false;
    bool has_terminal = false;
    bool all_simple = true;
    bool all_green = true;
    bool all_yaochuu_groups = is_yaochuu(hand.quetou);

    auto inspect_tile = [&](hai t, int count_mult) {
        tile_counts[hai_to_index(t)] += count_mult;
        if (t.haiClass < 3) {
            has_suit[t.haiClass] = true;
            if (is_terminal(t)) {
                has_terminal = true;
                all_simple = false;
            }
        } else {
            has_honor = true;
            all_simple = false;
        }
        if (!is_green(t)) {
            all_green = false;
        }
    };

    inspect_tile(hand.quetou, 2);
    int num_sequences = 0;
    int num_triplets = 0;
    int num_concealed_triplets = 0;
    int num_kans = 0;
    int dragon_triplets = 0;
    int wind_triplets = 0;

    for (const auto& g : groups) {
        if (!group_has_yaochuu(g)) {
            all_yaochuu_groups = false;
        }
        if (g.is_kezi) {
            ++num_triplets;
            if (g.is_concealed) {
                ++num_concealed_triplets;
            }
            if (g.is_kan) {
                ++num_kans;
            }
            inspect_tile(g.start_hai, 3);
            if (g.start_hai.haiClass == 3) {
                if (g.start_hai.num >= 4) {
                    ++dragon_triplets;
                } else {
                    ++wind_triplets;
                }
            }
        } else {
            ++num_sequences;
            for (uint8_t d = 0; d < 3; ++d) {
                inspect_tile(
                    hai{static_cast<uint8_t>(g.start_hai.num + d),
                        g.start_hai.haiClass},
                    1);
            }
        }
    }

    // ---------------- 1. 优先判断手役役满 ----------------
    std::vector<YakuEntry> yakumans;

    if (menzen) {
        int raw_concealed = 0;
        for (const auto& m : hand.mianzis) {
            if (m.is_kezi) {
                ++raw_concealed;
            }
        }
        for (const auto& f : hand.fuuros) {
            if (f.sig == fuuro_sig::ankang) {
                ++raw_concealed;
            }
        }
        if (raw_concealed == 4) {
            if (wait_type == WaitType::Tanki) {
                add_yakuman(yakumans,
                            YakuType::SuuankouTanki,
                            spec.allow_double_yakuman ? 2 : 1);
            } else if (is_tsumo) {
                add_yakuman(yakumans, YakuType::Suuankou, 1);
            }
        }
    }

    if (dragon_triplets == 3) {
        add_yakuman(yakumans, YakuType::Daisangen, 1);
    }

    if (wind_triplets == 4) {
        add_yakuman(
            yakumans, YakuType::Daisuushii, spec.allow_double_yakuman ? 2 : 1);
    } else if (wind_triplets == 3 && hand.quetou.haiClass == 3 &&
               hand.quetou.num < 4) {
        add_yakuman(yakumans, YakuType::Shousuushii, 1);
    }

    const int suit_cnt =
        (has_suit[0] ? 1 : 0) + (has_suit[1] ? 1 : 0) + (has_suit[2] ? 1 : 0);

    if (suit_cnt == 0 && has_honor) {
        add_yakuman(yakumans, YakuType::Tsuuiisou, 1);
    }

    if (num_sequences == 0 && !has_honor && all_yaochuu_groups) {
        add_yakuman(yakumans, YakuType::Chinroutou, 1);
    }

    if (all_green) {
        add_yakuman(yakumans, YakuType::Ryuuiisou, 1);
    }

    if (num_kans == 4) {
        add_yakuman(yakumans, YakuType::Suukantsu, 1);
    }

    if (hand.fuuros.empty() && suit_cnt == 1 && !has_honor) {
        uint8_t c = has_suit[0] ? 0 : (has_suit[1] ? 1 : 2);
        static constexpr int kChuurenReq[9] = {3, 1, 1, 1, 1, 1, 1, 1, 3};
        bool ok = true;
        int extra_rank = -1;
        for (int k = 0; k < 9; ++k) {
            const int cnt = tile_counts[c * 9 + k];
            if (cnt < kChuurenReq[k]) {
                ok = false;
                break;
            }
            if (cnt == kChuurenReq[k] + 1) {
                extra_rank = k;
            }
        }
        if (ok) {
            if (agari_hai.haiClass == c && agari_hai.num == extra_rank) {
                add_yakuman(yakumans,
                            YakuType::JunseiChuurenPoutou,
                            spec.allow_double_yakuman ? 2 : 1);
            } else {
                add_yakuman(yakumans, YakuType::ChuurenPoutou, 1);
            }
        }
    }

    if (!yakumans.empty()) {
        return finalize_yakuman(std::move(yakumans), spec);
    }

    // ---------------- 2. 常规手役（按规则互斥与食下番） ----------------

    // 断幺九
    if (all_simple && (menzen || spec.allow_kuitan)) {
        add_yaku(res, YakuType::Tanyao, 1);
    }

    // 平和（要求零副露、无暗杠、4 顺子、非役牌雀头、两面听）
    if (is_pinfu(hand, seat_wind, round_wind, wait_type)) {
        add_yaku(res, YakuType::Pinfu, 1);
        res.is_pinfu = true;
    }

    // 一杯口 / 二杯口（门清限定，互斥）
    if (menzen && num_sequences >= 2) {
        int seq_freq[27] = {0};
        for (const auto& g : groups) {
            if (!g.is_kezi) {
                seq_freq[hai_to_index(g.start_hai)]++;
            }
        }
        int pair_seqs = 0;
        for (int idx = 0; idx < 27; ++idx) {
            pair_seqs += seq_freq[idx] / 2;
        }
        if (pair_seqs == 2) {
            add_yaku(res, YakuType::Ryanpeikou, 3);
        } else if (pair_seqs == 1) {
            add_yaku(res, YakuType::Iipeikou, 1);
        }
    }

    // 役牌（三元牌 / 自风 / 场风）
    for (const auto& g : groups) {
        if (!g.is_kezi || g.start_hai.haiClass != 3) {
            continue;
        }
        const uint8_t n = g.start_hai.num;
        if (n == 4) {
            add_yaku(res, YakuType::YakuhaiHaku, 1);
        } else if (n == 5) {
            add_yaku(res, YakuType::YakuhaiHatsu, 1);
        } else if (n == 6) {
            add_yaku(res, YakuType::YakuhaiChun, 1);
        } else {
            if (n == seat_wind) {
                add_yaku(res, YakuType::YakuhaiSeatWind, 1);
            }
            if (n == round_wind) {
                add_yaku(res, YakuType::YakuhaiRoundWind, 1);
            }
        }
    }

    // 三色同顺 & 一气通贯（共用一次顺子位图扫描）
    if (num_sequences >= 3) {
        bool has_seq[3][7] = {};
        for (const auto& g : groups) {
            if (!g.is_kezi && g.start_hai.haiClass < 3 && g.start_hai.num < 7) {
                has_seq[g.start_hai.haiClass][g.start_hai.num] = true;
            }
        }
        for (int n = 0; n < 7; ++n) {
            if (has_seq[0][n] && has_seq[1][n] && has_seq[2][n]) {
                add_yaku(res, YakuType::SanshokuDoujun, menzen ? 2 : 1);
                break;
            }
        }
        for (int c = 0; c < 3; ++c) {
            if (has_seq[c][0] && has_seq[c][3] && has_seq[c][6]) {
                add_yaku(res, YakuType::Ittsuu, menzen ? 2 : 1);
                break;
            }
        }
    }

    // 对对和 / 三暗刻 / 三杠子 / 三色同刻 / 小三元
    if (num_triplets == 4) {
        add_yaku(res, YakuType::Toitoihou, 2);
    }
    if (num_concealed_triplets == 3) {
        add_yaku(res, YakuType::Sanankou, 2);
    }
    if (num_kans == 3) {
        add_yaku(res, YakuType::Sankantsu, 2);
    }
    if (num_triplets >= 3) {
        bool has_trip[3][9] = {};
        for (const auto& g : groups) {
            if (g.is_kezi && g.start_hai.haiClass < 3) {
                has_trip[g.start_hai.haiClass][g.start_hai.num] = true;
            }
        }
        for (int n = 0; n < 9; ++n) {
            if (has_trip[0][n] && has_trip[1][n] && has_trip[2][n]) {
                add_yaku(res, YakuType::SanshokuDoukou, 2);
                break;
            }
        }
    }
    if (dragon_triplets == 2 && hand.quetou.haiClass == 3 &&
        hand.quetou.num >= 4) {
        add_yaku(res, YakuType::Shousangen, 2);
    }

    // 全幺九系：混老头 / 纯全带幺九 / 混全带幺九（互不重复）
    if (all_yaochuu_groups) {
        if (num_sequences == 0) {
            if (has_honor && has_terminal) {
                add_yaku(res, YakuType::Honroutou, 2);
            }
        } else if (!has_honor) {
            add_yaku(res, YakuType::Junchan, menzen ? 3 : 2);
        } else {
            add_yaku(res, YakuType::Chanta, menzen ? 2 : 1);
        }
    }

    // 清一色 / 混一色（互斥）
    if (suit_cnt == 1) {
        if (!has_honor) {
            add_yaku(res, YakuType::Chinitsu, menzen ? 6 : 5);
        } else {
            add_yaku(res, YakuType::Honitsu, menzen ? 3 : 2);
        }
    }

    return res;
}

}  // namespace

const char* yaku_name(YakuType type) noexcept {
    switch (type) {
        case YakuType::MenzenTsumo: return "门前清自摸和";
        case YakuType::Tanyao: return "断幺九";
        case YakuType::Pinfu: return "平和";
        case YakuType::Iipeikou: return "一杯口";
        case YakuType::YakuhaiSeatWind: return "役牌·自风";
        case YakuType::YakuhaiRoundWind: return "役牌·场风";
        case YakuType::YakuhaiHaku: return "役牌·白";
        case YakuType::YakuhaiHatsu: return "役牌·发";
        case YakuType::YakuhaiChun: return "役牌·中";
        case YakuType::Riichi: return "立直";
        case YakuType::Ippatsu: return "一发";
        case YakuType::Haitei: return "海底捞月";
        case YakuType::Houtei: return "河底捞鱼";
        case YakuType::Rinshan: return "岭上开花";
        case YakuType::Chankan: return "枪杠";
        case YakuType::DoubleRiichi: return "两立直";
        case YakuType::Chiitoitsu: return "七对子";
        case YakuType::Toitoihou: return "对对和";
        case YakuType::Sanankou: return "三暗刻";
        case YakuType::Sankantsu: return "三杠子";
        case YakuType::SanshokuDoukou: return "三色同刻";
        case YakuType::Honroutou: return "混老头";
        case YakuType::Shousangen: return "小三元";
        case YakuType::SanshokuDoujun: return "三色同顺";
        case YakuType::Ittsuu: return "一气通贯";
        case YakuType::Chanta: return "混全带幺九";
        case YakuType::Honitsu: return "混一色";
        case YakuType::Junchan: return "纯全带幺九";
        case YakuType::Ryanpeikou: return "二杯口";
        case YakuType::Chinitsu: return "清一色";
        case YakuType::Tenhou: return "天和";
        case YakuType::Chiihou: return "地和";
        case YakuType::KokushiMusou: return "国士无双";
        case YakuType::KokushiMusou13: return "国士无双十三面";
        case YakuType::Suuankou: return "四暗刻";
        case YakuType::SuuankouTanki: return "四暗刻单骑";
        case YakuType::Daisangen: return "大三元";
        case YakuType::Shousuushii: return "小四喜";
        case YakuType::Daisuushii: return "大四喜";
        case YakuType::Tsuuiisou: return "字一色";
        case YakuType::Chinroutou: return "清老头";
        case YakuType::Ryuuiisou: return "绿一色";
        case YakuType::Suukantsu: return "四杠子";
        case YakuType::ChuurenPoutou: return "九莲宝灯";
        case YakuType::JunseiChuurenPoutou: return "纯正九莲宝灯";
    }
    return "未知役种";
}

WaitTargetList collect_wait_targets(const decodedhais& hand,
                                    hai agari_hai) noexcept {
    WaitTargetList targets;
    if (!is_valid_hai(agari_hai) || !is_valid_hai(hand.quetou)) {
        return targets;
    }
    if (hai_equal(hand.quetou, agari_hai)) {
        targets.data[targets.count++] = -1;
    }
    const size_t limit = std::min<size_t>(hand.mianzis.size(), 4);
    for (size_t i = 0; i < limit; ++i) {
        const auto& m = hand.mianzis[i];
        GroupInfo g{.start_hai = m.start_hai,
                    .is_kezi = m.is_kezi,
                    .is_kan = false,
                    .is_concealed = true};
        if (group_contains_tile(g, agari_hai)) {
            targets.data[targets.count++] = static_cast<int>(i);
        }
    }
    return targets;
}

std::vector<int> enumerate_wait_targets(const decodedhais& hand, hai agari_hai) {
    const WaitTargetList list = collect_wait_targets(hand, agari_hai);
    return std::vector<int>(list.begin(), list.end());
}

WaitType classify_wait(const decodedhais& hand,
                       hai agari_hai,
                       int wait_target) {
    if (!is_valid_hai(agari_hai)) {
        return WaitType::Unknown;
    }
    if (wait_target == -1) {
        return hai_equal(hand.quetou, agari_hai) ? WaitType::Tanki
                                                 : WaitType::Unknown;
    }
    if (wait_target < 0 ||
        static_cast<size_t>(wait_target) >= hand.mianzis.size()) {
        return WaitType::Unknown;
    }
    const auto& m = hand.mianzis[wait_target];
    if (m.is_kezi) {
        return hai_equal(m.start_hai, agari_hai) ? WaitType::Shanpon
                                                 : WaitType::Unknown;
    }
    if (m.start_hai.haiClass >= 3 || m.start_hai.num > 6 ||
        agari_hai.haiClass != m.start_hai.haiClass ||
        agari_hai.num < m.start_hai.num ||
        agari_hai.num > m.start_hai.num + 2) {
        return WaitType::Unknown;
    }
    if (agari_hai.num == m.start_hai.num + 1) {
        return WaitType::Kanchan;
    }
    if ((m.start_hai.num == 0 && agari_hai.num == 2) ||
        (m.start_hai.num == 6 && agari_hai.num == 6)) {
        return WaitType::Penchan;
    }
    return WaitType::Ryanmen;
}

HandYakuResult calc_mianzi_hand_yaku(const decodedhais& hand,
                                     hai agari_hai,
                                     bool is_tsumo,
                                     uint8_t seat_wind,
                                     uint8_t round_wind,
                                     RuleConfig rule,
                                     int wait_target) {
    if (!is_valid_decoded_hand(hand, seat_wind, round_wind) ||
        !is_valid_hai(agari_hai)) {
        return {};
    }
    const RuleSpec spec = get_rule_spec(rule);

    if (wait_target != -2) {
        return calc_mianzi_for_wait(
            hand, agari_hai, is_tsumo, seat_wind, round_wind, spec, wait_target);
    }

    const WaitTargetList targets = collect_wait_targets(hand, agari_hai);
    if (targets.empty()) {
        return {};
    }

    HandYakuResult best;
    bool has_best = false;
    for (int wt : targets) {
        HandYakuResult cand = calc_mianzi_for_wait(
            hand, agari_hai, is_tsumo, seat_wind, round_wind, spec, wt);
        auto better = [&](const HandYakuResult& a, const HandYakuResult& b) {
            if (a.yakuman_multiplier != b.yakuman_multiplier) {
                return a.yakuman_multiplier > b.yakuman_multiplier;
            }
            if (a.total_han != b.total_han) {
                return a.total_han > b.total_han;
            }
            return a.is_pinfu && !b.is_pinfu;
        };
        if (!has_best || better(cand, best)) {
            best = std::move(cand);
            has_best = true;
        }
    }
    return best;
}

HandYakuResult calc_qidui_hand_yaku(const std::vector<hai>& hais,
                                    RuleConfig rule) {
    (void)rule;
    HandYakuResult res;
    if (!validateqidui(hais)) {
        return res;
    }

    bool has_suit[3] = {false, false, false};
    bool has_honor = false;
    bool all_yaochuu = true;
    bool all_simple = true;
    for (const auto& t : hais) {
        if (t.haiClass < 3) {
            has_suit[t.haiClass] = true;
            if (is_terminal(t)) {
                all_simple = false;
            } else {
                all_yaochuu = false;
            }
        } else {
            has_honor = true;
            all_simple = false;
        }
    }

    const int suit_cnt =
        (has_suit[0] ? 1 : 0) + (has_suit[1] ? 1 : 0) + (has_suit[2] ? 1 : 0);

    if (suit_cnt == 0 && has_honor) {
        // 七对子形态字一色（亦称大七星；按规则手册作为字一色役满，常规七对子不计）
        res.yakus.push_back(YakuEntry{
            .type = YakuType::Tsuuiisou, .han = 0, .yakuman_multiplier = 1});
        res.yakuman_multiplier = 1;
        return res;
    }

    add_yaku(res, YakuType::Chiitoitsu, 2);
    if (all_simple) {
        add_yaku(res, YakuType::Tanyao, 1);
    }
    if (all_yaochuu) {
        add_yaku(res, YakuType::Honroutou, 2);
    }
    if (suit_cnt == 1) {
        if (!has_honor) {
            add_yaku(res, YakuType::Chinitsu, 6);
        } else {
            add_yaku(res, YakuType::Honitsu, 3);
        }
    }
    return res;
}

HandYakuResult calc_kokushi_hand_yaku(const std::vector<hai>& hais,
                                      hai agari_hai,
                                      RuleConfig rule) {
    HandYakuResult res;
    if (!is_valid_hai(agari_hai) || !validatekokushi(hais)) {
        return res;
    }
    int counts[34] = {0};
    for (const auto& t : hais) {
        counts[hai_to_index(t)]++;
    }
    const int idx = hai_to_index(agari_hai);
    if (counts[idx] == 0) {
        return res;
    }
    const RuleSpec spec = get_rule_spec(rule);
    if (counts[idx] == 2) {
        const int mult = spec.allow_double_yakuman ? 2 : 1;
        res.yakus.push_back(YakuEntry{
            .type = YakuType::KokushiMusou13,
            .han = 0,
            .yakuman_multiplier = mult});
        res.yakuman_multiplier = mult;
    } else {
        res.yakus.push_back(YakuEntry{
            .type = YakuType::KokushiMusou, .han = 0, .yakuman_multiplier = 1});
        res.yakuman_multiplier = 1;
    }
    return res;
}

}  // namespace agariCalculator
