#include "calculator.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace agariCalculator {

namespace {

constexpr std::array<int, 11> kStandardFu = {
    20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110};

struct ScoreCell {
    bool valid = false;
    ScoreTier tier = ScoreTier::Invalid;
    int basic_points = 0;
    int ron_pay = 0;
    int tsumo_oya_pay = 0;
    int tsumo_ko_pay = 0;
    int total_gain = 0;
};

constexpr int ceil100(int value) noexcept {
    if (value <= 0) {
        return 0;
    }
    return ((value + 99) / 100) * 100;
}

constexpr ScoreCell make_cell_from_basic(ScoreTier tier,
                                         int basic_points,
                                         bool is_oya,
                                         bool is_tsumo) noexcept {
    ScoreCell cell;
    cell.valid = true;
    cell.tier = tier;
    cell.basic_points = basic_points;
    if (!is_tsumo) {
        cell.ron_pay =
            is_oya ? ceil100(basic_points * 6) : ceil100(basic_points * 4);
        cell.total_gain = cell.ron_pay;
    } else if (is_oya) {
        cell.tsumo_ko_pay = ceil100(basic_points * 2);
        cell.total_gain = cell.tsumo_ko_pay * 3;
    } else {
        cell.tsumo_oya_pay = ceil100(basic_points * 2);
        cell.tsumo_ko_pay = ceil100(basic_points);
        cell.total_gain = cell.tsumo_oya_pay + cell.tsumo_ko_pay * 2;
    }
    return cell;
}

constexpr ScoreCell compute_normal_cell(bool kiriage_mangan,
                                        int han,
                                        int fu,
                                        bool is_oya,
                                        bool is_tsumo) noexcept {
    if (han < 1 || han > 4 || fu < 20) {
        return {};
    }
    if (fu == 20 && (!is_tsumo || han == 1)) {
        return {};
    }
    if (fu == 25 && (han == 1 || (han == 2 && is_tsumo))) {
        return {};
    }
    // 1 番 250 符即达 250 * 8 = 2000 基本点（满贯），先截断防止大符数乘法溢出
    if (fu >= 250) {
        return make_cell_from_basic(ScoreTier::Mangan, 2000, is_oya, is_tsumo);
    }

    const int raw_basic = fu * (1 << (han + 2));
    if (raw_basic >= 2000) {
        return make_cell_from_basic(ScoreTier::Mangan, 2000, is_oya, is_tsumo);
    }
    if (kiriage_mangan &&
        ((han == 4 && fu == 30) || (han == 3 && fu == 60))) {
        return make_cell_from_basic(ScoreTier::Mangan, 2000, is_oya, is_tsumo);
    }
    return make_cell_from_basic(ScoreTier::Normal, raw_basic, is_oya, is_tsumo);
}

// 1~4 番常规点数表仅取决于是否启用切上满贯（0=关闭, 1=开启），天然兼容后续任意新 RuleConfig
using KiriageScoreTable = std::array<
    std::array<std::array<std::array<std::array<ScoreCell, 2>, 2>, 11>, 4>,
    2>;

constexpr KiriageScoreTable build_score_table() noexcept {
    KiriageScoreTable table{};
    for (size_t k = 0; k < 2; ++k) {
        const bool kiriage = (k == 1);
        for (size_t h_idx = 0; h_idx < 4; ++h_idx) {
            const int han = static_cast<int>(h_idx) + 1;
            for (size_t f_idx = 0; f_idx < kStandardFu.size(); ++f_idx) {
                const int fu = kStandardFu[f_idx];
                for (size_t oya = 0; oya < 2; ++oya) {
                    for (size_t tsumo = 0; tsumo < 2; ++tsumo) {
                        table[k][h_idx][f_idx][oya][tsumo] =
                            compute_normal_cell(kiriage,
                                                han,
                                                fu,
                                                oya == 1,
                                                tsumo == 1);
                    }
                }
            }
        }
    }
    return table;
}

constexpr KiriageScoreTable kScoreTable = build_score_table();

int find_fu_index(int fu) noexcept {
    for (size_t i = 0; i < kStandardFu.size(); ++i) {
        if (kStandardFu[i] == fu) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::string build_score_label(const PointResult& p,
                              int honba,
                              int riichi_sticks) {
    if (!p.valid) {
        return "无效番符组合";
    }
    std::string prefix;
    if (p.is_oya) {
        prefix += "亲家";
    }
    switch (p.tier) {
        case ScoreTier::Yakuman:
            if (p.yakuman_multiplier == 1) {
                prefix += "役满";
            } else if (p.yakuman_multiplier == 2) {
                prefix += "双倍役满";
            } else if (p.yakuman_multiplier == 3) {
                prefix += "三倍役满";
            } else {
                prefix += std::to_string(p.yakuman_multiplier) + "倍役满";
            }
            break;
        case ScoreTier::KazoeYakuman:
            prefix += "累计役满";
            break;
        case ScoreTier::Sanbaiman:
            prefix += "三倍满";
            break;
        case ScoreTier::Baiman:
            prefix += "倍满";
            break;
        case ScoreTier::Haneman:
            prefix += "跳满";
            break;
        case ScoreTier::Mangan:
            prefix += "满贯";
            break;
        case ScoreTier::Normal:
            prefix += std::to_string(p.fu) + "符" + std::to_string(p.han) + "番";
            break;
        case ScoreTier::Invalid:
            return "无效番符组合";
    }

    std::string pay;
    if (!p.is_tsumo) {
        pay = std::to_string(p.ron_pay);
    } else if (p.is_oya) {
        pay = std::to_string(p.tsumo_ko_pay) + " ALL";
    } else {
        pay = std::to_string(p.tsumo_ko_pay) + "/" +
              std::to_string(p.tsumo_oya_pay);
    }

    std::string result = prefix + " " + pay;
    if (honba > 0 || riichi_sticks > 0) {
        result += " (";
        bool need_space = false;
        if (honba > 0) {
            result += "+" + std::to_string(honba) + "本场";
            need_space = true;
        }
        if (riichi_sticks > 0) {
            if (need_space) {
                result += " ";
            }
            result += "+" + std::to_string(riichi_sticks) + "供托";
        }
        result += ")";
    }
    return result;
}

PointResult lookup_points_impl(int han,
                               int fu,
                               bool is_oya,
                               bool is_tsumo,
                               RuleConfig rule,
                               int yakuman_multiplier,
                               int honba,
                               int riichi_sticks,
                               bool with_label) {
    PointResult out;
    out.is_oya = is_oya;
    out.is_tsumo = is_tsumo;
    out.han = han;
    out.fu = fu;
    out.yakuman_multiplier = yakuman_multiplier;

    if (honba < 0 || honba > 10000 || riichi_sticks < 0 ||
        riichi_sticks > 10000 || yakuman_multiplier < 0 ||
        yakuman_multiplier > 100 || (yakuman_multiplier == 0 && fu < 0)) {
        if (with_label) {
            out.label = build_score_label(out, 0, 0);
        }
        return out;
    }

    const RuleSpec spec = get_rule_spec(rule);
    ScoreCell cell;

    if (yakuman_multiplier > 0) {
        cell = make_cell_from_basic(ScoreTier::Yakuman,
                                    8000 * yakuman_multiplier,
                                    is_oya,
                                    is_tsumo);
        out.han = 0;
        out.fu = 0;
    } else if (han <= 0) {
        if (with_label) {
            out.label = build_score_label(out, 0, 0);
        }
        return out;
    } else if (han >= 13 && spec.allow_kazoe_yakuman) {
        cell = make_cell_from_basic(
            ScoreTier::KazoeYakuman, 8000, is_oya, is_tsumo);
    } else if (han >= 11) {
        cell = make_cell_from_basic(
            ScoreTier::Sanbaiman, 6000, is_oya, is_tsumo);
    } else if (han >= 8) {
        cell = make_cell_from_basic(ScoreTier::Baiman, 4000, is_oya, is_tsumo);
    } else if (han >= 6) {
        cell =
            make_cell_from_basic(ScoreTier::Haneman, 3000, is_oya, is_tsumo);
    } else if (han == 5) {
        cell = make_cell_from_basic(ScoreTier::Mangan, 2000, is_oya, is_tsumo);
    } else {
        const size_t kiriage_idx = spec.kiriage_mangan ? 1u : 0u;
        const int f_idx = find_fu_index(fu);
        if (f_idx >= 0) {
            cell = kScoreTable[kiriage_idx][static_cast<size_t>(han - 1)]
                              [static_cast<size_t>(f_idx)][is_oya ? 1u : 0u]
                              [is_tsumo ? 1u : 0u];
        } else if (fu > 20) {
            const int rounded_fu =
                (fu <= 1000000) ? ((fu + 9) / 10) * 10 : fu;
            out.fu = rounded_fu;
            cell = compute_normal_cell(
                spec.kiriage_mangan, han, rounded_fu, is_oya, is_tsumo);
        }
    }

    if (!cell.valid) {
        if (with_label) {
            out.label = build_score_label(out, 0, 0);
        }
        return out;
    }

    out.valid = true;
    out.tier = cell.tier;
    out.basic_points = cell.basic_points;
    out.ron_pay = cell.ron_pay;
    out.tsumo_oya_pay = cell.tsumo_oya_pay;
    out.tsumo_ko_pay = cell.tsumo_ko_pay;
    out.total_gain = cell.total_gain;

    if (honba > 0) {
        if (!is_tsumo) {
            out.ron_pay += 300 * honba;
            out.total_gain += 300 * honba;
        } else {
            if (!is_oya) {
                out.tsumo_oya_pay += 100 * honba;
            }
            out.tsumo_ko_pay += 100 * honba;
            out.total_gain += 300 * honba;
        }
    }
    if (riichi_sticks > 0) {
        out.total_gain += 1000 * riichi_sticks;
    }

    if (with_label) {
        out.label = build_score_label(out, honba, riichi_sticks);
    }
    return out;
}

int count_dora_matches(const std::array<int, 34>& tile_counts,
                       const std::vector<hai>& indicators) noexcept {
    int total = 0;
    for (const auto& ind : indicators) {
        const hai dora_tile = indicator_to_dora(ind);
        if (is_valid_hai(dora_tile)) {
            total += tile_counts[static_cast<size_t>(hai_to_index(dora_tile))];
        }
    }
    return total;
}

bool validate_situational_yaku(const SituationalYaku& s,
                               bool is_tsumo,
                               bool is_oya,
                               bool menzen,
                               bool no_fuuros,
                               bool has_kan,
                               std::string& error_reason) {
    if (s.haitei && s.rinshan) {
        error_reason = "haitei and rinshan are mutually exclusive";
        return false;
    }
    if (s.houtei && s.chankan) {
        error_reason = "houtei and chankan are mutually exclusive";
        return false;
    }
    if (s.ippatsu && s.rinshan) {
        error_reason = "ippatsu and rinshan are mutually exclusive";
        return false;
    }
    if (s.tenhou && s.chiihou) {
        error_reason = "tenhou and chiihou are mutually exclusive";
        return false;
    }
    const bool first_turn = s.tenhou || s.chiihou;
    if (first_turn && (s.riichi || s.double_riichi || s.ippatsu)) {
        error_reason = "tenhou/chiihou cannot coexist with riichi";
        return false;
    }
    if (first_turn && (s.haitei || s.rinshan || s.houtei || s.chankan)) {
        error_reason =
            "tenhou/chiihou cannot coexist with haitei/houtei/rinshan/chankan";
        return false;
    }
    if (s.tenhou && (!is_oya || !is_tsumo || !no_fuuros)) {
        error_reason = "tenhou requires dealer, tsumo, and no fuuros";
        return false;
    }
    if (s.chiihou && (is_oya || !is_tsumo || !no_fuuros)) {
        error_reason = "chiihou requires non-dealer, tsumo, and no fuuros";
        return false;
    }
    if ((s.riichi || s.double_riichi) && !menzen) {
        error_reason = "riichi requires menzen hand";
        return false;
    }
    if (s.ippatsu && !(s.riichi || s.double_riichi)) {
        error_reason = "ippatsu requires riichi or double_riichi";
        return false;
    }
    if ((s.haitei || s.rinshan) && !is_tsumo) {
        error_reason = "haitei/rinshan require tsumo";
        return false;
    }
    if ((s.houtei || s.chankan) && is_tsumo) {
        error_reason = "houtei/chankan require ron";
        return false;
    }
    if (s.rinshan && !has_kan) {
        error_reason = "rinshan requires at least one kan";
        return false;
    }
    return true;
}

struct ValidatedContext {
    std::array<int, 34> total_counts{};
    bool is_oya = false;
    bool menzen = true;
    bool has_kan = false;
};

bool validate_context_inputs(const AgariContext& ctx,
                             const RuleSpec& spec,
                             ValidatedContext& out,
                             std::string& error_reason) {
    if (ctx.seat_wind >= 4 || ctx.round_wind >= 4) {
        error_reason = "invalid wind";
        return false;
    }
    if (ctx.honba < 0 || ctx.honba > 10000 || ctx.riichi_sticks < 0 ||
        ctx.riichi_sticks > 10000) {
        error_reason = "invalid honba/riichi_sticks";
        return false;
    }
    if (ctx.dora_indicators.size() > 5 || ctx.uradora_indicators.size() > 5) {
        error_reason = "too many dora/uradora indicators";
        return false;
    }
    if (!is_valid_hai(ctx.agari_hai)) {
        error_reason = "invalid agari_hai";
        return false;
    }
    if (ctx.fuuros.size() > 4 || ctx.hais.size() + ctx.fuuros.size() * 3 != 14) {
        error_reason = "invalid tile count";
        return false;
    }

    out.total_counts.fill(0);
    out.is_oya = (ctx.seat_wind == 0);
    out.menzen = true;
    out.has_kan = false;

    bool has_agari = false;
    for (const auto& t : ctx.hais) {
        if (!is_valid_hai(t)) {
            error_reason = "invalid hai in hand";
            return false;
        }
        out.total_counts[static_cast<size_t>(hai_to_index(t))]++;
        if (hai_equal(t, ctx.agari_hai)) {
            has_agari = true;
        }
    }
    if (!has_agari) {
        error_reason = "agari_hai not present in hais";
        return false;
    }

    for (const auto& f : ctx.fuuros) {
        if (!is_valid_fuuro_sig(f.sig) || !is_valid_hai(f.start_hai)) {
            error_reason = "invalid hai or sig in fuuro";
            return false;
        }
        if (f.sig != fuuro_sig::ankang) {
            out.menzen = false;
        }
        if (f.sig == fuuro_sig::kang || f.sig == fuuro_sig::ankang) {
            out.has_kan = true;
        }
        if (f.sig == fuuro_sig::chi) {
            if (f.start_hai.haiClass >= 3 || f.start_hai.num > 6) {
                error_reason = "invalid chi fuuro";
                return false;
            }
            for (uint8_t d = 0; d < 3; ++d) {
                out.total_counts[static_cast<size_t>(hai_to_index(
                    hai{static_cast<uint8_t>(f.start_hai.num + d),
                        f.start_hai.haiClass}))]++;
            }
        } else if (f.sig == fuuro_sig::pon) {
            out.total_counts[static_cast<size_t>(hai_to_index(f.start_hai))] += 3;
        } else {
            out.total_counts[static_cast<size_t>(hai_to_index(f.start_hai))] += 4;
        }
    }

    for (int cnt : out.total_counts) {
        if (cnt > 4) {
            error_reason = "more than 4 identical tiles";
            return false;
        }
    }

    // 按规则各花色赤5上限与手牌+副露实际持有的 5m/5p/5s 张数校验 akadora_count
    const int max_akadora =
        std::min(out.total_counts[static_cast<size_t>(hai_to_index(hai{4, 0}))],
                 static_cast<int>(spec.max_red_fives[0])) +
        std::min(out.total_counts[static_cast<size_t>(hai_to_index(hai{4, 1}))],
                 static_cast<int>(spec.max_red_fives[1])) +
        std::min(out.total_counts[static_cast<size_t>(hai_to_index(hai{4, 2}))],
                 static_cast<int>(spec.max_red_fives[2]));
    if (ctx.akadora_count < 0 || ctx.akadora_count > max_akadora) {
        error_reason = "akadora_count exceeds available red fives in hand";
        return false;
    }

    for (const auto& ind : ctx.dora_indicators) {
        if (!is_valid_hai(ind)) {
            error_reason = "invalid dora indicator";
            return false;
        }
    }
    for (const auto& ind : ctx.uradora_indicators) {
        if (!is_valid_hai(ind)) {
            error_reason = "invalid uradora indicator";
            return false;
        }
    }

    if (!validate_situational_yaku(ctx.extra_yaku,
                                   ctx.is_tsumo,
                                   out.is_oya,
                                   out.menzen,
                                   ctx.fuuros.empty(),
                                   out.has_kan,
                                   error_reason)) {
        return false;
    }
    return true;
}

}  // namespace

PointResult lookup_points(int han,
                          int fu,
                          bool is_oya,
                          bool is_tsumo,
                          RuleConfig rule,
                          int yakuman_multiplier,
                          int honba,
                          int riichi_sticks) {
    return lookup_points_impl(han,
                              fu,
                              is_oya,
                              is_tsumo,
                              rule,
                              yakuman_multiplier,
                              honba,
                              riichi_sticks,
                              /*with_label=*/true);
}

AgariScoreResult calc_agari_score(const AgariContext& ctx) {
    AgariScoreResult best;
    const RuleSpec spec = get_rule_spec(ctx.rule);
    ValidatedContext vctx;
    if (!validate_context_inputs(ctx, spec, vctx, best.error_reason)) {
        return best;
    }

    const bool is_oya = vctx.is_oya;
    const bool menzen = vctx.menzen;
    const bool has_kan = vctx.has_kan;
    const bool has_riichi =
        menzen && (ctx.extra_yaku.riichi || ctx.extra_yaku.double_riichi);
    const int dora = count_dora_matches(vctx.total_counts, ctx.dora_indicators);
    const int uradora =
        has_riichi ? count_dora_matches(vctx.total_counts, ctx.uradora_indicators)
                   : 0;
    const int akadora = ctx.akadora_count;

    bool has_structural_agari = false;
    bool has_best = false;

    auto better_result = [](const AgariScoreResult& a,
                            const AgariScoreResult& b) {
        if (a.points.total_gain != b.points.total_gain) {
            return a.points.total_gain > b.points.total_gain;
        }
        if (a.yakuman_multiplier != b.yakuman_multiplier) {
            return a.yakuman_multiplier > b.yakuman_multiplier;
        }
        if (a.han != b.han) {
            return a.han > b.han;
        }
        return a.fu > b.fu;
    };

    auto evaluate_candidate = [&](HandYakuResult hand_yaku, int fu) {
        has_structural_agari = true;

        // 场况/偶然役满（天和 / 地和）
        std::vector<YakuEntry> sit_yakumans;
        if (menzen && ctx.fuuros.empty() && ctx.is_tsumo) {
            if (is_oya && ctx.extra_yaku.tenhou) {
                sit_yakumans.push_back(YakuEntry{
                    .type = YakuType::Tenhou, .han = 0, .yakuman_multiplier = 1});
            } else if (!is_oya && ctx.extra_yaku.chiihou) {
                sit_yakumans.push_back(YakuEntry{
                    .type = YakuType::Chiihou, .han = 0, .yakuman_multiplier = 1});
            }
        }

        if (hand_yaku.yakuman_multiplier > 0 || !sit_yakumans.empty()) {
            std::vector<YakuEntry> combined;
            combined.reserve(hand_yaku.yakus.size() + sit_yakumans.size());
            if (hand_yaku.yakuman_multiplier > 0) {
                combined.insert(combined.end(),
                                hand_yaku.yakus.begin(),
                                hand_yaku.yakus.end());
            }
            combined.insert(
                combined.end(), sit_yakumans.begin(), sit_yakumans.end());

            int total_mult = 0;
            if (!spec.allow_composite_yakuman) {
                auto max_it = std::max_element(
                    combined.begin(),
                    combined.end(),
                    [](const YakuEntry& a, const YakuEntry& b) {
                        return a.yakuman_multiplier < b.yakuman_multiplier;
                    });
                YakuEntry best_ym = *max_it;
                combined.clear();
                combined.push_back(best_ym);
                total_mult = best_ym.yakuman_multiplier;
            } else {
                for (const auto& y : combined) {
                    total_mult += y.yakuman_multiplier;
                }
            }

            PointResult pts = lookup_points_impl(0,
                                                 0,
                                                 is_oya,
                                                 ctx.is_tsumo,
                                                 ctx.rule,
                                                 total_mult,
                                                 ctx.honba,
                                                 ctx.riichi_sticks,
                                                 /*with_label=*/false);
            if (!pts.valid) {
                return;
            }
            AgariScoreResult cand;
            cand.valid = true;
            cand.han = 0;
            cand.fu = 0;
            cand.yakuman_multiplier = total_mult;
            cand.dora = dora;
            cand.uradora = uradora;
            cand.akadora = akadora;
            cand.yakus = std::move(combined);
            cand.points = std::move(pts);
            if (!has_best || better_result(cand, best)) {
                best = std::move(cand);
                has_best = true;
            }
            return;
        }

        // 常规分支：累计手役 + 门前清自摸和 + 非手役（宝牌不能起和）
        std::vector<YakuEntry> yakus = std::move(hand_yaku.yakus);
        int non_dora_han = hand_yaku.total_han;

        auto push_sit = [&](YakuType type, int han) {
            yakus.push_back(
                YakuEntry{.type = type, .han = han, .yakuman_multiplier = 0});
            non_dora_han += han;
        };

        if (menzen && ctx.is_tsumo) {
            push_sit(YakuType::MenzenTsumo, 1);
        }
        if (menzen) {
            if (ctx.extra_yaku.double_riichi) {
                push_sit(YakuType::DoubleRiichi, 2);
            } else if (ctx.extra_yaku.riichi) {
                push_sit(YakuType::Riichi, 1);
            }
        }
        if (has_riichi && ctx.extra_yaku.ippatsu) {
            push_sit(YakuType::Ippatsu, 1);
        }
        if (ctx.is_tsumo && ctx.extra_yaku.haitei) {
            push_sit(YakuType::Haitei, 1);
        }
        if (!ctx.is_tsumo && ctx.extra_yaku.houtei) {
            push_sit(YakuType::Houtei, 1);
        }
        if (ctx.is_tsumo && has_kan && ctx.extra_yaku.rinshan) {
            push_sit(YakuType::Rinshan, 1);
        }
        if (!ctx.is_tsumo && ctx.extra_yaku.chankan) {
            push_sit(YakuType::Chankan, 1);
        }

        if (non_dora_han <= 0) {
            return;  // 无役不可和
        }

        const int total_han = non_dora_han + dora + uradora + akadora;
        PointResult pts = lookup_points_impl(total_han,
                                             fu,
                                             is_oya,
                                             ctx.is_tsumo,
                                             ctx.rule,
                                             0,
                                             ctx.honba,
                                             ctx.riichi_sticks,
                                             /*with_label=*/false);
        if (!pts.valid) {
            return;
        }

        AgariScoreResult cand;
        cand.valid = true;
        cand.han = total_han;
        cand.fu = pts.fu;
        cand.yakuman_multiplier = 0;
        cand.dora = dora;
        cand.uradora = uradora;
        cand.akadora = akadora;
        cand.yakus = std::move(yakus);
        cand.points = std::move(pts);
        if (!has_best || better_result(cand, best)) {
            best = std::move(cand);
            has_best = true;
        }
    };

    // 1. 国士无双分支
    if (ctx.fuuros.empty() && validatekokushi(ctx.hais)) {
        HandYakuResult ky =
            calc_kokushi_hand_yaku(ctx.hais, ctx.agari_hai, ctx.rule);
        if (ky.yakuman_multiplier > 0) {
            evaluate_candidate(std::move(ky), 0);
        }
    }

    // 2. 七对子分支
    if (ctx.fuuros.empty() && validateqidui(ctx.hais)) {
        HandYakuResult qy = calc_qidui_hand_yaku(ctx.hais, ctx.rule);
        evaluate_candidate(std::move(qy), 25);
    }

    // 3. 面子手分支（遍历全部拆解与和了牌归属，高点法择优）
    std::vector<decodedhais> decoded_list;
    if (hais2mianzi(ctx.hais, ctx.fuuros, decoded_list)) {
        for (const auto& hand : decoded_list) {
            const WaitTargetList targets =
                collect_wait_targets(hand, ctx.agari_hai);
            for (int wt : targets) {
                HandYakuResult my = calc_mianzi_hand_yaku(hand,
                                                          ctx.agari_hai,
                                                          ctx.is_tsumo,
                                                          ctx.seat_wind,
                                                          ctx.round_wind,
                                                          ctx.rule,
                                                          wt);
                const int fu = calc_mianzi_fu(hand,
                                              ctx.agari_hai,
                                              ctx.is_tsumo,
                                              ctx.seat_wind,
                                              ctx.round_wind,
                                              ctx.rule,
                                              wt);
                if (fu > 0) {
                    evaluate_candidate(std::move(my), fu);
                }
            }
        }
    }

    if (!has_best) {
        best.valid = false;
        best.error_reason = has_structural_agari ? "no yaku" : "not agari";
    } else {
        best.points.label =
            build_score_label(best.points, ctx.honba, ctx.riichi_sticks);
    }
    return best;
}

}  // namespace agariCalculator
