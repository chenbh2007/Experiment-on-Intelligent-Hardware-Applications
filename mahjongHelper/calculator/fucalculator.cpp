#include "calculator.hpp"

#include <algorithm>

namespace agariCalculator {

namespace {

int calc_fu_for_wait(const decodedhais& hand,
                     hai agari_hai,
                     bool is_tsumo,
                     uint8_t seat_wind,
                     uint8_t round_wind,
                     const RuleSpec& spec,
                     int wait_target) {
    const WaitType wait_type = classify_wait(hand, agari_hai, wait_target);
    if (wait_type == WaitType::Unknown) {
        return 0;
    }

    // 特例 1：平和自摸固定 20 符
    if (is_tsumo && is_pinfu(hand, seat_wind, round_wind, wait_type)) {
        return 20;
    }

    const bool menzen = is_menzen(hand.fuuros);
    int raw = 20;  // 副底

    if (menzen && !is_tsumo) {
        raw += 10;  // 门前清荣和加符
    }
    if (is_tsumo) {
        raw += 2;  // 自摸符
    }

    // 暗面子符（荣和补全的刻子降为明刻）
    for (size_t i = 0; i < hand.mianzis.size(); ++i) {
        const auto& m = hand.mianzis[i];
        if (!m.is_kezi) {
            continue;
        }
        const bool opened_by_ron = (!is_tsumo && wait_target == static_cast<int>(i));
        if (opened_by_ron) {
            raw += is_yaochuu(m.start_hai) ? 4 : 2;
        } else {
            raw += is_yaochuu(m.start_hai) ? 8 : 4;
        }
    }

    // 副露与暗杠符
    for (const auto& f : hand.fuuros) {
        switch (f.sig) {
            case fuuro_sig::chi:
                break;
            case fuuro_sig::pon:
                raw += is_yaochuu(f.start_hai) ? 4 : 2;
                break;
            case fuuro_sig::kang:
                raw += is_yaochuu(f.start_hai) ? 16 : 8;
                break;
            case fuuro_sig::ankang:
                raw += is_yaochuu(f.start_hai) ? 32 : 16;
                break;
        }
    }

    // 雀头符
    if (hand.quetou.haiClass == 3) {
        if (hand.quetou.num >= 4) {
            raw += 2;
        } else if (hand.quetou.num == seat_wind &&
                   hand.quetou.num == round_wind) {
            raw += spec.double_wind_pair_fu;
        } else if (hand.quetou.num == seat_wind ||
                   hand.quetou.num == round_wind) {
            raw += 2;
        }
    }

    // 听牌形符
    if (wait_type == WaitType::Tanki || wait_type == WaitType::Kanchan ||
        wait_type == WaitType::Penchan) {
        raw += 2;
    }

    // 特例 2：副露平和型荣和（总符仍为 20 符）强制进位为 30 符
    if (!menzen && !is_tsumo && raw == 20) {
        return 30;
    }

    return ((raw + 9) / 10) * 10;
}

}  // namespace

int calc_mianzi_fu(const decodedhais& hand,
                   hai agari_hai,
                   bool is_tsumo,
                   uint8_t seat_wind,
                   uint8_t round_wind,
                   RuleConfig rule,
                   int wait_target) {
    if (!is_valid_decoded_hand(hand, seat_wind, round_wind) ||
        !is_valid_hai(agari_hai)) {
        return 0;
    }
    const RuleSpec spec = get_rule_spec(rule);

    if (wait_target != -2) {
        return calc_fu_for_wait(
            hand, agari_hai, is_tsumo, seat_wind, round_wind, spec, wait_target);
    }

    const WaitTargetList targets = collect_wait_targets(hand, agari_hai);
    int best_fu = 0;
    for (int wt : targets) {
        best_fu = std::max(best_fu,
                           calc_fu_for_wait(hand,
                                            agari_hai,
                                            is_tsumo,
                                            seat_wind,
                                            round_wind,
                                            spec,
                                            wt));
    }
    return best_fu;
}

}  // namespace agariCalculator
