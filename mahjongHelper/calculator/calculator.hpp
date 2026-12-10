#ifndef MAHJONG_CALCULATOR
#define MAHJONG_CALCULATOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace agariCalculator {

// haiClass: 0 = 万(Man), 1 = 筒(Pin), 2 = 索(Sou), 3 = 字(Zi)
// num:      0..8 表示 1..9；字牌 0..6 依次表示 东 南 西 北 白 发 中
struct hai {
    uint8_t num;
    uint8_t haiClass;
};

struct mianzi {
    hai start_hai;
    bool is_kezi;
};

enum class fuuro_sig : uint8_t {
    chi = 0,
    pon,
    kang,    // 明杠（大明杠 / 加杠，破门清）
    ankang   // 暗杠（不破门清）
};

struct fuuro {
    hai start_hai;
    fuuro_sig sig;
};

struct decodedhais {
    std::vector<mianzi> mianzis;
    std::vector<fuuro> fuuros;
    hai quetou;
};

// ---------------- 基础牌面工具 ----------------

constexpr bool is_valid_hai(hai h) noexcept {
    if (h.haiClass < 3) {
        return h.num < 9;
    }
    if (h.haiClass == 3) {
        return h.num < 7;
    }
    return false;
}

constexpr bool is_valid_fuuro_sig(fuuro_sig sig) noexcept {
    return sig == fuuro_sig::chi || sig == fuuro_sig::pon ||
           sig == fuuro_sig::kang || sig == fuuro_sig::ankang;
}

constexpr int hai_to_index(hai h) noexcept {
    return static_cast<int>(h.haiClass) * 9 + static_cast<int>(h.num);
}

constexpr bool hai_equal(hai a, hai b) noexcept {
    return a.haiClass == b.haiClass && a.num == b.num;
}

constexpr bool is_honor(hai h) noexcept {
    return h.haiClass == 3;
}

constexpr bool is_terminal(hai h) noexcept {
    return h.haiClass < 3 && (h.num == 0 || h.num == 8);
}

constexpr bool is_yaochuu(hai h) noexcept {
    return is_honor(h) || is_terminal(h);
}

constexpr bool is_green(hai h) noexcept {
    if (h.haiClass == 2) {
        return h.num == 1 || h.num == 2 || h.num == 3 || h.num == 5 ||
               h.num == 7;
    }
    if (h.haiClass == 3) {
        return h.num == 5;  // 发
    }
    return false;
}

inline bool is_menzen(const std::vector<fuuro>& fuuros) noexcept {
    for (const auto& f : fuuros) {
        if (f.sig != fuuro_sig::ankang) {
            return false;
        }
    }
    return true;
}

constexpr hai indicator_to_dora(hai indicator) noexcept {
    if (!is_valid_hai(indicator)) {
        return indicator;
    }
    if (indicator.haiClass < 3) {
        return hai{static_cast<uint8_t>((indicator.num + 1) % 9),
                   indicator.haiClass};
    }
    if (indicator.num < 4) {
        return hai{static_cast<uint8_t>((indicator.num + 1) % 4), 3};
    }
    return hai{static_cast<uint8_t>(4 + ((indicator.num - 4 + 1) % 3)), 3};
}

// ---------------- 规则配置（可扩展枚举） ----------------

enum class RuleConfig : uint8_t {
    Majsoul = 0,  // 雀魂段位战规则
    MLeague,      // M-League 官方规则
};

struct RuleSpec {
    bool allow_kuitan;                    // 食断
    bool kiriage_mangan;                  // 切上满贯（30符4番 / 60符3番）
    uint8_t double_wind_pair_fu;          // 连风雀头符数（4 或 2）
    bool allow_kazoe_yakuman;             // 累计役满（13番+）
    bool allow_double_yakuman;            // 单项双倍役满（国士13面/四暗刻单骑/纯正九莲/大四喜）
    bool allow_composite_yakuman;         // 复合役满（不同役满叠加）
    std::array<uint8_t, 3> max_red_fives; // 万/筒/索各花色赤宝牌（红5）张数上限
};

constexpr RuleSpec get_rule_spec(RuleConfig rule) noexcept {
    switch (rule) {
        case RuleConfig::MLeague:
            return RuleSpec{
                .allow_kuitan = true,
                .kiriage_mangan = true,
                .double_wind_pair_fu = 2,
                .allow_kazoe_yakuman = false,
                .allow_double_yakuman = false,
                .allow_composite_yakuman = true,
                .max_red_fives = {1, 1, 1},
            };
        case RuleConfig::Majsoul:
        default:
            return RuleSpec{
                .allow_kuitan = true,
                .kiriage_mangan = false,
                .double_wind_pair_fu = 4,
                .allow_kazoe_yakuman = true,
                .allow_double_yakuman = true,
                .allow_composite_yakuman = true,
                .max_red_fives = {1, 1, 1},
            };
    }
}

// ---------------- 听牌形、校验与算分数据结构 ----------------

enum class WaitType : uint8_t {
    Unknown = 0,
    Ryanmen,  // 两面 (0符)
    Shanpon,  // 双碰 (0符)
    Kanchan,  // 嵌张 (+2符)
    Penchan,  // 边张 (+2符)
    Tanki,    // 单骑 (+2符)
};

// 栈上定长听牌归属列表（最多 1 雀头 + 4 暗面子 = 5 项），避免热路径堆分配
struct WaitTargetList {
    std::array<int, 5> data{};
    size_t count = 0;

    const int* begin() const noexcept { return data.data(); }
    const int* end() const noexcept { return data.data() + count; }
    bool empty() const noexcept { return count == 0; }
};

constexpr bool is_yakuhai_pair(hai pair_tile,
                               uint8_t seat_wind,
                               uint8_t round_wind) noexcept {
    if (pair_tile.haiClass != 3) {
        return false;
    }
    if (pair_tile.num >= 4) {
        return true;  // 白 / 发 / 中
    }
    return pair_tile.num == seat_wind || pair_tile.num == round_wind;
}

// 统一校验 decodedhais 的牌面合法性、顺子/副露范围及合计同牌 <= 4 张
inline bool is_valid_decoded_hand(const decodedhais& hand,
                                  uint8_t seat_wind,
                                  uint8_t round_wind) noexcept {
    if (seat_wind >= 4 || round_wind >= 4) {
        return false;
    }
    if (!is_valid_hai(hand.quetou)) {
        return false;
    }
    if (hand.mianzis.size() + hand.fuuros.size() != 4) {
        return false;
    }

    uint8_t counts[34] = {};
    counts[hai_to_index(hand.quetou)] += 2;

    for (const auto& m : hand.mianzis) {
        if (!is_valid_hai(m.start_hai)) {
            return false;
        }
        if (m.is_kezi) {
            const int idx = hai_to_index(m.start_hai);
            if (counts[idx] + 3 > 4) {
                return false;
            }
            counts[idx] += 3;
        } else {
            if (m.start_hai.haiClass >= 3 || m.start_hai.num > 6) {
                return false;
            }
            for (uint8_t d = 0; d < 3; ++d) {
                const int idx = hai_to_index(
                    hai{static_cast<uint8_t>(m.start_hai.num + d),
                        m.start_hai.haiClass});
                if (counts[idx] >= 4) {
                    return false;
                }
                counts[idx]++;
            }
        }
    }

    for (const auto& f : hand.fuuros) {
        if (!is_valid_fuuro_sig(f.sig) || !is_valid_hai(f.start_hai)) {
            return false;
        }
        if (f.sig == fuuro_sig::chi) {
            if (f.start_hai.haiClass >= 3 || f.start_hai.num > 6) {
                return false;
            }
            for (uint8_t d = 0; d < 3; ++d) {
                const int idx = hai_to_index(
                    hai{static_cast<uint8_t>(f.start_hai.num + d),
                        f.start_hai.haiClass});
                if (counts[idx] >= 4) {
                    return false;
                }
                counts[idx]++;
            }
        } else {
            const int idx = hai_to_index(f.start_hai);
            const uint8_t add = (f.sig == fuuro_sig::pon) ? 3 : 4;
            if (counts[idx] + add > 4) {
                return false;
            }
            counts[idx] += add;
        }
    }
    return true;
}

// 平和形：零副露（含暗杠）、4 顺子、非役牌雀头、两面听
inline bool is_pinfu(const decodedhais& hand,
                     uint8_t seat_wind,
                     uint8_t round_wind,
                     WaitType wait_type) noexcept {
    if (wait_type != WaitType::Ryanmen || !hand.fuuros.empty() ||
        hand.mianzis.size() != 4 ||
        is_yakuhai_pair(hand.quetou, seat_wind, round_wind)) {
        return false;
    }
    for (const auto& m : hand.mianzis) {
        if (m.is_kezi) {
            return false;
        }
    }
    return true;
}

enum class YakuType : uint8_t {
    // --- 1 番 ---
    MenzenTsumo = 0,
    Tanyao,
    Pinfu,
    Iipeikou,
    YakuhaiSeatWind,
    YakuhaiRoundWind,
    YakuhaiHaku,
    YakuhaiHatsu,
    YakuhaiChun,
    Riichi,
    Ippatsu,
    Haitei,
    Houtei,
    Rinshan,
    Chankan,
    // --- 2 番 ---
    DoubleRiichi,
    Chiitoitsu,
    Toitoihou,
    Sanankou,
    Sankantsu,
    SanshokuDoukou,
    Honroutou,
    Shousangen,
    SanshokuDoujun,
    Ittsuu,
    Chanta,
    // --- 3 番 ---
    Honitsu,
    Junchan,
    Ryanpeikou,
    // --- 6 番 ---
    Chinitsu,
    // --- 役满 / 双倍役满 ---
    Tenhou,
    Chiihou,
    KokushiMusou,
    KokushiMusou13,
    Suuankou,
    SuuankouTanki,
    Daisangen,
    Shousuushii,
    Daisuushii,
    Tsuuiisou,
    Chinroutou,
    Ryuuiisou,
    Suukantsu,
    ChuurenPoutou,
    JunseiChuurenPoutou,
};

const char* yaku_name(YakuType type) noexcept;

constexpr size_t kYakuTypeCount =
    static_cast<size_t>(YakuType::JunseiChuurenPoutou) + 1;

inline constexpr std::array<const char*, kYakuTypeCount> kYakuNameTable = {
    "门前清自摸和",
    "断幺九",
    "平和",
    "一杯口",
    "役牌·自风",
    "役牌·场风",
    "役牌·白",
    "役牌·发",
    "役牌·中",
    "立直",
    "一发",
    "海底捞月",
    "河底捞鱼",
    "岭上开花",
    "枪杠",
    "两立直",
    "七对子",
    "对对和",
    "三暗刻",
    "三杠子",
    "三色同刻",
    "混老头",
    "小三元",
    "三色同顺",
    "一气通贯",
    "混全带幺九",
    "混一色",
    "纯全带幺九",
    "二杯口",
    "清一色",
    "天和",
    "地和",
    "国士无双",
    "国士无双十三面",
    "四暗刻",
    "四暗刻单骑",
    "大三元",
    "小四喜",
    "大四喜",
    "字一色",
    "清老头",
    "绿一色",
    "四杠子",
    "九莲宝灯",
    "纯正九莲宝灯",
};

inline std::string yaku_name(size_t index) {
    if (index < kYakuTypeCount) {
        return std::string(kYakuNameTable[index]);
    }
    return "未知役种";
}

inline constexpr std::array<const char*, kYakuTypeCount> kYakuRomajiTable = {
    "Menzen Tsumo",
    "Tanyao",
    "Pinfu",
    "Iipeikou",
    "Yakuhai (Jikaze)",
    "Yakuhai (Bakaze)",
    "Yakuhai (Haku)",
    "Yakuhai (Hatsu)",
    "Yakuhai (Chun)",
    "Riichi",
    "Ippatsu",
    "Haitei Raoyue",
    "Houtei Raoyui",
    "Rinshan Kaihou",
    "Chankan",
    "Double Riichi",
    "Chiitoitsu",
    "Toitoihou",
    "Sanankou",
    "Sankantsu",
    "Sanshoku Doukou",
    "Honroutou",
    "Shousangen",
    "Sanshoku Doujun",
    "Ittsuu",
    "Chanta",
    "Honitsu",
    "Junchan",
    "Ryanpeikou",
    "Chinitsu",
    "Tenhou",
    "Chiihou",
    "Kokushi Musou",
    "Kokushi Musou 13-men",
    "Suuankou",
    "Suuankou Tanki",
    "Daisangen",
    "Shousuushii",
    "Daisuushii",
    "Tsuuiisou",
    "Chinroutou",
    "Ryuuiisou",
    "Suukantsu",
    "Chuuren Poutou",
    "Junsei Chuuren Poutou",
};

inline const char* yaku_name_romaji(YakuType type) noexcept {
    const auto index = static_cast<size_t>(type);
    if (index < kYakuTypeCount) {
        return kYakuRomajiTable[index];
    }
    return "Unknown";
}

inline std::string yaku_name_romaji(size_t index) {
    if (index < kYakuTypeCount) {
        return std::string(kYakuRomajiTable[index]);
    }
    return "Unknown";
}

struct YakuEntry {
    YakuType type;
    int han = 0;                 // 常规役番数；役满时为 0
    int yakuman_multiplier = 0;  // 0 = 常规役，1 = 役满，2 = 双倍役满
};

struct HandYakuResult {
    std::vector<YakuEntry> yakus;
    int total_han = 0;
    int yakuman_multiplier = 0;
    bool is_pinfu = false;
};

struct SituationalYaku {
    bool riichi = false;         // 立直 (+1)
    bool double_riichi = false;  // 两立直 (+2，与立直不叠加)
    bool ippatsu = false;        // 一发 (+1，需立直/两立直)
    bool haitei = false;         // 海底捞月 (+1，需自摸)
    bool houtei = false;         // 河底捞鱼 (+1，需荣和)
    bool rinshan = false;        // 岭上开花 (+1，需自摸且有杠)
    bool chankan = false;        // 枪杠 (+1，需荣和)
    bool tenhou = false;         // 天和 (亲家门清自摸役满)
    bool chiihou = false;        // 地和 (子家门清自摸役满)
};

struct SituationalYakuField {
    const char* name;
    YakuType yaku;
    bool SituationalYaku::* member;
};

inline constexpr std::array<SituationalYakuField, 9> kSituationalYakuFields = {{
    {"Riichi",        YakuType::Riichi,       &SituationalYaku::riichi},
    {"Double Riichi", YakuType::DoubleRiichi, &SituationalYaku::double_riichi},
    {"Ippatsu",       YakuType::Ippatsu,      &SituationalYaku::ippatsu},
    {"Haitei",        YakuType::Haitei,       &SituationalYaku::haitei},
    {"Houtei",        YakuType::Houtei,       &SituationalYaku::houtei},
    {"Rinshan",       YakuType::Rinshan,      &SituationalYaku::rinshan},
    {"Chankan",       YakuType::Chankan,      &SituationalYaku::chankan},
    {"Tenhou",        YakuType::Tenhou,       &SituationalYaku::tenhou},
    {"Chiihou",       YakuType::Chiihou,      &SituationalYaku::chiihou},
}};

struct AgariContext {
    std::vector<hai> hais;                  // 手牌（含和了牌）
    std::vector<fuuro> fuuros;              // 副露（含暗杠 ankang）
    hai agari_hai{};                        // 和了牌（须包含在 hais 中）
    uint8_t seat_wind = 0;                  // 自风：0=东(亲家), 1=南, 2=西, 3=北
    uint8_t round_wind = 0;                 // 场风：0=东, 1=南, 2=西, 3=北
    bool is_tsumo = false;                  // 是否自摸
    SituationalYaku extra_yaku{};           // 非手役（立直、一发、运气役等）
    std::vector<hai> dora_indicators;       // 宝牌指示牌列表
    std::vector<hai> uradora_indicators;    // 里宝牌指示牌列表（仅立直/两立直生效）
    int akadora_count = 0;                  // 赤宝牌数量
    int honba = 0;                          // 本场数
    int riichi_sticks = 0;                  // 供托立直棒数
    RuleConfig rule = RuleConfig::Majsoul;  // 规则配置
};

enum class ScoreTier : uint8_t {
    Invalid = 0,
    Normal,
    Mangan,
    Haneman,
    Baiman,
    Sanbaiman,
    KazoeYakuman,
    Yakuman,
};

constexpr size_t kScoreTierCount =
    static_cast<size_t>(ScoreTier::Yakuman) + 1;

inline constexpr std::array<const char*, kScoreTierCount> kScoreTierRomajiTable = {
    "Invalid",
    "Normal",
    "Mangan",
    "Haneman",
    "Baiman",
    "Sanbaiman",
    "Kazoe Yakuman",
    "Yakuman",
};

inline const char* score_tier_name_romaji(ScoreTier tier) noexcept {
    const auto index = static_cast<size_t>(tier);
    if (index < kScoreTierCount) {
        return kScoreTierRomajiTable[index];
    }
    return "Unknown";
}

inline std::string score_tier_name_romaji(size_t index) {
    if (index < kScoreTierCount) {
        return std::string(kScoreTierRomajiTable[index]);
    }
    return "Unknown";
}

struct PointResult {
    bool valid = false;
    ScoreTier tier = ScoreTier::Invalid;
    int han = 0;
    int fu = 0;
    int yakuman_multiplier = 0;
    int basic_points = 0;
    bool is_oya = false;
    bool is_tsumo = false;
    int ron_pay = 0;
    int tsumo_oya_pay = 0;
    int tsumo_ko_pay = 0;
    int total_gain = 0;
    std::string label;
};

struct AgariScoreResult {
    bool valid = false;
    std::string error_reason;
    int han = 0;
    int fu = 0;
    int yakuman_multiplier = 0;
    int dora = 0;
    int uradora = 0;
    int akadora = 0;
    std::vector<YakuEntry> yakus;
    PointResult points;
};

// ---------------- 牌型拆解与和牌判定 ----------------

bool hais2mianzi(const std::vector<hai>& hais,
                 const std::vector<fuuro>& fuuros,
                 std::vector<decodedhais>& result);
bool validateqidui(const std::vector<hai>& hais);
bool validatekokushi(const std::vector<hai>& hais);

// ---------------- 听牌归属枚举 ----------------

WaitTargetList collect_wait_targets(const decodedhais& hand,
                                    hai agari_hai) noexcept;
std::vector<int> enumerate_wait_targets(const decodedhais& hand, hai agari_hai);
WaitType classify_wait(const decodedhais& hand, hai agari_hai, int wait_target);

// ---------------- 手役番数计算 ----------------

HandYakuResult calc_mianzi_hand_yaku(const decodedhais& hand,
                                     hai agari_hai,
                                     bool is_tsumo,
                                     uint8_t seat_wind,
                                     uint8_t round_wind,
                                     RuleConfig rule = RuleConfig::Majsoul,
                                     int wait_target = -2);

HandYakuResult calc_qidui_hand_yaku(const std::vector<hai>& hais,
                                    RuleConfig rule = RuleConfig::Majsoul);

HandYakuResult calc_kokushi_hand_yaku(const std::vector<hai>& hais,
                                      hai agari_hai,
                                      RuleConfig rule = RuleConfig::Majsoul);

// ---------------- 面子手符数计算 ----------------

int calc_mianzi_fu(const decodedhais& hand,
                   hai agari_hai,
                   bool is_tsumo,
                   uint8_t seat_wind,
                   uint8_t round_wind,
                   RuleConfig rule = RuleConfig::Majsoul,
                   int wait_target = -2);

// ---------------- 查表报点 & 完整番符算分 ----------------

PointResult lookup_points(int han,
                          int fu,
                          bool is_oya,
                          bool is_tsumo,
                          RuleConfig rule = RuleConfig::Majsoul,
                          int yakuman_multiplier = 0,
                          int honba = 0,
                          int riichi_sticks = 0);

AgariScoreResult calc_agari_score(const AgariContext& ctx);

}  // namespace agariCalculator

#endif
