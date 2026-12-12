#include "string.hpp"

#include <cctype>
#include <sstream>

#include "mahjong/core/utils.hpp"

namespace mahjong
{

/**
 * @brief Create a string in MPSZ notation from a hand.
 *
 * @param hand hand
 * @return string in MPSZ notation
 */
std::string to_mpsz(const Hand &hand)
{
    std::string s;
    const std::string suffix = "mpsz";
    bool has_suit[4] = {false, false, false, false};

    // 萬子
    for (int i = 0; i < 34; ++i) {
        int type = i / 9;
        int num = i % 9 + 1;

        if (hand.size() > 34 && ((i == Tile::Manzu1 && hand[Tile::RedManzu5]) ||
                                 (i == Tile::Pinzu1 && hand[Tile::RedPinzu5]) ||
                                 (i == Tile::Souzu1 && hand[Tile::RedSouzu5]))) {
            s += "0";
        }

        if (hand[i] > 0) {
            int count = hand[i];
            if (hand.size() > 34 && ((i == Tile::Manzu5 && hand[Tile::RedManzu5]) ||
                                     (i == Tile::Pinzu5 && hand[Tile::RedPinzu5]) ||
                                     (i == Tile::Souzu5 && hand[Tile::RedSouzu5]))) {
                --count;
            }

            for (int j = 0; j < count; ++j) {
                s += std::to_string(num);
            }
            has_suit[type] = true;
        }

        if ((i == 8 || i == 17 || i == 26 || i == 33) && has_suit[type]) {
            s += suffix[type];
        }
    }

    return s;
}

std::string to_mpsz(const std::vector<int> &tiles)
{
    Hand hand{0};
    for (auto tile : tiles) {
        ++hand[tile];
        if (tile == Tile::RedManzu5) {
            ++hand[Tile::Manzu5];
        }
        else if (tile == Tile::RedPinzu5) {
            ++hand[Tile::Pinzu5];
        }
        else if (tile == Tile::RedSouzu5) {
            ++hand[Tile::Souzu5];
        }
    }

    return to_mpsz(hand);
}

/**
 * @brief Create a hand from a string in MPSZ notation.
 *
 * @param[in] tiles string in MPSZ notation
 * @return hand
 */
Hand from_mpsz(const std::string &tiles)
{
    Hand hand{0};

    std::string type;
    for (auto it = tiles.rbegin(); it != tiles.rend(); ++it) {
        if (std::isspace(*it)) {
            continue;
        }

        if (*it == 'm' || *it == 'p' || *it == 's' || *it == 'z') {
            type = *it;
        }
        else if (std::isdigit(*it)) {
            int tile = *it - '0' - 1;
            if (type == "m") {
                if (tile == -1) {
                    hand[Tile::RedManzu5]++;
                    hand[Tile::Manzu5]++;
                }
                else {
                    hand[tile]++;
                }
            }
            else if (type == "p") {
                if (tile == -1) {
                    hand[Tile::RedPinzu5]++;
                    hand[Tile::Pinzu5]++;
                }
                else {
                    hand[tile + 9]++;
                }
            }
            else if (type == "s") {
                if (tile == -1) {
                    hand[Tile::RedSouzu5]++;
                    hand[Tile::Souzu5]++;
                }
                else {
                    hand[tile + 18]++;
                }
            }
            else if (type == "z") {
                hand[tile + 27]++;
            }
        }
    }

    check_hand(hand);

    return hand;
}

std::string to_string(const Block &block)
{
    Hand tiles{0};
    if (block.type & BlockType::Triplet) {
        tiles[block.min_tile] = 3;
    }
    else if (block.type & BlockType::Sequence) {
        tiles[block.min_tile] = 1;
        tiles[block.min_tile + 1] = 1;
        tiles[block.min_tile + 2] = 1;
    }
    else if (block.type & BlockType::Kan) {
        tiles[block.min_tile] = 4;
    }
    else if (block.type & BlockType::Pair) {
        tiles[block.min_tile] = 2;
    }

    std::ostringstream oss;
    oss << "[" << to_mpsz(tiles) << " " << BlockType::name(block.type) << "]";
    return oss.str();
}

std::string to_string(const Meld &meld)
{
    std::ostringstream oss;
    oss << "[" << to_mpsz(meld.tiles) << " " << MeldType::name(meld.type) << "]";
    return oss.str();
}

std::string to_string(const TableConfig &table_config, const RoundState &round_state,
                      const TableState &table_state)
{
    std::ostringstream oss;
#ifdef LANG_EN
    oss << "[Rule]\n";
    for (auto rule : {RuleFlag::RedDora, RuleFlag::OpenTanyao}) {
        oss << "  " << RuleFlag::name(rule) << ": "
            << ((table_config.rule_flags & rule) ? "On" : "Off") << "\n";
    }

    std::string round_wind;
    if (round_state.round_wind == Tile::East) {
        round_wind = "East";
    }
    else if (round_state.round_wind == Tile::South) {
        round_wind = "South";
    }
    else if (round_state.round_wind == Tile::West) {
        round_wind = "West";
    }
    else if (round_state.round_wind == Tile::North) {
        round_wind = "North";
    }
    oss << "[Round]\n"
        << round_wind << " " << round_state.round_number << "Kyoku "
        << round_state.honba << "Honba\n"
        << "Kyotaku: " << table_state.kyotaku << "\n"
        << "Dora Indicators: " << to_mpsz(table_state.dora_indicators) << "\n";
#else
    oss << "[ルール]\n";
    for (auto rule : {RuleFlag::RedDora, RuleFlag::OpenTanyao}) {
        oss << "  " << RuleFlag::name(rule) << ": "
            << ((table_config.rule_flags & rule) ? "有り" : "無し") << "\n";
    }

    std::string round_wind;
    if (round_state.round_wind == Tile::East) {
        round_wind = "東";
    }
    else if (round_state.round_wind == Tile::South) {
        round_wind = "南";
    }
    else if (round_state.round_wind == Tile::West) {
        round_wind = "西";
    }
    else if (round_state.round_wind == Tile::North) {
        round_wind = "北";
    }
    oss << "[場]\n"
        << round_wind << round_state.round_number << "局" << round_state.honba
        << "本場\n"
        << "供託棒: " << table_state.kyotaku << "本\n"
        << "ドラ表示牌: " << to_mpsz(table_state.dora_indicators) << "\n";
#endif

    return oss.str();
}

std::string to_string(const PlayerState &player)
{
    std::ostringstream oss;

#ifdef LANG_EN
    oss << "Hand: " << to_mpsz(player.hand) << "\n";
    oss << "Melds: ";
    for (const auto &meld : player.melds) {
        oss << to_string(meld);
    }
    oss << "\n";
    oss << "Seat wind: " << Tile::name(player.seat_wind) << "\n";
#else
    oss << "手牌: " << to_mpsz(player.hand) << "\n";
    oss << "副露牌: ";
    for (const auto &meld : player.melds) {
        oss << to_string(meld);
    }
    oss << "\n";
    oss << "自風: " << Tile::name(player.seat_wind) << "\n";
#endif

    return oss.str();
}

std::string to_string(const ScoreResult &result)
{
    std::ostringstream oss;

#ifdef LANG_EN
    if (!result.success) {
        oss << "Error: " << result.err_msg << "\n";
        return oss.str();
    }

    oss << "[ScoreResult]\n";

    if (result.han > 0) {
        oss << "Blocks: ";
        for (const auto &block : result.blocks) {
            oss << to_string(block);
        }
        oss << "\n";
        oss << "Wait: " << WaitType::name(result.wait_type) << "\n";

        // 役
        oss << "Yaku:\n";
        for (auto &[yaku, han] : result.yaku_list) {
            oss << " " << Yaku::name(yaku) << " " << han << "fan\n";
        }

        // 飜、符
        oss << result.fu << "fu" << result.han << "han "
            << (result.score_limit != ScoreLimit::Null
                    ? ScoreLimit::name(result.score_limit)
                    : "")
            << "\n";
    }
    else {
        // 流し満貫、役満
        oss << "Yaku:\n";
        for (auto &[yaku, _] : result.yaku_list) {
            oss << " " << Yaku::name(yaku) << "\n";
        }
        oss << ScoreLimit::name(result.score_limit) << "\n";
    }

    if (result.payments.size() == 3) {
        oss << "Winner score: " << result.payments[0]
            << ", Dealer payment: " << result.payments[1]
            << ", Non-dealer payment: " << result.payments[2] << "\n";
    }
    else if (result.payments.size() == 2) {
        oss << "Winner score: " << result.payments[0]
            << ", Payment: " << result.payments[1] << "\n";
    }
    else {
        oss << "Winner score: " << result.payments[0]
            << ", Discarder payment: " << result.payments[1] << "\n";
    }
#else
    if (!result.success) {
        oss << "エラー: " << result.err_msg << "\n";
        return oss.str();
    }

    oss << "[結果]\n";

    if (result.han > 0) {
        oss << "面子構成: ";
        for (const auto &block : result.blocks) {
            oss << to_string(block);
        }
        oss << "\n";
        oss << "待ち: " << WaitType::name(result.wait_type) << "\n";

        // 役
        oss << "役:\n";
        for (auto &[yaku, han] : result.yaku_list) {
            oss << " " << Yaku::name(yaku) << " " << han << "翻\n";
        }

        // 飜、符
        oss << result.fu << "符" << result.han << "翻 "
            << (result.score_limit != ScoreLimit::Null
                    ? ScoreLimit::name(result.score_limit)
                    : "")
            << "\n";
    }
    else {
        // 流し満貫、役満
        oss << "役:\n";
        for (auto &[yaku, _] : result.yaku_list) {
            oss << " " << Yaku::name(yaku) << "\n";
        }
        oss << ScoreLimit::name(result.score_limit) << "\n";
    }

    if (result.payments.size() == 3) {
        oss << "和了者の獲得点数: " << result.payments[0]
            << "点, 親の支払い点数: " << result.payments[1]
            << "点, 子の支払い点数: " << result.payments[2] << "点\n";
    }
    else if (result.payments.size() == 2) {
        oss << "和了者の獲得点数: " << result.payments[0]
            << "点, 支払い点数: " << result.payments[1] << "点\n";
    }
    else {
        oss << "和了者の獲得点数: " << result.payments[0]
            << "点, 放銃者の支払い点数: " << result.payments[1] << "点\n";
    }
#endif

    return oss.str();
}

} // namespace mahjong
