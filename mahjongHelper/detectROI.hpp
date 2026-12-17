#ifndef MAHJONG_ROI
#define MAHJONG_ROI

#include "YOLO/decode.hpp"
#include "calculator/calculator.hpp"
#include "mahjong/types/meld.hpp"
#include <vector>
#include <array>
#include <cstdint>
#include <map>
#include <optional>

namespace mahjongROI{
    enum class TFind:uint8_t{
        group=0,
        column,
        row,
        count
    };
    extern std::map<int64_t,agariCalculator::hai> label_map;
    extern std::map<int64_t,int> tile_label_map;
    void init_label_map(const std::map<int64_t,std::string>& data_map);
    constexpr size_t kNumFindTypes=static_cast<size_t>(TFind::count);
    class ROIContext{
    private:
        std::array<std::vector<size_t>,kNumFindTypes> pointers{};
        std::array<std::vector<std::vector<size_t> >,kNumFindTypes> slices{};
        std::vector<yolo::obb> hais{};
        bool is_same_group(size_t a,size_t b,TFind type);
        float compute_sideways_threshold(const std::vector<size_t>& group_index,
                                         bool rotated_90) const;
        bool is_sideways(size_t idx, float threshold, bool rotated_90) const;
    public:
        size_t find(size_t target,TFind type);
        void add(yolo::obb hai);
        size_t get_count(size_t target,TFind type);
        std::vector<size_t> get_slice_index(size_t id,TFind type); 
        yolo::obb get(size_t index) const;
        std::vector<yolo::obb> get(const std::vector<size_t>& index) const;
        size_t size() const;
        std::vector<agariCalculator::fuuro> convertTo_fuuro(
            size_t index,
            bool rotated_90 = false);
        bool convertTo_fuuro(
            size_t index,
            std::vector<mahjong::Meld>& out_melds,
            bool rotated_90 = false);
        std::vector<agariCalculator::hai> convertTo_hand_hais(
            size_t index,
            std::optional<agariCalculator::hai>* agari_hai = nullptr,
            bool rotated_90 = false);
        std::vector<agariCalculator::hai> convertTo_waiting_hand_hais(
            size_t index,
            bool rotated_90 = false);
        const std::vector<yolo::obb> dora_indicator_finder();
    };
}

#endif
