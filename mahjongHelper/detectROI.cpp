#include "detectROI.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <map>

namespace mahjongROI{
    std::map<int64_t,agariCalculator::hai> label_map;
    void init_label_map(const std::map<int64_t,std::string>& data_map){
        label_map.clear();
        for (const auto& [i,s]:data_map){
            if (s=="back"||s.size()!=2) continue;
            uint8_t cls=0;
            switch (s[1]){
               case 'm':cls=0;break;
               case 'p':cls=1;break;
               case 's':cls=2;break;
               case 'z':cls=3;break;
               default: continue;
            }
            uint8_t num=static_cast<uint8_t>(s[0]-'0');
            if (num==0) num=5;
            num--;
            label_map.emplace(i,agariCalculator::hai{.num=num,.haiClass=cls});
        }
    }
    size_t ROIContext::find(size_t target,TFind type){
        auto& pointer=pointers[static_cast<size_t>(type)];
        size_t p=target;
        while (pointer[p]!=p){
            size_t q=pointer[p];
            pointer[p]=pointer[q];
            p=q;
        }
        return p;
    }
    bool ROIContext::is_same_group(size_t a,size_t b,TFind type){
        auto box1=hais[a].box.boundingRect();
        auto box2=hais[b].box.boundingRect();
        const float min_w = static_cast<float>(std::min(box1.width, box2.width));
        const float min_h = static_cast<float>(std::min(box1.height, box2.height));
        if (min_w <= 0.0f || min_h <= 0.0f) {
            return false;
        }
        const int gap_x = std::max(0, std::max(box1.x, box2.x) -
                                      std::min(box1.x + box1.width, box2.x + box2.width));
        const int gap_y = std::max(0, std::max(box1.y, box2.y) -
                                      std::min(box1.y + box1.height, box2.y + box2.height));
        const bool same_row =
            std::abs(hais[a].box.center.y - hais[b].box.center.y) < 0.55f * min_h;
        const bool same_col =
            std::abs(hais[a].box.center.x - hais[b].box.center.x) < 0.55f * min_w;
        bool is_same=(same_row && static_cast<float>(gap_x) < 0.30f * min_w) ||
               (same_col && static_cast<float>(gap_y) < 0.30f * min_h);
        switch (type){
            case TFind::group: {
                return is_same;
            }
            case TFind::column: {
                float w_avg=(box1.width+box2.width)/2.0f;
                return std::abs(hais[a].box.center.x-hais[b].box.center.x)<0.5*w_avg&&is_same;
            }
            case TFind::row: {
                float h_avg=(box1.height+box2.height)/2.0f;
                return std::abs(hais[a].box.center.y-hais[b].box.center.y)<0.5*h_avg&&is_same;
            }
            default: return false;
        }
        return false;
    }
    void ROIContext::add(yolo::obb hai){
        hais.push_back(hai); 
        size_t index=hais.size()-1;
        for (uint8_t i=0;i<static_cast<int>(TFind::count);++i){
            TFind type=static_cast<TFind>(i);
            size_t idx=index;
            pointers[i].push_back(idx);
            slices[i].push_back({idx});
            for (size_t j=0;j<index;++j){
                size_t idx_t=find(j,type);
                if (idx!=idx_t&&is_same_group(index,j,type)){
                    if (slices[i][idx].size()<slices[i][idx_t].size()){
                        pointers[i][idx]=idx_t;
                        slices[i][idx_t].insert(slices[i][idx_t].end(),
                                std::make_move_iterator(slices[i][idx].begin()),
                                std::make_move_iterator(slices[i][idx].end()));
                        slices[i][idx].clear();
                        idx=idx_t;
                    }
                    else{
                        pointers[i][idx_t]=idx;
                        slices[i][idx].insert(slices[i][idx].end(),
                                std::make_move_iterator(slices[i][idx_t].begin()),
                                std::make_move_iterator(slices[i][idx_t].end()));
                        slices[i][idx_t].clear();
                    }
                }
            }
        }
    }
    size_t ROIContext::get_count(size_t target,TFind type){
        size_t idx=find(target,type);
        return slices[static_cast<size_t>(type)][idx].size();
    }
    std::vector<size_t> ROIContext::get_slice_index(size_t id,TFind type){
        return slices[static_cast<size_t>(type)][find(id,type)];
    }
    yolo::obb ROIContext::get(size_t index) const{
        return hais[index];
    }
    std::vector<yolo::obb> ROIContext::get(const std::vector<size_t>& index) const{
        std::vector<yolo::obb> result(index.size());
        for (size_t i=0;i<index.size();++i){
            result[i]=get(index[i]);
        }
        return result;
    }
    size_t ROIContext::size() const{
        return hais.size();
    }
    float ROIContext::compute_horizontal_threshold() const{
        std::vector<float> ratios;
        ratios.reserve(hais.size());
        for (const auto& h:hais){
            const cv::Rect box=h.box.boundingRect();
            if (box.width>0&&box.height>0){
                ratios.push_back(static_cast<float>(box.width)/
                                 static_cast<float>(box.height));
            }
        }
        if (ratios.empty()){
            return 1.10f;
        }
        std::sort(ratios.begin(),ratios.end());
        const float lower_median=ratios[(ratios.size()-1)/2];
        return std::max(1.10f,lower_median*1.25f);
    }
    bool ROIContext::is_horizontal(size_t idx, float threshold) const{
        const cv::Rect box=hais[idx].box.boundingRect();
        return box.height>0&&
               static_cast<float>(box.width)>static_cast<float>(box.height)*threshold;
    }

    namespace{
        struct MeldUnit{
            std::vector<size_t> tiles;
            float center_x=0.0f;
            bool is_horiz=false;
            size_t col_id=0;
        };
        struct RowData{
            std::vector<MeldUnit> units;
            float avg_y=0.0f;
            size_t total_tiles=0;
        };

        bool try_parse_single_meld(const std::vector<MeldUnit>& units,
                                   size_t start,
                                   size_t end,
                                   const std::vector<yolo::obb>& hais,
                                   agariCalculator::fuuro& out_fuuro){
            size_t total_tiles=0;
            size_t horiz_units=0;
            size_t stacked_units=0;
            size_t back_count=0;
            std::vector<agariCalculator::hai> face_up;
            face_up.reserve(4);

            for (size_t i=start;i<end;++i){
                const auto& u=units[i];
                total_tiles+=u.tiles.size();
                if (u.is_horiz){
                    ++horiz_units;
                }
                if (u.tiles.size()==2){
                    ++stacked_units;
                }
                for (size_t tile_idx:u.tiles){
                    const auto it=mahjongROI::label_map.find(
                        static_cast<int64_t>(hais[tile_idx].label));
                    if (it==mahjongROI::label_map.end()){
                        ++back_count;
                    }
                    else{
                        face_up.push_back(it->second);
                    }
                }
            }

            if (total_tiles==3){
                if (horiz_units!=1||stacked_units!=0||back_count!=0||
                    face_up.size()!=3){
                    return false;
                }
                if (agariCalculator::hai_equal(face_up[0],face_up[1])&&
                    agariCalculator::hai_equal(face_up[1],face_up[2])){
                    out_fuuro={face_up[0],agariCalculator::fuuro_sig::pon};
                    return true;
                }
                if (face_up[0].haiClass<3&&
                    face_up[0].haiClass==face_up[1].haiClass&&
                    face_up[1].haiClass==face_up[2].haiClass){
                    std::array<uint8_t,3> nums={
                        face_up[0].num,face_up[1].num,face_up[2].num};
                    std::sort(nums.begin(),nums.end());
                    if (nums[0]+1==nums[1]&&nums[1]+1==nums[2]){
                        out_fuuro={
                            agariCalculator::hai{nums[0],face_up[0].haiClass},
                            agariCalculator::fuuro_sig::chi};
                        return true;
                    }
                }
                return false;
            }

            if (total_tiles==4){
                if ((stacked_units==1&&horiz_units==1&&back_count==0&&
                     face_up.size()==4)||
                    (stacked_units==0&&horiz_units==1&&back_count==0&&
                     face_up.size()==4)){
                    if (agariCalculator::hai_equal(face_up[0],face_up[1])&&
                        agariCalculator::hai_equal(face_up[1],face_up[2])&&
                        agariCalculator::hai_equal(face_up[2],face_up[3])){
                        out_fuuro={face_up[0],agariCalculator::fuuro_sig::kang};
                        return true;
                    }
                    return false;
                }
                if (horiz_units==0&&stacked_units==0&&back_count==2&&
                    face_up.size()==2&&
                    agariCalculator::hai_equal(face_up[0],face_up[1])){
                    out_fuuro={face_up[0],agariCalculator::fuuro_sig::ankang};
                    return true;
                }
                return false;
            }
            return false;
        }

        bool partition_row(const std::vector<MeldUnit>& units,
                           size_t pos,
                           const std::vector<yolo::obb>& hais,
                           std::vector<bool>& failed,
                           std::vector<agariCalculator::fuuro>& row_result){
            if (pos==units.size()){
                return true;
            }
            if (failed[pos]){
                return false;
            }
            size_t tile_cnt=0;
            for (size_t next=pos+1;next<=units.size();++next){
                tile_cnt+=units[next-1].tiles.size();
                if (tile_cnt<3){
                    continue;
                }
                if (tile_cnt>4){
                    break;
                }
                agariCalculator::fuuro parsed{};
                if (try_parse_single_meld(units,pos,next,hais,parsed)){
                    row_result.push_back(parsed);
                    if (partition_row(units,next,hais,failed,row_result)){
                        return true;
                    }
                    row_result.pop_back();
                }
            }
            failed[pos]=true;
            return false;
        }
    }  // namespace

    std::vector<agariCalculator::fuuro> ROIContext::convertTo_fuuro(size_t index){
        if (index>=hais.size()){
            return {};
        }
        auto group_index=get_slice_index(index,TFind::group);
        if (group_index.size()<3){
            return {};
        }

        const float h_thresh=compute_horizontal_threshold();
        std::map<size_t,std::vector<size_t>> raw_rows;
        for (size_t tile_idx:group_index){
            raw_rows[find(tile_idx,TFind::row)].push_back(tile_idx);
        }

        std::vector<RowData> base_rows;
        std::vector<RowData> orphan_rows;
        for (const auto& [row_id,row_tiles]:raw_rows){
            (void)row_id;
            RowData row;
            float sum_y=0.0f;
            std::map<size_t,std::vector<size_t>> horiz_by_col;
            for (size_t tile_idx:row_tiles){
                sum_y+=hais[tile_idx].box.center.y;
                if (is_horizontal(tile_idx,h_thresh)){
                    horiz_by_col[find(tile_idx,TFind::column)].push_back(tile_idx);
                }
                else{
                    MeldUnit u;
                    u.tiles={tile_idx};
                    u.center_x=hais[tile_idx].box.center.x;
                    u.is_horiz=false;
                    u.col_id=find(tile_idx,TFind::column);
                    row.units.push_back(std::move(u));
                }
            }
            for (const auto& [col_id,htiles]:horiz_by_col){
                if (htiles.size()>2){
                    return {};
                }
                MeldUnit u;
                u.tiles=htiles;
                u.is_horiz=true;
                u.col_id=col_id;
                if (htiles.size()==2){
                    const auto it0=label_map.find(static_cast<int64_t>(hais[htiles[0]].label));
                    const auto it1=label_map.find(static_cast<int64_t>(hais[htiles[1]].label));
                    if (it0==label_map.end()||it1==label_map.end()||
                        !agariCalculator::hai_equal(it0->second,it1->second)){
                        return {};
                    }
                    u.center_x=(hais[htiles[0]].box.center.x+
                                hais[htiles[1]].box.center.x)*0.5f;
                }
                else{
                    u.center_x=hais[htiles[0]].box.center.x;
                }
                row.units.push_back(std::move(u));
            }
            row.total_tiles=row_tiles.size();
            row.avg_y=sum_y/static_cast<float>(row_tiles.size());
            if (row.total_tiles==1){
                orphan_rows.push_back(std::move(row));
            }
            else{
                base_rows.push_back(std::move(row));
            }
        }

        if (base_rows.empty()){
            return {};
        }

        for (const auto& orphan:orphan_rows){
            if (orphan.units.size()!=1||orphan.units[0].tiles.size()!=1||
                !orphan.units[0].is_horiz){
                return {};
            }
            const size_t orphan_tile=orphan.units[0].tiles[0];
            const auto orphan_it=label_map.find(static_cast<int64_t>(hais[orphan_tile].label));
            if (orphan_it==label_map.end()){
                return {};
            }
            bool merged=false;
            for (auto& base:base_rows){
                for (auto& u:base.units){
                    if (u.is_horiz&&u.tiles.size()==1&&
                        u.col_id==orphan.units[0].col_id){
                        const auto base_it=
                            label_map.find(static_cast<int64_t>(hais[u.tiles[0]].label));
                        if (base_it!=label_map.end()&&
                            agariCalculator::hai_equal(base_it->second,orphan_it->second)){
                            u.tiles.push_back(orphan_tile);
                            u.center_x=(u.center_x+orphan.units[0].center_x)*0.5f;
                            base.total_tiles+=1;
                            merged=true;
                            break;
                        }
                    }
                }
                if (merged){
                    break;
                }
            }
            if (!merged){
                return {};
            }
        }

        std::sort(base_rows.begin(),base_rows.end(),
                  [](const RowData& a,const RowData& b){
                      return a.avg_y<b.avg_y;
                  });

        std::vector<agariCalculator::fuuro> result;
        for (auto& row:base_rows){
            std::sort(row.units.begin(),row.units.end(),
                      [](const MeldUnit& a,const MeldUnit& b){
                          return a.center_x<b.center_x;
                      });
            std::vector<bool> failed(row.units.size()+1,false);
            std::vector<agariCalculator::fuuro> row_result;
            if (!partition_row(row.units,0,hais,failed,row_result)){
                return {};
            }
            result.insert(result.end(),row_result.begin(),row_result.end());
        }
        return result;
    }

    std::vector<agariCalculator::hai> ROIContext::convertTo_hand_hais(
        size_t index,
        std::optional<agariCalculator::hai>* agari_hai){
        if (agari_hai!=nullptr){
            *agari_hai=std::nullopt;
        }
        if (index>=hais.size()){
            return {};
        }
        auto group_index=get_slice_index(index,TFind::group);
        if (group_index.empty()||group_index.size()>14||
            group_index.size()%3!=2){
            return {};
        }
        if (get_count(index,TFind::row)!=group_index.size()){
            return {};
        }

        const float h_thresh=compute_horizontal_threshold();
        std::sort(group_index.begin(),group_index.end(),
                  [this](size_t a,size_t b){
                      return hais[a].box.center.x<hais[b].box.center.x;
                  });

        std::vector<agariCalculator::hai> result;
        result.reserve(group_index.size());
        size_t horiz_count=0;
        std::optional<agariCalculator::hai> detected_agari=std::nullopt;
        for (size_t tile_idx:group_index){
            const auto it=label_map.find(static_cast<int64_t>(hais[tile_idx].label));
            if (it==label_map.end()){
                return {};
            }
            if (is_horizontal(tile_idx,h_thresh)){
                ++horiz_count;
                if (horiz_count>1){
                    return {};
                }
                detected_agari=it->second;
            }
            result.push_back(it->second);
        }
        if (agari_hai!=nullptr){
            *agari_hai=detected_agari;
        }
        return result;
    }
}

