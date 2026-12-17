#include "detectROI.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <map>
#include <utility>

namespace mahjongROI{
    std::map<int64_t,agariCalculator::hai> label_map;
    std::map<int64_t,int> tile_label_map;
    void init_label_map(const std::map<int64_t,std::string>& data_map){
        label_map.clear();
        tile_label_map.clear();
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
            if (s[0]=='0'){
                if (cls>=3) continue;
                label_map.emplace(i,agariCalculator::hai{.num=4,.haiClass=cls});
                constexpr std::array<int,3> red_tiles={
                    mahjong::Tile::RedManzu5,
                    mahjong::Tile::RedPinzu5,
                    mahjong::Tile::RedSouzu5
                };
                tile_label_map.emplace(i,red_tiles[cls]);
                continue;
            }
            if (s[0]<'1'||s[0]>'9'||(cls==3&&s[0]>'7')){
                continue;
            }
            uint8_t num=static_cast<uint8_t>(s[0]-'1');
            label_map.emplace(i,agariCalculator::hai{.num=num,.haiClass=cls});
            tile_label_map.emplace(
                i,static_cast<int>(cls)*9+static_cast<int>(num));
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
    float ROIContext::compute_sideways_threshold(const std::vector<size_t>& group_index,
                                                 bool rotated_90) const{
        std::vector<float> normal_ratios;
        normal_ratios.reserve(group_index.size());
        for (size_t idx:group_index){
            const cv::Rect box=hais[idx].box.boundingRect();
            if (box.width>0&&box.height>0){
                const float r=rotated_90
                    ? static_cast<float>(box.height)/static_cast<float>(box.width)
                    : static_cast<float>(box.width)/static_cast<float>(box.height);
                if (r<1.05f){
                    normal_ratios.push_back(r);
                }
            }
        }
        if (normal_ratios.empty()){
            return 1.10f;
        }
        std::sort(normal_ratios.begin(),normal_ratios.end());
        const float lower_median=normal_ratios[(normal_ratios.size()-1)/2];
        return std::max(1.10f,lower_median*1.25f);
    }
    bool ROIContext::is_sideways(size_t idx, float threshold, bool rotated_90) const{
        const cv::Rect box=hais[idx].box.boundingRect();
        if (rotated_90){
            return box.width>0&&
                   static_cast<float>(box.height)>static_cast<float>(box.width)*threshold;
        }
        return box.height>0&&
               static_cast<float>(box.width)>static_cast<float>(box.height)*threshold;
    }

    namespace{
        struct MeldUnit{
            std::vector<size_t> tiles;
            float primary_coord=0.0f;
            bool is_sideways=false;
            size_t stack_id=0;
        };
        struct LineData{
            std::vector<MeldUnit> units;
            float avg_secondary=0.0f;
            size_t total_tiles=0;
        };

        std::optional<int> lookup_mahjong_tile(int64_t label){
            if (const auto it=tile_label_map.find(label);
                it!=tile_label_map.end()){
                return it->second;
            }
            if (const auto it=label_map.find(label);it!=label_map.end()){
                return static_cast<int>(it->second.haiClass)*9+
                       static_cast<int>(it->second.num);
            }
            return std::nullopt;
        }

        int seat_from_pos(size_t rel_pos, size_t unit_count){
            if (rel_pos==0){
                return mahjong::SeatType::Kamicha;
            }
            if (rel_pos+1==unit_count){
                return mahjong::SeatType::Shimocha;
            }
            return mahjong::SeatType::Toimen;
        }

        void sort_meld_tiles(std::vector<int>& tiles){
            std::sort(tiles.begin(),tiles.end(),[](int a,int b){
                const int na=mahjong::Tile::to_normal(a);
                const int nb=mahjong::Tile::to_normal(b);
                return na!=nb ? na<nb : a<b;
            });
        }

        bool try_parse_single_meld(const std::vector<MeldUnit>& units,
                                   size_t start,
                                   size_t end,
                                   const std::vector<yolo::obb>& hais,
                                   mahjong::Meld& out_meld){
            size_t total_tiles=0;
            size_t horiz_units=0;
            size_t stacked_units=0;
            size_t back_count=0;
            int sideways_tile=mahjong::Tile::Null;
            size_t sideways_rel_pos=0;
            std::vector<int> face_up;
            face_up.reserve(4);

            const size_t unit_count=end-start;
            for (size_t i=start;i<end;++i){
                const auto& u=units[i];
                total_tiles+=u.tiles.size();
                if (u.is_sideways){
                    ++horiz_units;
                    if (horiz_units==1){
                        sideways_rel_pos=i-start;
                        if (!u.tiles.empty()){
                            if (const auto st=lookup_mahjong_tile(
                                    static_cast<int64_t>(hais[u.tiles.front()].label));
                                st.has_value()){
                                sideways_tile=*st;
                            }
                        }
                    }
                }
                if (u.tiles.size()==2){
                    ++stacked_units;
                }
                for (size_t tile_idx:u.tiles){
                    const auto t=lookup_mahjong_tile(
                        static_cast<int64_t>(hais[tile_idx].label));
                    if (!t.has_value()){
                        ++back_count;
                    }
                    else{
                        face_up.push_back(*t);
                    }
                }
            }

            if (total_tiles==3){
                if (horiz_units!=1||stacked_units!=0||back_count!=0||
                    face_up.size()!=3){
                    return false;
                }
                const int n0=mahjong::Tile::to_normal(face_up[0]);
                const int n1=mahjong::Tile::to_normal(face_up[1]);
                const int n2=mahjong::Tile::to_normal(face_up[2]);
                if (n0==n1&&n1==n2){
                    sort_meld_tiles(face_up);
                    out_meld=mahjong::Meld{
                        mahjong::MeldType::Pon,
                        std::move(face_up),
                        sideways_tile,
                        seat_from_pos(sideways_rel_pos,unit_count)
                    };
                    return true;
                }
                if (n0<27&&n1<27&&n2<27&&
                    (n0/9)==(n1/9)&&(n1/9)==(n2/9)){
                    sort_meld_tiles(face_up);
                    const int s0=mahjong::Tile::to_normal(face_up[0]);
                    const int s1=mahjong::Tile::to_normal(face_up[1]);
                    const int s2=mahjong::Tile::to_normal(face_up[2]);
                    if (s0+1==s1&&s1+1==s2){
                        out_meld=mahjong::Meld{
                            mahjong::MeldType::Chi,
                            std::move(face_up),
                            sideways_tile,
                            mahjong::SeatType::Kamicha
                        };
                        return true;
                    }
                }
                return false;
            }

            if (total_tiles==4){
                if ((stacked_units==1||stacked_units==0)&&
                    horiz_units==1&&back_count==0&&face_up.size()==4){
                    const int n0=mahjong::Tile::to_normal(face_up[0]);
                    if (mahjong::Tile::to_normal(face_up[1])==n0&&
                        mahjong::Tile::to_normal(face_up[2])==n0&&
                        mahjong::Tile::to_normal(face_up[3])==n0){
                        sort_meld_tiles(face_up);
                        const int meld_type=(stacked_units==1)
                            ? mahjong::MeldType::Kakan
                            : mahjong::MeldType::Daiminkan;
                        out_meld=mahjong::Meld{
                            meld_type,
                            std::move(face_up),
                            sideways_tile,
                            seat_from_pos(sideways_rel_pos,unit_count)
                        };
                        return true;
                    }
                    return false;
                }
                if (horiz_units==0&&stacked_units==0&&back_count==2&&
                    face_up.size()==2&&
                    mahjong::Tile::to_normal(face_up[0])==
                        mahjong::Tile::to_normal(face_up[1])){
                    const int normal=mahjong::Tile::to_normal(face_up[0]);
                    if (mahjong::Tile::is_red(face_up[0])&&
                        mahjong::Tile::is_red(face_up[1])){
                        face_up[1]=normal;
                    }
                    std::vector<int> tiles={normal,normal,face_up[0],face_up[1]};
                    sort_meld_tiles(tiles);
                    out_meld=mahjong::Meld{
                        mahjong::MeldType::Ankan,
                        std::move(tiles),
                        mahjong::Tile::Null,
                        mahjong::SeatType::Self
                    };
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
                           std::vector<mahjong::Meld>& row_result){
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
                mahjong::Meld parsed{};
                if (try_parse_single_meld(units,pos,next,hais,parsed)){
                    row_result.push_back(std::move(parsed));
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

    bool ROIContext::convertTo_fuuro(
        size_t index,
        std::vector<mahjong::Meld>& out_melds,
        bool rotated_90){
        out_melds.clear();
        if (index>=hais.size()){
            return false;
        }
        auto group_index=get_slice_index(index,TFind::group);
        if (group_index.size()<3){
            return false;
        }

        const TFind line_axis=rotated_90?TFind::column:TFind::row;
        const TFind stack_axis=rotated_90?TFind::row:TFind::column;
        auto primary_coord=[this,rotated_90](size_t idx){
            return rotated_90?hais[idx].box.center.y:hais[idx].box.center.x;
        };
        auto secondary_coord=[this,rotated_90](size_t idx){
            return rotated_90?hais[idx].box.center.x:hais[idx].box.center.y;
        };

        const float s_thresh=compute_sideways_threshold(group_index,rotated_90);
        std::map<size_t,std::vector<size_t>> raw_lines;
        for (size_t tile_idx:group_index){
            raw_lines[find(tile_idx,line_axis)].push_back(tile_idx);
        }

        std::vector<LineData> base_lines;
        std::vector<LineData> orphan_lines;
        for (const auto& [line_id,line_tiles]:raw_lines){
            (void)line_id;
            LineData line;
            float sum_secondary=0.0f;
            std::map<size_t,std::vector<size_t>> sideways_by_stack;
            for (size_t tile_idx:line_tiles){
                sum_secondary+=secondary_coord(tile_idx);
                if (is_sideways(tile_idx,s_thresh,rotated_90)){
                    sideways_by_stack[find(tile_idx,stack_axis)].push_back(tile_idx);
                }
                else{
                    MeldUnit u;
                    u.tiles={tile_idx};
                    u.primary_coord=primary_coord(tile_idx);
                    u.is_sideways=false;
                    u.stack_id=find(tile_idx,stack_axis);
                    line.units.push_back(std::move(u));
                }
            }
            for (const auto& [stack_id,stiles]:sideways_by_stack){
                if (stiles.size()>2){
                    return false;
                }
                MeldUnit u;
                u.tiles=stiles;
                u.is_sideways=true;
                u.stack_id=stack_id;
                if (stiles.size()==2){
                    const auto t0=lookup_mahjong_tile(
                        static_cast<int64_t>(hais[stiles[0]].label));
                    const auto t1=lookup_mahjong_tile(
                        static_cast<int64_t>(hais[stiles[1]].label));
                    if (!t0.has_value()||!t1.has_value()||
                        mahjong::Tile::to_normal(*t0)!=
                            mahjong::Tile::to_normal(*t1)){
                        return false;
                    }
                    u.primary_coord=(primary_coord(stiles[0])+
                                     primary_coord(stiles[1]))*0.5f;
                }
                else{
                    u.primary_coord=primary_coord(stiles[0]);
                }
                line.units.push_back(std::move(u));
            }
            line.total_tiles=line_tiles.size();
            line.avg_secondary=sum_secondary/static_cast<float>(line_tiles.size());
            if (line.total_tiles==1){
                orphan_lines.push_back(std::move(line));
            }
            else{
                base_lines.push_back(std::move(line));
            }
        }

        if (base_lines.empty()){
            return false;
        }

        for (const auto& orphan:orphan_lines){
            if (orphan.units.size()!=1||orphan.units[0].tiles.size()!=1||
                !orphan.units[0].is_sideways){
                return false;
            }
            const size_t orphan_tile=orphan.units[0].tiles[0];
            const auto orphan_t=lookup_mahjong_tile(
                static_cast<int64_t>(hais[orphan_tile].label));
            if (!orphan_t.has_value()){
                return false;
            }
            bool merged=false;
            for (auto& base:base_lines){
                for (auto& u:base.units){
                    if (u.is_sideways&&u.tiles.size()==1&&
                        u.stack_id==orphan.units[0].stack_id){
                        const auto base_t=lookup_mahjong_tile(
                            static_cast<int64_t>(hais[u.tiles[0]].label));
                        if (base_t.has_value()&&
                            mahjong::Tile::to_normal(*base_t)==
                                mahjong::Tile::to_normal(*orphan_t)){
                            u.tiles.push_back(orphan_tile);
                            u.primary_coord=(u.primary_coord+orphan.units[0].primary_coord)*0.5f;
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
                return false;
            }
        }

        std::sort(base_lines.begin(),base_lines.end(),
                  [](const LineData& a,const LineData& b){
                      return a.avg_secondary<b.avg_secondary;
                  });

        std::vector<mahjong::Meld> result;
        for (auto& line:base_lines){
            std::sort(line.units.begin(),line.units.end(),
                      [](const MeldUnit& a,const MeldUnit& b){
                          return a.primary_coord<b.primary_coord;
                      });
            std::vector<bool> failed(line.units.size()+1,false);
            std::vector<mahjong::Meld> line_result;
            if (!partition_row(line.units,0,hais,failed,line_result)){
                return false;
            }
            result.insert(result.end(),
                          std::make_move_iterator(line_result.begin()),
                          std::make_move_iterator(line_result.end()));
        }
        out_melds=std::move(result);
        return !out_melds.empty();
    }

    std::vector<agariCalculator::fuuro> ROIContext::convertTo_fuuro(
        size_t index,
        bool rotated_90){
        std::vector<mahjong::Meld> melds;
        if (!convertTo_fuuro(index,melds,rotated_90)){
            return {};
        }
        std::vector<agariCalculator::fuuro> result;
        result.reserve(melds.size());
        for (const auto& m:melds){
            if (m.tiles.empty()){
                return {};
            }
            const int base=mahjong::Tile::to_normal(m.tiles.front());
            const agariCalculator::hai start_hai{
                static_cast<uint8_t>(base%9),
                static_cast<uint8_t>(base/9)
            };
            agariCalculator::fuuro_sig sig=agariCalculator::fuuro_sig::chi;
            switch (m.type){
                case mahjong::MeldType::Chi:
                    sig=agariCalculator::fuuro_sig::chi;
                    break;
                case mahjong::MeldType::Pon:
                    sig=agariCalculator::fuuro_sig::pon;
                    break;
                case mahjong::MeldType::Daiminkan:
                case mahjong::MeldType::Kakan:
                    sig=agariCalculator::fuuro_sig::kang;
                    break;
                case mahjong::MeldType::Ankan:
                    sig=agariCalculator::fuuro_sig::ankang;
                    break;
                default:
                    return {};
            }
            result.push_back(agariCalculator::fuuro{start_hai,sig});
        }
        return result;
    }

    std::vector<agariCalculator::hai> ROIContext::convertTo_hand_hais(
        size_t index,
        std::optional<agariCalculator::hai>* agari_hai,
        bool rotated_90){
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
        const TFind line_axis=rotated_90?TFind::column:TFind::row;
        if (get_count(index,line_axis)!=group_index.size()){
            return {};
        }

        const float s_thresh=compute_sideways_threshold(group_index,rotated_90);
        std::sort(group_index.begin(),group_index.end(),
                  [this,rotated_90](size_t a,size_t b){
                      return rotated_90
                          ? (hais[a].box.center.y<hais[b].box.center.y)
                          : (hais[a].box.center.x<hais[b].box.center.x);
                  });

        std::vector<agariCalculator::hai> result;
        result.reserve(group_index.size());
        size_t sideways_count=0;
        std::optional<agariCalculator::hai> detected_agari=std::nullopt;
        for (size_t tile_idx:group_index){
            const auto it=label_map.find(static_cast<int64_t>(hais[tile_idx].label));
            if (it==label_map.end()){
                return {};
            }
            if (is_sideways(tile_idx,s_thresh,rotated_90)){
                ++sideways_count;
                if (sideways_count>1){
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

    std::vector<agariCalculator::hai> ROIContext::convertTo_waiting_hand_hais(
        size_t index,
        bool rotated_90){
        if (index>=hais.size()){
            return {};
        }
        auto group_index=get_slice_index(index,TFind::group);
        if (group_index.empty()||group_index.size()>13||
            group_index.size()%3!=1){
            return {};
        }
        const TFind line_axis=rotated_90?TFind::column:TFind::row;
        if (get_count(index,line_axis)!=group_index.size()){
            return {};
        }

        const float s_thresh=compute_sideways_threshold(group_index,rotated_90);
        std::sort(group_index.begin(),group_index.end(),
                  [this,rotated_90](size_t a,size_t b){
                      return rotated_90
                          ? (hais[a].box.center.y<hais[b].box.center.y)
                          : (hais[a].box.center.x<hais[b].box.center.x);
                  });

        std::vector<agariCalculator::hai> result;
        result.reserve(group_index.size());
        for (size_t tile_idx:group_index){
            const auto it=label_map.find(static_cast<int64_t>(hais[tile_idx].label));
            if (it==label_map.end()||
                is_sideways(tile_idx,s_thresh,rotated_90)){
                return {};
            }
            result.push_back(it->second);
        }
        return result;
    }

    namespace {
        struct WallLineSeed {
            cv::Point2f origin;
            cv::Point2f u;
            cv::Point2f v;
        };

        struct ProjTile {
            size_t idx = 0;
            float t = 0.0f;
            float perp = 0.0f;
            float su = 1.0f;
            float sv = 1.0f;
        };

        float extent_along(const cv::RotatedRect& box, const cv::Point2f& unit_dir) {
            cv::Point2f pts[4];
            box.points(pts);
            float min_proj = pts[0].dot(unit_dir);
            float max_proj = min_proj;
            for (int i = 1; i < 4; ++i) {
                const float proj = pts[i].dot(unit_dir);
                min_proj = std::min(min_proj, proj);
                max_proj = std::max(max_proj, proj);
            }
            return std::max(1.0f, max_proj - min_proj);
        }

        float tile_scale(const cv::RotatedRect& box) {
            return std::sqrt(std::max(1.0f, box.size.width * box.size.height));
        }

        float median_value(std::vector<float> vals) {
            if (vals.empty()) {
                return 1.0f;
            }
            std::sort(vals.begin(), vals.end());
            const size_t n = vals.size();
            if (n % 2 == 1) {
                return vals[n / 2];
            }
            return 0.5f * (vals[n / 2 - 1] + vals[n / 2]);
        }

        bool fit_pca_line(const std::vector<cv::Point2f>& pts,
                          cv::Point2f& out_mean,
                          cv::Point2f& out_u,
                          const cv::Point2f& ref_u) {
            if (pts.size() < 2) {
                return false;
            }
            cv::Point2f mean(0.0f, 0.0f);
            for (const auto& p : pts) {
                mean += p;
            }
            mean *= (1.0f / static_cast<float>(pts.size()));

            float cxx = 0.0f;
            float cyy = 0.0f;
            float cxy = 0.0f;
            for (const auto& p : pts) {
                const float dx = p.x - mean.x;
                const float dy = p.y - mean.y;
                cxx += dx * dx;
                cyy += dy * dy;
                cxy += dx * dy;
            }
            if (cxx + cyy < 1e-6f) {
                return false;
            }
            const float theta = 0.5f * std::atan2(2.0f * cxy, cxx - cyy);
            cv::Point2f dir(std::cos(theta), std::sin(theta));
            if (dir.dot(ref_u) < 0.0f) {
                dir = -dir;
            }
            out_mean = mean;
            out_u = dir;
            return true;
        }

        std::vector<std::vector<ProjTile>> collect_and_segment(
            const std::vector<yolo::obb>& hais,
            const std::vector<size_t>& active_indices,
            const cv::Point2f& origin,
            const cv::Point2f& u) {
            const cv::Point2f v(-u.y, u.x);
            std::vector<ProjTile> inliers;
            inliers.reserve(active_indices.size());
            for (size_t idx : active_indices) {
                const cv::Point2f rel = hais[idx].box.center - origin;
                const float perp = rel.dot(v);
                const float sv = extent_along(hais[idx].box, v);
                if (std::abs(perp) <= 0.50f * sv) {
                    inliers.push_back(ProjTile{
                        idx,
                        rel.dot(u),
                        perp,
                        extent_along(hais[idx].box, u),
                        sv,
                    });
                }
            }
            if (inliers.empty()) {
                return {};
            }
            std::sort(inliers.begin(), inliers.end(),
                      [](const ProjTile& lhs, const ProjTile& rhs) {
                          return lhs.t < rhs.t;
                      });

            std::vector<std::vector<ProjTile>> segments;
            segments.emplace_back();
            segments.back().push_back(inliers.front());
            for (size_t i = 1; i < inliers.size(); ++i) {
                const ProjTile& prev = segments.back().back();
                const ProjTile& curr = inliers[i];
                const float avg_u = 0.5f * (prev.su + curr.su);
                const float edge_gap = (curr.t - prev.t) - avg_u;
                const float scale_ratio_v =
                    std::max(prev.sv, curr.sv) / std::min(prev.sv, curr.sv);
                const float scale_ratio_u =
                    std::max(prev.su, curr.su) / std::min(prev.su, curr.su);
                if (edge_gap > 3.8f * avg_u || scale_ratio_v > 1.65f ||
                    scale_ratio_u > 1.75f) {
                    segments.emplace_back();
                }
                segments.back().push_back(curr);
            }
            return segments;
        }
    }  // namespace

    const std::vector<yolo::obb> ROIContext::dora_indicator_finder() {
        if (hais.empty()) {
            return {};
        }

        std::vector<bool> is_face(hais.size(), false);
        std::vector<bool> is_back(hais.size(), false);
        for (size_t i = 0; i < hais.size(); ++i) {
            is_face[i] =
                (label_map.find(static_cast<int64_t>(hais[i].label)) != label_map.end());
            is_back[i] = !is_face[i];
        }

        std::vector<bool> excluded(hais.size(), false);
        std::vector<bool> visited_root(hais.size(), false);
        for (size_t i = 0; i < hais.size(); ++i) {
            const size_t root = find(i, TFind::group);
            if (visited_root[root]) {
                continue;
            }
            visited_root[root] = true;
            const auto group = get_slice_index(root, TFind::group);
            const bool is_fuuro =
                !convertTo_fuuro(root, false).empty() ||
                !convertTo_fuuro(root, true).empty();
            const bool is_large_hand =
                group.size() >= 7 &&
                (!convertTo_hand_hais(root, nullptr, false).empty() ||
                 !convertTo_hand_hais(root, nullptr, true).empty() ||
                 !convertTo_waiting_hand_hais(root, false).empty() ||
                 !convertTo_waiting_hand_hais(root, true).empty());
            if (is_fuuro || is_large_hand) {
                for (size_t idx : group) {
                    excluded[idx] = true;
                }
            }
        }

        std::vector<size_t> active_indices;
        std::vector<size_t> active_backs;
        size_t active_face_count = 0;
        active_indices.reserve(hais.size());
        for (size_t i = 0; i < hais.size(); ++i) {
            if (excluded[i] || hais[i].box.size.width <= 0.0f ||
                hais[i].box.size.height <= 0.0f) {
                continue;
            }
            active_indices.push_back(i);
            if (is_back[i]) {
                active_backs.push_back(i);
            } else {
                ++active_face_count;
            }
        }
        if (active_backs.size() < 2 || active_face_count == 0) {
            return {};
        }

        bool has_best = false;
        float best_score = 0.0f;
        std::vector<size_t> best_run;

        auto score_segment = [&](const std::vector<ProjTile>& seg,
                                 const cv::Point2f& seg_origin,
                                 const cv::Point2f& seg_u,
                                 const cv::Point2f& seg_v) {
            std::vector<cv::Point2f> back_pts;
            std::vector<float> back_us;
            int total_seg_backs = 0;
            float sum_norm_perp = 0.0f;
            for (const auto& pt : seg) {
                sum_norm_perp +=
                    std::abs((hais[pt.idx].box.center - seg_origin).dot(seg_v)) / pt.sv;
                if (is_back[pt.idx]) {
                    ++total_seg_backs;
                    back_pts.push_back(hais[pt.idx].box.center);
                    back_us.push_back(pt.su);
                }
            }
            if (total_seg_backs < 2) {
                return;
            }
            const float mean_norm_perp =
                sum_norm_perp / static_cast<float>(seg.size());

            cv::Point2f b_mean = seg_origin;
            cv::Point2f b_u = seg_u;
            fit_pca_line(back_pts, b_mean, b_u, seg_u);
            const cv::Point2f b_v(-b_u.y, b_u.x);
            float min_bt = back_pts.front().dot(b_u);
            float max_bt = min_bt;
            for (size_t k = 1; k < back_pts.size(); ++k) {
                const float bt = back_pts[k].dot(b_u);
                min_bt = std::min(min_bt, bt);
                max_bt = std::max(max_bt, bt);
            }
            const float back_span = max_bt - min_bt;
            float sum_back_u = 0.0f;
            for (const auto& pt : seg) {
                if (is_back[pt.idx]) {
                    sum_back_u += extent_along(hais[pt.idx].box, b_u);
                }
            }
            const float mean_back_u =
                sum_back_u / static_cast<float>(total_seg_backs);
            const float slope_tol =
                (back_span >= 3.0f * mean_back_u) ? 0.03f : 0.08f;

            size_t i = 0;
            while (i < seg.size()) {
                if (!is_face[seg[i].idx]) {
                    ++i;
                    continue;
                }
                size_t l = i;
                size_t r = i;
                while (r + 1 < seg.size() && is_face[seg[r + 1].idx]) {
                    const float avg_u = 0.5f * (seg[r].su + seg[r + 1].su);
                    const float edge_gap = (seg[r + 1].t - seg[r].t) - avg_u;
                    const float perp_diff = std::abs(seg[r + 1].perp - seg[r].perp);
                    if (edge_gap <= 0.65f * avg_u &&
                        perp_diff <= 0.45f * std::min(seg[r].sv, seg[r + 1].sv)) {
                        ++r;
                    } else {
                        break;
                    }
                }
                i = r + 1;

                const size_t run_len = r - l + 1;
                if (run_len < 1 || run_len > 5) {
                    continue;
                }

                size_t left_backs = 0;
                if (l > 0 && is_back[seg[l - 1].idx]) {
                    size_t k = l;
                    while (k > 0 && is_back[seg[k - 1].idx]) {
                        ++left_backs;
                        --k;
                    }
                }
                size_t right_backs = 0;
                if (r + 1 < seg.size() && is_back[seg[r + 1].idx]) {
                    size_t k = r + 1;
                    while (k < seg.size() && is_back[seg[k].idx]) {
                        ++right_backs;
                        ++k;
                    }
                }

                if (left_backs == 0 && l != 0) {
                    continue;
                }
                if (right_backs == 0 && r + 1 != seg.size()) {
                    continue;
                }

                const bool double_sided = (left_backs >= 1 && right_backs >= 1);
                const bool left_clamped =
                    (left_backs >= 2 && right_backs == 0 && r + 1 == seg.size());
                const bool right_clamped =
                    (right_backs >= 2 && left_backs == 0 && l == 0);
                if (!double_sided && !left_clamped && !right_clamped) {
                    continue;
                }

                // Slanted Ankan guard: reject [back, X, X, back] where X == X.
                if (seg.size() == 4 && left_backs == 1 && right_backs == 1 &&
                    run_len == 2) {
                    const auto& h0 =
                        label_map.at(static_cast<int64_t>(hais[seg[l].idx].label));
                    const auto& h1 =
                        label_map.at(static_cast<int64_t>(hais[seg[l + 1].idx].label));
                    if (agariCalculator::hai_equal(h0, h1)) {
                        continue;
                    }
                }

                std::vector<size_t> flanking_back_positions;
                flanking_back_positions.reserve(left_backs + right_backs);
                for (size_t k = l - left_backs; k < l; ++k) {
                    flanking_back_positions.push_back(k);
                }
                for (size_t k = r + 1; k <= r + right_backs; ++k) {
                    flanking_back_positions.push_back(k);
                }

                bool geom_ok = true;
                for (size_t k = l; k <= r; ++k) {
                    const cv::Point2f& c = hais[seg[k].idx].box.center;
                    const float perp_from_backs = std::abs((c - b_mean).dot(b_v));
                    float min_back_dist = std::hypot(
                        c.x - hais[seg[flanking_back_positions.front()].idx].box.center.x,
                        c.y - hais[seg[flanking_back_positions.front()].idx].box.center.y);
                    for (size_t m = 1; m < flanking_back_positions.size(); ++m) {
                        const cv::Point2f& bc =
                            hais[seg[flanking_back_positions[m]].idx].box.center;
                        min_back_dist =
                            std::min(min_back_dist, std::hypot(c.x - bc.x, c.y - bc.y));
                    }
                    const float bv_extent = extent_along(hais[seg[k].idx].box, b_v);
                    if (perp_from_backs > 0.55f * bv_extent + slope_tol * min_back_dist) {
                        geom_ok = false;
                        break;
                    }
                }
                if (!geom_ok) {
                    continue;
                }

                std::vector<float> flanking_aspects;
                flanking_aspects.reserve(flanking_back_positions.size());
                for (size_t pos : flanking_back_positions) {
                    flanking_aspects.push_back(seg[pos].su / seg[pos].sv);
                }
                const float ref_aspect = median_value(flanking_aspects);

                float sum_conf = 0.0f;
                for (size_t k = l; k <= r; ++k) {
                    const float aspect_k = seg[k].su / seg[k].sv;
                    if (std::max(aspect_k / ref_aspect, ref_aspect / aspect_k) > 1.65f) {
                        geom_ok = false;
                        break;
                    }
                    float ref_sv = 1.0f;
                    if (double_sided) {
                        const ProjTile& lb = seg[l - 1];
                        const ProjTile& rb = seg[r + 1];
                        const float denom = rb.t - lb.t;
                        float alpha = 0.5f;
                        if (denom > 1e-3f) {
                            alpha = std::clamp((seg[k].t - lb.t) / denom, 0.0f, 1.0f);
                        }
                        ref_sv = (1.0f - alpha) * lb.sv + alpha * rb.sv;
                    } else if (left_backs > 0) {
                        ref_sv = seg[l - 1].sv;
                    } else {
                        ref_sv = seg[r + 1].sv;
                    }
                    if (std::max(seg[k].sv / ref_sv, ref_sv / seg[k].sv) > 1.65f) {
                        geom_ok = false;
                        break;
                    }
                    sum_conf += hais[seg[k].idx].conf;
                }
                if (!geom_ok) {
                    continue;
                }

                float left_gap_norm = 0.0f;
                if (left_backs > 0) {
                    const float avg_u = 0.5f * (seg[l - 1].su + seg[l].su);
                    left_gap_norm = ((seg[l].t - seg[l - 1].t) - avg_u) / avg_u;
                }
                float right_gap_norm = 0.0f;
                if (right_backs > 0) {
                    const float avg_u = 0.5f * (seg[r].su + seg[r + 1].su);
                    right_gap_norm = ((seg[r + 1].t - seg[r].t) - avg_u) / avg_u;
                }
                const float mean_conf = sum_conf / static_cast<float>(run_len);

                const float score =
                    (double_sided ? 100.0f : 0.0f) +
                    12.0f * static_cast<float>(std::min(total_seg_backs, 12)) -
                    6.0f * (left_backs > 0 ? std::max(0.0f, left_gap_norm) : 0.0f) -
                    6.0f * (right_backs > 0 ? std::max(0.0f, right_gap_norm) : 0.0f) -
                    20.0f * mean_norm_perp + 4.0f * mean_conf +
                    1.0f * static_cast<float>(run_len);

                if (!has_best || score > best_score) {
                    has_best = true;
                    best_score = score;
                    best_run.clear();
                    best_run.reserve(run_len);
                    for (size_t k = l; k <= r; ++k) {
                        best_run.push_back(seg[k].idx);
                    }
                }
            }
        };

        auto evaluate_line_hypothesis = [&](const cv::Point2f& origin,
                                            const cv::Point2f& u) {
            const auto initial_segments =
                collect_and_segment(hais, active_indices, origin, u);
            for (const auto& seg : initial_segments) {
                int backs = 0;
                int faces = 0;
                std::vector<cv::Point2f> pts;
                pts.reserve(seg.size());
                for (const auto& pt : seg) {
                    if (is_back[pt.idx]) {
                        ++backs;
                    } else {
                        ++faces;
                    }
                    pts.push_back(hais[pt.idx].box.center);
                }
                if (backs < 2 || faces < 1) {
                    continue;
                }

                cv::Point2f pca_mean = origin;
                cv::Point2f pca_u = u;
                fit_pca_line(pts, pca_mean, pca_u, u);
                const cv::Point2f pca_v(-pca_u.y, pca_u.x);
                const auto refined_segments =
                    collect_and_segment(hais, active_indices, pca_mean, pca_u);
                for (const auto& rseg : refined_segments) {
                    int r_backs = 0;
                    int r_faces = 0;
                    for (const auto& pt : rseg) {
                        if (is_back[pt.idx]) {
                            ++r_backs;
                        } else {
                            ++r_faces;
                        }
                    }
                    if (r_backs >= 2 && r_faces >= 1) {
                        score_segment(rseg, pca_mean, pca_u, pca_v);
                    }
                }
            }
        };

        std::vector<WallLineSeed> accepted_seeds;
        for (size_t ia = 0; ia < active_backs.size(); ++ia) {
            const size_t a = active_backs[ia];
            const float sa = tile_scale(hais[a].box);
            for (size_t ib = ia + 1; ib < active_backs.size(); ++ib) {
                const size_t b = active_backs[ib];
                const float sb = tile_scale(hais[b].box);
                const cv::Point2f d_vec = hais[b].box.center - hais[a].box.center;
                const float dist = std::hypot(d_vec.x, d_vec.y);
                if (dist < 0.45f * std::min(sa, sb) ||
                    dist > 18.0f * std::max(sa, sb) ||
                    std::max(sa, sb) / std::min(sa, sb) > 3.0f) {
                    continue;
                }
                cv::Point2f u = d_vec * (1.0f / dist);
                if (u.x < 0.0f || (u.x == 0.0f && u.y < 0.0f)) {
                    u = -u;
                }
                const cv::Point2f v(-u.y, u.x);

                bool duplicate = false;
                for (const auto& prev : accepted_seeds) {
                    if (std::abs(u.dot(prev.u)) > 0.996f &&
                        std::abs((hais[a].box.center - prev.origin).dot(prev.v)) <
                            0.30f * std::min(sa, sb)) {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) {
                    continue;
                }
                accepted_seeds.push_back(WallLineSeed{hais[a].box.center, u, v});
                evaluate_line_hypothesis(hais[a].box.center, u);
            }
        }

        if (!has_best) {
            return {};
        }
        std::vector<yolo::obb> result;
        result.reserve(best_run.size());
        for (size_t idx : best_run) {
            result.push_back(hais[idx]);
        }
        return result;
    }
}

