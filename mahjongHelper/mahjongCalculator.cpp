#include "backend/InferBackend.hpp"
#include "YOLO/preprocess.hpp"
#include "YOLO/decode.hpp"
#include "third-party/mahjong-cpp/src/mahjong/mahjong.hpp"
#include "detectROI.hpp"
#include "tile_tracker.hpp"

#ifdef ON_BOARD

#include "OLEDDriver/SSD1306.hpp"
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <linux/i2c.h>
#include <linux/i2c-dev.h>
#include <mutex>
#include <queue>

#endif

#ifdef XWINDOW_FORWARD

#include <opencv2/highgui.hpp>

#endif

#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>
#include <string>
#include <csignal>
#include <cstdlib>

namespace{
constexpr const char* I2C_BUS="/dev/i2c-7";
constexpr const uint8_t PCF_chip=0x20;
constexpr uint8_t kJoyLeft=0x01;
constexpr uint8_t kJoyUp=0x02;
constexpr uint8_t kJoyDown=0x04;
constexpr uint8_t kJoyRight=0x08;
constexpr const char* default_camera="/dev/video0";

volatile sig_atomic_t is_running=1;
void handler(int sig){
    (void)sig;
    is_running=0;
    return;
}

int obbmap(const yolo::obb &hai){
    const auto it=mahjongROI::tile_label_map.find(hai.label);
    return (it==mahjongROI::tile_label_map.end())?-1:it->second;
}

int fuurosig2meldtype(const agariCalculator::fuuro &ori){
    int type;
    switch (ori.sig){
        case agariCalculator::fuuro_sig::chi: type=mahjong::MeldType::Chi;break;
        case agariCalculator::fuuro_sig::pon: type=mahjong::MeldType::Pon;break;
        case agariCalculator::fuuro_sig::kang: type=mahjong::MeldType::Kakan; break;
        case agariCalculator::fuuro_sig::ankang: type=mahjong::MeldType::Ankan; break;
    }
    return type;
}

constexpr int kMaxMissFrames=10;

struct CachedHeqie{
    bool valid=false;
    int miss_frames=0;
    int cur_shanten=0;
    int cur_turn=1;
    bool is_discard_turn=false;
    std::vector<mahjong::ExpectedScoreCalculator::Stat> stats;
};

int sum_ukeire(const std::vector<std::tuple<int,int>> &tiles){
    int total=0;
    for (const auto &[tile,remain]:tiles){
        (void)tile;
        total+=remain;
    }
    return total;
}

void sort_heqie_stats(std::vector<mahjong::ExpectedScoreCalculator::Stat> &stats,int cur_turn){
    auto has_dp=[cur_turn](const mahjong::ExpectedScoreCalculator::Stat &st){
        return !st.exp_score.empty()&&cur_turn>=0&&
               cur_turn<static_cast<int>(st.exp_score.size());
    };
    std::stable_sort(stats.begin(),stats.end(),
        [&](const auto &a,const auto &b){
            const bool da=has_dp(a);
            const bool db=has_dp(b);
            if (da!=db) return da;
            if (da){
                const double ea=a.exp_score[cur_turn];
                const double eb=b.exp_score[cur_turn];
                if (std::abs(ea-eb)>1e-6) return ea>eb;
            }
            if (a.shanten!=b.shanten) return a.shanten<b.shanten;
            const int ua=sum_ukeire(a.necessary_tiles);
            const int ub=sum_ukeire(b.necessary_tiles);
            if (ua!=ub) return ua>ub;
            return a.tile<b.tile;
        });
}

#if defined(ON_BOARD) || defined(XWINDOW_FORWARD)
const char* wind_short(int wind){
    switch (wind){
        case mahjong::Tile::East: return "E";
        case mahjong::Tile::South: return "S";
        case mahjong::Tile::West: return "W";
        case mahjong::Tile::North: return "N";
        default: return "?";
    }
}

const char* wind_name(int wind){
    switch (wind){
        case mahjong::Tile::East: return "East";
        case mahjong::Tile::South: return "South";
        case mahjong::Tile::West: return "West";
        case mahjong::Tile::North: return "North";
        default: return "?";
    }
}

std::string format_shanten_short(int shanten){
    return (shanten<0)?"WIN":std::to_string(shanten);
}
#endif

#ifdef ON_BOARD
int cycle_wind(int wind,int delta){
    int offset=(wind>=mahjong::Tile::East&&wind<=mahjong::Tile::North)
        ?(wind-mahjong::Tile::East):0;
    return mahjong::Tile::East+((offset+delta)%4+4)%4;
}

void draw_oled_row(oled::SSD1306 &screen,int row,const std::string &text,bool inverted=false){
    const std::string clipped=text.substr(0,21);
    if (inverted){
        screen.fillRect(0,row*8,oled::SSD1306::kWidth,8,true);
        screen.drawText(1,row*8,clipped,1,false);
    }
    else{
        screen.drawText(1,row*8,clipped,1,true);
    }
}

void render_oled(oled::SSD1306 &screen,
                 int ui_page,
                 int selected_cand,
                 int cfg_cursor,
                 const mahjong::RoundState &r_st,
                 const mahjong::TableState &t_st,
                 const mahjong::PlayerState &p_st,
                 const CachedHeqie &cached){
    screen.clear();
    if (ui_page==1){
        draw_oled_row(screen,0,"[CONFIG] L/R:Edit",true);
        const std::array<std::string,5> items={
            std::string("Round Wind: ")+wind_name(r_st.round_wind),
            std::string("Seat Wind:  ")+wind_name(p_st.seat_wind),
            "Honba:      "+std::to_string(r_st.honba),
            "Kyotaku:    "+std::to_string(t_st.kyotaku),
            "< Back to Heqie >"
        };
        for (int i=0;i<5;++i){
            draw_oled_row(screen,i+1,items[i],i==cfg_cursor);
        }
        draw_oled_row(screen,7,"U/D:Move  L/R:Set",false);
        screen.display();
        return;
    }

    std::string header=std::string(wind_short(r_st.round_wind))+"/"+wind_short(p_st.seat_wind)+
                       " H"+std::to_string(r_st.honba)+" R"+std::to_string(t_st.kyotaku);
    if (cached.valid&&!cached.stats.empty()){
        header+=" T"+std::to_string(cached.cur_turn)+" SH:"+format_shanten_short(cached.cur_shanten);
    }
    else{
        header+=" -- WAIT";
    }
    draw_oled_row(screen,0,header,true);

    if (!cached.valid||cached.stats.empty()){
        draw_oled_row(screen,2,"Waiting hand...",false);
        draw_oled_row(screen,4,"L/R: Config",false);
        draw_oled_row(screen,5,"U/D: Select Cut",false);
        screen.display();
        return;
    }

    const int shown=static_cast<int>(std::min<size_t>(3,cached.stats.size()));
    const int cur=std::clamp(selected_cand,0,shown-1);
    for (int k=0;k<shown;++k){
        const auto &st=cached.stats[k];
        const std::string tile_str=cached.is_discard_turn
            ?std::string(mahjong::Tile::name(st.tile)):"13T";
        const int total_uke=sum_ukeire(st.necessary_tiles);
        const bool has_dp=(!st.exp_score.empty()&&cached.cur_turn>=0&&
                           cached.cur_turn<static_cast<int>(st.exp_score.size()));
        const std::string exp_str=has_dp
            ?("E"+std::to_string(std::lround(st.exp_score[cached.cur_turn])))
            :" -- ";
        std::string line=tile_str+" S"+format_shanten_short(st.shanten)+" "+exp_str+" "+
                         std::to_string(st.necessary_tiles.size())+"/"+std::to_string(total_uke);
        if (line.size()>21&&has_dp){
            line=tile_str+" S"+format_shanten_short(st.shanten)+" "+
                 std::to_string(std::lround(st.exp_score[cached.cur_turn]))+" "+
                 std::to_string(st.necessary_tiles.size())+"/"+std::to_string(total_uke);
        }
        draw_oled_row(screen,1+k,line,k==cur);
    }

    const auto &sel=cached.stats[cur];
    const int sel_uke=sum_ukeire(sel.necessary_tiles);
    std::string in_header="In("+std::to_string(sel.necessary_tiles.size())+"/"+
                          std::to_string(sel_uke)+")";
    if (!sel.win_prob.empty()&&cached.cur_turn>=0&&
        cached.cur_turn<static_cast<int>(sel.win_prob.size())){
        in_header+=" W:"+std::to_string(std::lround(sel.win_prob[cached.cur_turn]*100.0))+"%";
    }
    draw_oled_row(screen,4,in_header,false);

    const size_t total_kinds=sel.necessary_tiles.size();
    const bool truncated=(total_kinds>15);
    const size_t show_items=truncated?14:total_kinds;
    for (int row=0;row<3;++row){
        std::string uke_line;
        for (int col=0;col<5;++col){
            const size_t idx=static_cast<size_t>(row*5+col);
            std::string token;
            if (idx<show_items){
                const auto &[t,rem]=sel.necessary_tiles[idx];
                token=std::string(mahjong::Tile::name(t))+std::to_string(rem);
            }
            else if (truncated&&idx==14){
                token="+"+std::to_string(total_kinds-14);
            }
            else{
                break;
            }
            if (!uke_line.empty()) uke_line+=" ";
            uke_line+=token;
        }
        if (!uke_line.empty()){
            draw_oled_row(screen,5+row,uke_line,false);
        }
    }
    screen.display();
}
#endif

#ifdef XWINDOW_FORWARD
void render_xwindow(cv::Mat &raw,
                    double scale,
                    const std::vector<yolo::obb> &tracked_boxes,
                    const std::vector<bool> &is_hand_box,
                    const std::vector<bool> &is_fuuro_box,
                    const std::vector<yolo::obb> &dora_indicators,
                    const mahjong::RoundState &r_st,
                    const mahjong::TableState &t_st,
                    const mahjong::PlayerState &p_st,
                    const CachedHeqie &cached){
    if (raw.empty()) return;
    const double inv_scale=(scale>1e-6)?(1.0/scale):1.0;
    const int best_cut=(cached.valid&&cached.is_discard_turn&&!cached.stats.empty())
        ?cached.stats[0].tile:-1;

    auto is_dora_box=[&](const yolo::obb &box){
        for (const auto &d:dora_indicators){
            if (box.label==d.label&&cv::norm(box.box.center-d.box.center)<5.0f){
                return true;
            }
        }
        return false;
    };

    for (size_t i=0;i<tracked_boxes.size();++i){
        const auto &box=tracked_boxes[i];
        cv::Rect r=box.box.boundingRect();
        r.x=static_cast<int>(std::lround(r.x*inv_scale));
        r.y=static_cast<int>(std::lround(r.y*inv_scale));
        r.width=static_cast<int>(std::lround(r.width*inv_scale));
        r.height=static_cast<int>(std::lround(r.height*inv_scale));
        r&=cv::Rect(0,0,raw.cols,raw.rows);
        if (r.width<=0||r.height<=0) continue;

        const int mapped=obbmap(box);
        std::string label_text=(mapped>=0)
            ?std::string(mahjong::Tile::name(mapped)):"back";
        cv::Scalar color(200,180,120);
        int thickness=1;
        if (i<is_hand_box.size()&&is_hand_box[i]){
            if (best_cut>=0&&mapped==best_cut){
                color=cv::Scalar(255,0,255);
                thickness=3;
                label_text+=" [CUT]";
            }
            else{
                color=cv::Scalar(0,220,0);
                thickness=2;
                label_text+=" [H]";
            }
        }
        else if (i<is_fuuro_box.size()&&is_fuuro_box[i]){
            color=cv::Scalar(0,165,255);
            thickness=2;
            label_text+=" [F]";
        }
        else if (is_dora_box(box)){
            color=cv::Scalar(0,255,255);
            thickness=2;
            label_text+=" [D]";
        }
        cv::rectangle(raw,r,color,thickness);
        const int text_y=std::max(14,r.y-4);
        cv::putText(raw,label_text,cv::Point(r.x,text_y),
                    cv::FONT_HERSHEY_SIMPLEX,0.45,color,1,cv::LINE_AA);
    }

    std::vector<std::pair<std::string,cv::Scalar>> panel_lines;
    std::string status_line=std::string("Round:")+wind_name(r_st.round_wind)+
                            "  Seat:"+wind_name(p_st.seat_wind)+
                            "  Honba:"+std::to_string(r_st.honba)+
                            "  Kyotaku:"+std::to_string(t_st.kyotaku);
    if (cached.valid&&!cached.stats.empty()){
        status_line+=" | T"+std::to_string(cached.cur_turn)+
                     " | Sh:"+format_shanten_short(cached.cur_shanten);
    }
    else{
        status_line+=" | Waiting hand...";
    }
    panel_lines.emplace_back(status_line,cv::Scalar(255,255,0));

    if (cached.valid&&!cached.stats.empty()){
        const size_t shown=std::min<size_t>(3,cached.stats.size());
        for (size_t k=0;k<shown;++k){
            const auto &st=cached.stats[k];
            const std::string action=cached.is_discard_turn
                ?("Cut "+std::string(mahjong::Tile::name(st.tile))):"13T";
            const bool has_dp=(!st.exp_score.empty()&&cached.cur_turn>=0&&
                               cached.cur_turn<static_cast<int>(st.exp_score.size()));
            std::string exp_str="--";
            std::string win_str="--";
            if (has_dp){
                exp_str=std::to_string(std::lround(st.exp_score[cached.cur_turn]));
                std::ostringstream oss;
                oss<<std::fixed<<std::setprecision(1)
                   <<(st.win_prob[cached.cur_turn]*100.0)<<"%";
                win_str=oss.str();
            }
            const int total_uke=sum_ukeire(st.necessary_tiles);
            std::string cand_line="#"+std::to_string(k+1)+" "+action+
                                  " | Sh:"+format_shanten_short(st.shanten)+
                                  " | Exp:"+exp_str+" | Win:"+win_str+
                                  " | In:"+std::to_string(st.necessary_tiles.size())+
                                  "/"+std::to_string(total_uke);
            const cv::Scalar cand_color=(k==0)
                ?cv::Scalar(0,255,255):cv::Scalar(240,240,240);
            panel_lines.emplace_back(cand_line,cand_color);

            std::string uke_line="   In:";
            for (const auto &[t,rem]:st.necessary_tiles){
                const std::string tok=" "+std::string(mahjong::Tile::name(t))+
                                      ":"+std::to_string(rem);
                if (uke_line.size()+tok.size()>68&&uke_line.size()>6){
                    panel_lines.emplace_back(uke_line,cv::Scalar(200,230,200));
                    uke_line="     "+tok;
                }
                else{
                    uke_line+=tok;
                }
            }
            if (st.necessary_tiles.empty()){
                uke_line+=" none";
            }
            panel_lines.emplace_back(uke_line,cv::Scalar(200,230,200));
        }
    }

    int max_text_w=0;
    for (const auto &[txt,col]:panel_lines){
        (void)col;
        int baseline=0;
        const cv::Size sz=cv::getTextSize(txt,cv::FONT_HERSHEY_SIMPLEX,0.5,1,&baseline);
        max_text_w=std::max(max_text_w,sz.width);
    }
    const int line_h=20;
    const int panel_x=8;
    const int panel_y=8;
    const int panel_w=std::min(max_text_w+20,std::max(0,raw.cols-panel_x-8));
    const int panel_h=std::min(static_cast<int>(panel_lines.size())*line_h+14,
                               std::max(0,raw.rows-panel_y-8));
    if (panel_w>0&&panel_h>0){
        const cv::Rect panel_rect(panel_x,panel_y,panel_w,panel_h);
        cv::Mat roi_mat=raw(panel_rect);
        cv::Mat dark(roi_mat.size(),roi_mat.type(),cv::Scalar(20,20,20));
        cv::addWeighted(dark,0.65,roi_mat,0.35,0.0,roi_mat);
        for (size_t i=0;i<panel_lines.size();++i){
            const int y=panel_y+20+static_cast<int>(i)*line_h;
            if (y>panel_y+panel_h-4) break;
            cv::putText(raw,panel_lines[i].first,cv::Point(panel_x+10,y),
                        cv::FONT_HERSHEY_SIMPLEX,0.5,panel_lines[i].second,1,cv::LINE_AA);
        }
    }
}
#endif
}
int main(int argc,char **argv){
    if (argc<3){
        std::cout<<"Too few arguments."<<std::endl;
        return -1;
    }
    std::signal(SIGINT,handler);
    try{
        //初始化推理后端
        infer::InferBackend backend;
        backend.init(std::string(argv[1]));
        size_t w=backend.inputWidth(),h=backend.inputHeight(),c=backend.inputChannels();
        size_t ExpectInputBytes=w*h*c*sizeof(float);

        //初始化输入输出缓存
        std::vector<float> InputBuf(w*h*c);
        std::vector<std::vector<float> > OutputBuf;

        //初始化输出形状
        auto outputShapes=backend.outputShapes();
        size_t num_class=-1,numHeads=outputShapes.size()/2;
        std::vector<std::vector<float> > loc_pics(numHeads),cls_pics(numHeads);
        std::vector<int> step;
        std::vector<size_t> p_w;
        std::vector<size_t> p_h;
        for (size_t i=0;i<numHeads;++i){
            if (outputShapes[i*2].size()!=4||outputShapes[i*2+1].size()!=4){
                std::cout<<"Expect 4-D output tensor. "<<std::endl;
                return -1;
            }
            if (outputShapes[i*2][3]!=outputShapes[i*2+1][3]||outputShapes[i*2][2]!=outputShapes[i*2+1][2]){
                std::cout<<"The size of locate pictures mismatch the class pictures'. "<<std::endl;
                return -1;
            }
            p_w.push_back(outputShapes[i*2][3]);
            p_h.push_back(outputShapes[i*2][2]);
            step.push_back(w/outputShapes[i*2][3]);
            if (num_class==-1) num_class=outputShapes[i*2+1][1];
            if (num_class!=outputShapes[i*2+1][1]){
                std::cout<<"Class pictures' channels doesn't match."<<std::endl;
                return -1;
            }
        }

        mahjongROI::TileTracker tracker;
        mahjongROI::TileTracker dora_tracker;
        
        //初始化牌面映射表
        yolo::initGestureMap(std::string(argv[2]));
        mahjongROI::init_label_map(yolo::gesture_classes_dict);

        //输入初始化
        std::string camera(default_camera);
        if (argc>3){
            camera=std::string(argv[3]);
        }
        cv::VideoCapture videostream(camera);
        if (!videostream.isOpened()){
            std::cout<<"Cannot open the camera. "<<std::endl;
            return -1;
        }

#ifdef ON_BOARD
        //摇杆监听初始化
        bool enable_joystick=true;
        int fd=open(I2C_BUS,O_RDWR);
        uint8_t command=0xff;
        struct i2c_msg command_message{
            .addr=PCF_chip,
            .flags=0,
            .len=1,
            .buf=&command
        };
        struct i2c_rdwr_ioctl_data command_package{.msgs=&command_message,.nmsgs=1};
        if (fd<0||ioctl(fd,I2C_RDWR,&command_package)<0){
            enable_joystick=false;
        }
        std::queue<uint8_t> key_events;
        std::mutex mtx;
        std::jthread joy_thread;
        if (enable_joystick){
        //启动监听线程
            joy_thread=std::jthread([fd,&mtx,&key_events](std::stop_token st){
                        uint8_t prev=0x00;
                        while (!st.stop_requested()){
                            uint8_t uv=0xff;
                            struct i2c_msg read_message{
                                .addr=PCF_chip,
                                .flags=I2C_M_RD,
                                .len=1,
                                .buf=&uv
                            };
                            struct i2c_rdwr_ioctl_data read_package{.msgs=&read_message,.nmsgs=1};
                            if (ioctl(fd,I2C_RDWR,&read_package)>=0){
                                const uint8_t curr=(~uv)&0x0f;
                                const uint8_t edge=curr&(~prev);
                                if (edge!=0x00){
                                    std::lock_guard<std::mutex> lock(mtx);
                                    key_events.push(edge);
                                }
                                prev=curr;
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                        }
                    });
        }
        //OLED初始化
        oled::SSD1306::Config oled_cfg;
        oled_cfg.transport.spiSpeedHz=1000000;
        oled::SSD1306 Screen(oled_cfg);
#endif
#ifdef XWINDOW_FORWARD
        cv::namedWindow("Result",cv::WINDOW_AUTOSIZE);
#endif
        //初始化计算引擎
        mahjong::ExpectedScoreCalculator::Config cfg;
        mahjong::TableConfig t_cfg;
        mahjong::RoundState r_st;
        mahjong::TableState t_st;
        mahjong::PlayerState p_st;
        p_st.seat_wind=mahjong::Tile::East;
        r_st.round_wind=mahjong::Tile::East;
        CachedHeqie cached;
#ifdef ON_BOARD
        int ui_page=0;
        int selected_cand=0;
        int cfg_cursor=0;
#endif

        while (is_running){
#ifdef ON_BOARD
            if (enable_joystick){
                std::lock_guard<std::mutex> lock(mtx);
                while (!key_events.empty()){
                    const uint8_t ev=key_events.front();
                    key_events.pop();
                    if (ui_page==0){
                        const int max_cand=cached.valid
                            ?static_cast<int>(std::min<size_t>(3,cached.stats.size())):0;
                        if (ev==kJoyUp&&selected_cand>0){
                            --selected_cand;
                        }
                        else if (ev==kJoyDown&&selected_cand+1<max_cand){
                            ++selected_cand;
                        }
                        else if (ev==kJoyLeft||ev==kJoyRight){
                            ui_page=1;
                        }
                    }
                    else{
                        bool edited=false;
                        if (ev==kJoyUp&&cfg_cursor>0){
                            --cfg_cursor;
                        }
                        else if (ev==kJoyDown&&cfg_cursor<4){
                            ++cfg_cursor;
                        }
                        else if (ev==kJoyRight){
                            switch (cfg_cursor){
                                case 0:r_st.round_wind=cycle_wind(r_st.round_wind,1);edited=true;break;
                                case 1:p_st.seat_wind=cycle_wind(p_st.seat_wind,1);edited=true;break;
                                case 2:++r_st.honba;edited=true;break;
                                case 3:++t_st.kyotaku;edited=true;break;
                                case 4:ui_page=0;break;
                            }
                        }
                        else if (ev==kJoyLeft){
                            switch (cfg_cursor){
                                case 0:r_st.round_wind=cycle_wind(r_st.round_wind,-1);edited=true;break;
                                case 1:p_st.seat_wind=cycle_wind(p_st.seat_wind,-1);edited=true;break;
                                case 2:r_st.honba=std::max(0,r_st.honba-1);edited=true;break;
                                case 3:t_st.kyotaku=std::max(0,t_st.kyotaku-1);edited=true;break;
                                case 4:ui_page=0;break;
                            }
                        }
                        if (edited){
                            cached.valid=false;
                            cached.miss_frames=0;
                            cached.stats.clear();
                            selected_cand=0;
                        }
                    }
                }
            }
#endif
            cv::Mat raw;
            videostream>>raw;
            if (raw.empty()){
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            p_st.melds.clear();
            p_st.hand.fill(0);
            t_st.dora_indicators.clear();
            const double scale=yolo::preprocessFlow(raw,InputBuf.data(),w,h);
            (void)scale;
            backend.infer(InputBuf.data(),ExpectInputBytes,OutputBuf);
            for (size_t i=0;i<numHeads;++i){
                loc_pics[i].swap(OutputBuf[2*i]);
                cls_pics[i].swap(OutputBuf[2*i+1]);
            }
            
            const std::vector<yolo::obb> boxes=yolo::get_boxes(loc_pics,cls_pics,step,0.5f,p_w,p_h,num_class);
            const std::vector<size_t> idx=yolo::nms(boxes,0.5f);
            std::vector<yolo::obb> nms_boxes(idx.size());
            for (size_t i=0;i<idx.size();++i){
                nms_boxes[i]=std::move(boxes[idx[i]]);
            }
            const std::vector<yolo::obb> tracked_boxes=tracker.update(nms_boxes);
            mahjongROI::ROIContext roi;
            for (auto &box:tracked_boxes){
                roi.add(box);
            }
            const std::vector<yolo::obb> dora_indicators=dora_tracker.update(roi.dora_indicator_finder());
            std::vector<mahjong::Meld> fuuro;
            int fuuro_idx=-1;
            float fuuro_y=-1;
            float fuuro_x=-1;
            int hand_idx=-1;
            float hand_y=-1;
            for (int i=0;i<static_cast<int>(roi.size());i++){
                if (roi.find(i,mahjongROI::TFind::group)!=static_cast<size_t>(i)) continue;
                std::vector<mahjong::Meld> tmp_fuuro;
                bool fuuro_valid=roi.convertTo_fuuro(i,tmp_fuuro);
                auto hand=roi.convertTo_hand_hais(i);
                if (hand.empty()){
                    hand=roi.convertTo_waiting_hand_hais(i);
                }
                if (fuuro_valid){
                    const yolo::obb fuuro_root=roi.get(i);
                    if (fuuro_root.box.center.y>fuuro_y&&fuuro_root.box.center.x>fuuro_x){
                        fuuro.swap(tmp_fuuro);
                        fuuro_idx=i;
                        fuuro_y=fuuro_root.box.center.y;
                        fuuro_x=fuuro_root.box.center.x;
                    }
                }

                if (!hand.empty()){
                    const yolo::obb hand_root=roi.get(i);
                    if (hand_root.box.center.y>hand_y){
                        hand_idx=i;
                        hand_y=hand_root.box.center.y;
                    }
                }
            }
            std::vector<bool> is_hand_box(roi.size(),false);
            std::vector<bool> is_fuuro_box(roi.size(),false);
            bool valid=(hand_idx!=-1);
            std::vector<size_t> hand_index;
            if (valid){
                hand_index=roi.get_slice_index(hand_idx,mahjongROI::TFind::group);
                for (size_t idx_h:hand_index){
                    is_hand_box[idx_h]=true;
                }
                valid=(fuuro.size()*3+hand_index.size()==13)||(fuuro.size()*3+hand_index.size()==14);
                for (size_t i=0;i<hand_index.size()&&valid;++i){
                    int tile=obbmap(roi.get(hand_index[i]));
                    if (tile>=0){
                        p_st.hand[tile]++;
                        if (mahjong::Tile::is_red(tile)){
                            p_st.hand[mahjong::Tile::to_normal(tile)]++;
                        }
                    }
                    else valid=false;
                }
            }
            if (valid){
                if (fuuro_idx!=-1){
                    for (size_t idx_f:roi.get_slice_index(fuuro_idx,mahjongROI::TFind::group)){
                        is_fuuro_box[idx_f]=true;
                    }
                }
                p_st.melds.swap(fuuro);
                std::array<int,mahjong::Tile::Length> dora_skip{};
                for (auto &dora_i:dora_indicators){
                    int tile=obbmap(dora_i);
                    if (tile>=0&&t_st.dora_indicators.size()<5){
                        t_st.dora_indicators.push_back(tile);
                        dora_skip[tile]++;
                    }
                }
                //估算巡目，建立牌山
                mahjong::MergedCount wall=mahjong::create_wall(t_cfg,t_st,p_st,cfg.enable_reddora);
                for (auto &cnt:wall){
                    cnt=std::max(0,cnt);
                }
                int t=0;
                for (size_t i=0;i<tracked_boxes.size();++i){
                    if (is_hand_box[i]||is_fuuro_box[i]) continue;
                    int tile=obbmap(tracked_boxes[i]);
                    if (tile<0) continue;
                    if (dora_skip[tile]>0){
                        dora_skip[tile]--;
                        continue;
                    }
                    int normal=mahjong::Tile::to_normal(tile);
                    if (wall[normal]>0) wall[normal]--;
                    if (cfg.enable_reddora&&mahjong::Tile::is_red(tile)&&wall[tile]>0){
                        wall[tile]--;
                    }
                    t++;
                }
                wall[mahjong::Tile::RedManzu5] = std::min(wall[mahjong::Tile::RedManzu5],wall[mahjong::Tile::Manzu5]);
                wall[mahjong::Tile::RedPinzu5] = std::min(wall[mahjong::Tile::RedPinzu5],wall[mahjong::Tile::Pinzu5]);
                wall[mahjong::Tile::RedSouzu5] = std::min(wall[mahjong::Tile::RedSouzu5],wall[mahjong::Tile::Souzu5]);

                int cur_turn=std::clamp(t/4+1,1,17);
                cfg.t_min=cur_turn;
                cfg.t_max=18;
                int wall_sum=std::accumulate(wall.begin(),wall.begin()+34,0);
                auto [sflags,cur_shanten]=mahjong::ShantenCalculator::calc(p_st.hand,p_st.num_melds(),mahjong::ShantenFlag::All,t_cfg.game_mode);
                (void)sflags;

                cfg.shanten_type=mahjong::ShantenFlag::All;
                cfg.calc_stats=(cur_shanten<3&&wall_sum>cfg.t_max);
                auto [stats,searched]= mahjong::ExpectedScoreCalculator::calc(cfg,t_cfg,r_st,t_st,p_st,wall);
                (void)searched;
                sort_heqie_stats(stats,cur_turn);

                cached.valid=true;
                cached.miss_frames=0;
                cached.cur_shanten=cur_shanten;
                cached.cur_turn=cur_turn;
                cached.is_discard_turn=(hand_index.size()+p_st.melds.size()*3==14);
                cached.stats=std::move(stats);
#ifdef ON_BOARD
                const int max_cand=std::max(0,static_cast<int>(std::min<size_t>(3,cached.stats.size()))-1);
                selected_cand=std::clamp(selected_cand,0,max_cand);
#endif
            }
            else if (cached.valid){
                ++cached.miss_frames;
                if (cached.miss_frames>kMaxMissFrames){
                    cached.valid=false;
                    cached.stats.clear();
#ifdef ON_BOARD
                    selected_cand=0;
#endif
                }
            }
#ifdef ON_BOARD
            render_oled(Screen,ui_page,selected_cand,cfg_cursor,r_st,t_st,p_st,cached);
#endif
#ifdef XWINDOW_FORWARD
            render_xwindow(raw,scale,tracked_boxes,is_hand_box,is_fuuro_box,
                           dora_indicators,r_st,t_st,p_st,cached);
            cv::imshow("Result",raw);
            if (cv::waitKey(10)==27){
                break;
            }
#else
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
#endif
        }
        videostream.release();
#ifdef XWINDOW_FORWARD
        cv::destroyAllWindows();
#endif
#ifdef ON_BOARD
        if (joy_thread.joinable()){
            joy_thread.request_stop();
            joy_thread.join();
        }
        if (fd>=0) close(fd);
#endif
    }
    catch (const std::exception &e){
        std::cerr<<"Fatal error: "<<e.what()<<std::endl;
    }
}
