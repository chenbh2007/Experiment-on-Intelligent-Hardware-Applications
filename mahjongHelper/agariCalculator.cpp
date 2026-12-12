#include "YOLO/decode.hpp"
#include "detectROI.hpp"
#include "tile_tracker.hpp"
#include "calculator/calculator.hpp"
#include "YOLO/preprocess.hpp"
#include "backend/InferBackend.hpp"

#include <array>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>
#include <iterator>
#include <chrono>
#include <deque>
#include <mutex>
#include <queue>
#include <thread>

#ifdef XWINDOW_FORWARD
#include <opencv2/highgui.hpp>
#endif

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#ifdef ON_BOARD
#include "OLEDDriver/SSD1306.hpp"
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>
#include <linux/i2c.h>
#endif
#include <time.h>

namespace {

volatile sig_atomic_t is_running = 1;

void handler(int sig) {
    (void)sig;
    is_running = 0;
}

constexpr const char* kDefaultCamera = "/dev/video0";

constexpr const char* I2C_BUS="/dev/i2c-7";
constexpr const uint8_t PCF_chip=0x20;

constexpr const std::array<const char*,2> rulestring={"Majsoul","MLeague"};
constexpr const std::array<const char*,4> windstring={"East","South","West","North"};
constexpr const std::array<const char*,2> boolstring={"[OFF]","[ON]"};

struct DisplayResult {
    bool valid = false;
    std::string score;
    std::string yaku;
};

class ResultFilter {
public:
    explicit ResultFilter(size_t window = 5, size_t min_votes = 3, size_t max_miss = 10)
        : window_(window), min_votes_(min_votes), max_miss_(max_miss) {}

    void reset() {
        history_.clear();
        miss_count_ = 0;
        has_locked_ = false;
    }

    DisplayResult update(const DisplayResult& curr) {
        if (curr.valid) {
            miss_count_ = 0;
            history_.push_back(curr);
            if (history_.size() > window_) {
                history_.pop_front();
            }

            size_t votes = 0;
            for (const auto& item : history_) {
                if (item.score == curr.score && item.yaku == curr.yaku) {
                    ++votes;
                }
            }
            if (votes >= min_votes_) {
                locked_ = curr;
                has_locked_ = true;
            }
            return locked_;
        }

        ++miss_count_;
        if (has_locked_ && miss_count_ < max_miss_) {
            return locked_;
        }
        has_locked_ = false;
        history_.clear();
        locked_ = curr;
        return locked_;
    }

private:
    size_t window_;
    size_t min_votes_;
    size_t max_miss_;
    size_t miss_count_ = 0;
    bool has_locked_ = false;
    std::deque<DisplayResult> history_;
    DisplayResult locked_;
};

}  // namespace
int main(int argc, char** argv) {
    std::signal(SIGINT, handler);
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <model_path> <data_yml> [camera_or_video]" << std::endl;
        return -1;
    }

    try {
        if (yolo::initGestureMap(argv[2]) < 0) {
            std::cerr << "Failed to parse data.yml." << std::endl;
            return -1;
        }
        mahjongROI::init_label_map(yolo::gesture_classes_dict);

        infer::InferBackend backend;
        backend.init(argv[1]);

        const int w = backend.inputWidth();
        const int h = backend.inputHeight();
        const int c = backend.inputChannels();
        const size_t inBytes = backend.inputBytes();
        const auto& outShapes = backend.outputShapes();

        if (w <= 0 || h <= 0 || c <= 0) {
            std::cerr << "Invalid model input size: " << c << "x" << w << "x"
                      << h << std::endl;
            return -1;
        }
        const size_t expectedInBytes =
            static_cast<size_t>(w) * static_cast<size_t>(h) *
            static_cast<size_t>(c) * sizeof(float);
        if (inBytes != expectedInBytes) {
            std::cerr << "Unexpected model input byte size: got " << inBytes
                      << ", expected " << expectedInBytes << " (1x" << c << "x"
                      << h << "x" << w << " FP32)" << std::endl;
            return -1;
        }
        if (outShapes.empty() || outShapes.size() % 2 != 0) {
            std::cerr << "Unexpected model output count: " << outShapes.size()
                      << std::endl;
            return -1;
        }

        const size_t numHeads = outShapes.size() / 2;
        const int numClass =
            static_cast<int>(yolo::gesture_classes_dict.size());
        std::vector<size_t> p_w;
        std::vector<size_t> p_h;
        std::vector<int> step;
        p_w.reserve(numHeads);
        p_h.reserve(numHeads);
        step.reserve(numHeads);

        for (size_t i = 0; i < numHeads; ++i) {
            const auto& locShape = outShapes[2 * i];
            const auto& clsShape = outShapes[2 * i + 1];
            if (locShape.size() != 4 || clsShape.size() != 4) {
                std::cerr << "Expected 4D output tensors for head " << i
                          << std::endl;
                return -1;
            }
            if (locShape[1] != 7 || clsShape[1] != numClass ||
                locShape[2] != clsShape[2] || locShape[3] != clsShape[3] ||
                locShape[2] <= 0 || locShape[3] <= 0 ||
                w % locShape[3] != 0) {
                std::cerr << "Model output shape mismatches data.yml at head "
                          << i << std::endl;
                return -1;
            }
            p_h.push_back(static_cast<size_t>(locShape[2]));
            p_w.push_back(static_cast<size_t>(locShape[3]));
            step.push_back(static_cast<int>(w / locShape[3]));
        }

        const bool isVideoFile = (argc >= 4);
        cv::VideoCapture vstream;
        if (isVideoFile) {
            vstream.open(argv[3]);
        } else {
            vstream.open(kDefaultCamera);
        }
        if (!vstream.isOpened()) {
            std::cerr << "Cannot open the camera." << std::endl;
            return -1;
        }
#ifndef Release
        cv::VideoWriter writer;
        double fps=vstream.get(cv::CAP_PROP_FPS);
        if (fps<=1.0||fps>120.0) fps=30.0;
#endif
        std::vector<float> inputBuf(inBytes / sizeof(float));
        std::vector<cv::Mat> inputPlanes;
        inputPlanes.reserve(static_cast<size_t>(c));
        const size_t planeSize =
            static_cast<size_t>(w) * static_cast<size_t>(h);
        for (int ch = 0; ch < c; ++ch) {
            inputPlanes.emplace_back(h,
                                     w,
                                     CV_32FC1,
                                     inputBuf.data() +
                                         static_cast<size_t>(ch) * planeSize);
        }
        std::vector<std::vector<float>> outputs;
        std::vector<std::vector<float>> loc_pic(numHeads);
        std::vector<std::vector<float>> cls_pic(numHeads);

#ifdef XWINDOW_FORWARD
        cv::namedWindow("result", cv::WINDOW_AUTOSIZE);
#endif
        bool enable_cfg=false;
#ifdef ON_BOARD
        enable_cfg=true;
        oled::SSD1306::Config cfg;
        cfg.transport.spiSpeedHz=1000000;
        oled::SSD1306 Screen(cfg);
        int fd=open(I2C_BUS,O_RDWR);
        if (fd<0) enable_cfg=false;
        uint8_t command=0xff;
        struct i2c_msg enable_input={
            .addr=PCF_chip,
            .flags=0,
            .len=1,
            .buf=&command
        };
        struct i2c_rdwr_ioctl_data command_package={.msgs=&enable_input,.nmsgs=1};
        if (enable_cfg&&ioctl(fd,I2C_RDWR,&command_package)<0){
            enable_cfg=false;
        }
        std::mutex mtx;
        std::queue<uint8_t> key_events;
        std::jthread joy_thread;
        if (enable_cfg){
            joy_thread=std::jthread([fd,&mtx,&key_events](std::stop_token st){
                    uint8_t prev = 0;
                    while (!st.stop_requested()){
                        uint8_t uv = 0xFF;
                        struct i2c_msg read_joystick={
                            .addr=PCF_chip,
                            .flags=I2C_M_RD,
                            .len=1,
                            .buf=&uv,
                        };
                        struct i2c_rdwr_ioctl_data data_package={.msgs=&read_joystick,.nmsgs=1};
                        if (ioctl(fd,I2C_RDWR,&data_package)>=0){
                            const uint8_t curr = static_cast<uint8_t>(~uv) & 0x0F;
                            const uint8_t edge = curr & static_cast<uint8_t>(~prev);
                            prev = curr;
                            if (edge!=0x00){
                                std::lock_guard<std::mutex> lock(mtx);
                                key_events.push(edge);
                            }
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
            });
        }
#endif
        agariCalculator::AgariContext status;
        int64_t p=-1;
        status.is_tsumo=true;
        ResultFilter result_filter;
        mahjongROI::TileTracker tile_tracker;
        while (is_running) {
#ifdef ON_BOARD
            if (enable_cfg){
                std::lock_guard<std::mutex> lock(mtx);
                if (!key_events.empty()){
                    uint8_t ev=key_events.front();
                    key_events.pop();
                    switch (ev){
                        case 0x01:{
                                      if (p>-6) p--;
                                      break;
                                  }
                        case 0x02:{
                                      if (p>=0){
                                        auto member=agariCalculator::kSituationalYakuFields[p].member;
                                        status.extra_yaku.*member=!(status.extra_yaku.*member);
                                      }
                                      else{
                                          switch (p){
                                              case -1:status.is_tsumo=!status.is_tsumo;break;
                                              case -2:status.seat_wind=(status.seat_wind+1)%4;break;
                                              case -3:status.round_wind=(status.round_wind+1)%4;break;
                                              case -4:status.honba++;break;
                                              case -5:status.riichi_sticks++;break;
                                              case -6:status.rule=static_cast<agariCalculator::RuleConfig>((static_cast<uint8_t>(status.rule)+1)%2);break;
                                          }
                                      }
                                      result_filter.reset();
                                      break;
                                  }
                        case 0x04:{
                                      if (p>=0){
                                        auto member=agariCalculator::kSituationalYakuFields[p].member;
                                        status.extra_yaku.*member=!(status.extra_yaku.*member);
                                      }
                                      else{
                                          switch (p){
                                              case -1:status.is_tsumo=!status.is_tsumo;break;
                                              case -2:status.seat_wind=(status.seat_wind+3)%4;break;
                                              case -3:status.round_wind=(status.round_wind+3)%4;break;
                                              case -4:status.honba--;status.honba=std::max(0,status.honba);break;
                                              case -5:status.riichi_sticks=std::max(0,status.riichi_sticks-1);break;
                                              case -6:status.rule=static_cast<agariCalculator::RuleConfig>((static_cast<uint8_t>(status.rule)+1)%2);break;
                                          }
                                      }
                                      result_filter.reset();
                                      break;
                                  }
                        case 0x08:{
                                      if (p<static_cast<int64_t>(agariCalculator::kSituationalYakuFields.size())-1) p++;
                                      break;
                                  }
                    }
                }
            }
#endif
            status.hais.clear();
            status.fuuros.clear();
            status.agari_hai=agariCalculator::hai{};
            status.dora_indicators.clear();
            status.uradora_indicators.clear();
            status.akadora_count=0;
            cv::Mat raw;
            vstream >> raw;
            if (raw.empty()) {
                if (isVideoFile) {
                    break;
                }
                continue;
            }
#ifndef Release          
            if (!writer.isOpened()){
                const int fourcc=cv::VideoWriter::fourcc('m','p','4','v');
                if (!writer.open("result.mp4",fourcc,fps,raw.size(),true)){
                    throw std::runtime_error("Failed to open VideoWriter");
                }
            }
#endif

            const double scale =
                yolo::preprocessFlow(raw, inputPlanes, w, h);
            if (scale <= 0.0) {
                continue;
            }

            backend.infer(inputBuf.data(), inBytes, outputs);
            for (size_t i = 0; i < numHeads; ++i) {
                loc_pic[i].swap(outputs[2 * i]);
                cls_pic[i].swap(outputs[2 * i + 1]);
            }

            const std::vector<yolo::obb> boxes = yolo::get_boxes(
                loc_pic, cls_pic, step, 0.5f, p_w, p_h, numClass);
            const std::vector<size_t> idx = yolo::nms(boxes, 0.5f);

            std::vector<yolo::obb> nms_boxes;
            nms_boxes.reserve(idx.size());
            for (size_t i = 0; i < idx.size(); ++i) {
                nms_boxes.push_back(boxes[idx[i]]);
            }
            const std::vector<yolo::obb> tracked_boxes =
                tile_tracker.update(nms_boxes);

            mahjongROI::ROIContext rois;

            for (const auto& box : tracked_boxes) {
                rois.add(box);
            }

            const size_t n_rois = rois.size();
            std::vector<bool> is_fuuro_group(n_rois, false);
            size_t hand_group_idx = 0;
            bool have_hand_group=false;
            float max_hand_y = -1.0f;

            for (size_t i = 0; i < n_rois; ++i) {
                if (rois.find(i, mahjongROI::TFind::group) != i) {
                    continue;
                }

                auto tmp_fuuro=rois.convertTo_fuuro(i);
                if (!tmp_fuuro.empty()) {
                    is_fuuro_group[i] = true;
                    status.fuuros.insert(status.fuuros.end(),
                            std::make_move_iterator(tmp_fuuro.begin()),
                            std::make_move_iterator(tmp_fuuro.end()));
                    for (auto &index:rois.get_slice_index(i,mahjongROI::TFind::group)){
                        auto hai=yolo::gesture_classes_dict.find(rois.get(index).label);
                        if (hai!=yolo::gesture_classes_dict.end()){
                            if (hai->second[0]=='0')
                                status.akadora_count++;
                        }
                    }
                    continue;
                }

                std::optional<agariCalculator::hai> agari_hai;
                auto tmp_hand_hais=rois.convertTo_hand_hais(i,&agari_hai);
                if (!tmp_hand_hais.empty()) {
                    const auto index =
                        rois.get_slice_index(i, mahjongROI::TFind::group);
                    float sum_y = 0.0f;
                    for (size_t tile_idx : index) {
                        sum_y += rois.get(tile_idx).box.center.y;
                    }
                    const float avg_y =
                        sum_y / static_cast<float>(index.size());
                    if (avg_y > max_hand_y) {
                        max_hand_y = avg_y;
                        if (have_hand_group&&status.hais.size()==2){
                            auto dora_index=rois.get_slice_index(hand_group_idx,mahjongROI::TFind::group);
                            auto box1=rois.get(dora_index[0]);
                            auto box2=rois.get(dora_index[1]);
                            if (box1.box.center.x+box1.box.center.y<box2.box.center.x+box2.box.center.y){
                                auto dora=mahjongROI::label_map.find(box1.label);
                                auto ura=mahjongROI::label_map.find(box2.label);
                                if (dora!=mahjongROI::label_map.end()) status.dora_indicators.push_back(dora->second);
                                if (ura!=mahjongROI::label_map.end()) status.uradora_indicators.push_back(ura->second);
                            }
                            else{
                                auto ura=mahjongROI::label_map.find(box1.label);
                                auto dora=mahjongROI::label_map.find(box2.label);
                                if (dora!=mahjongROI::label_map.end()) status.dora_indicators.push_back(dora->second);
                                if (ura!=mahjongROI::label_map.end()) status.uradora_indicators.push_back(ura->second);
                            }
                        }
                        hand_group_idx = i;
                        status.hais=std::move(tmp_hand_hais);
                        if (agari_hai.has_value()){
                            status.agari_hai=agari_hai.value();
                        }
                        else{
                            auto agari=mahjongROI::label_map.find(rois.get(i).label);
                            if (agari!=mahjongROI::label_map.end())
                                status.agari_hai=agari->second;
                        }
                        have_hand_group=true;
                        continue;
                    }
                    have_hand_group=true;
                }
                auto index=rois.get_slice_index(i,mahjongROI::TFind::group);
                if (index.size()==1){
                    auto dora=mahjongROI::label_map.find(rois.get(index[0]).label);
                    if (dora!=mahjongROI::label_map.end())
                        status.dora_indicators.push_back(dora->second);
                }
                if (index.size()==2){
                    auto box1=rois.get(index[0]);
                    auto box2=rois.get(index[1]);
                    if (box1.box.center.x+box1.box.center.y<box2.box.center.x+box2.box.center.y){
                        auto dora=mahjongROI::label_map.find(box1.label);
                        auto ura=mahjongROI::label_map.find(box2.label);
                        if (dora!=mahjongROI::label_map.end()) status.dora_indicators.push_back(dora->second);
                            else 
                                if (ura!=mahjongROI::label_map.end()) status.dora_indicators.push_back(ura->second);
                        if (dora!=mahjongROI::label_map.end()&&ura!=mahjongROI::label_map.end()) status.uradora_indicators.push_back(ura->second);
                    }
                    else{
                        auto ura=mahjongROI::label_map.find(box1.label);
                        auto dora=mahjongROI::label_map.find(box2.label);
                        if (dora!=mahjongROI::label_map.end()) status.dora_indicators.push_back(dora->second);
                            else 
                                if (ura!=mahjongROI::label_map.end()) status.dora_indicators.push_back(ura->second);
                        if (dora!=mahjongROI::label_map.end()&&ura!=mahjongROI::label_map.end()) status.uradora_indicators.push_back(ura->second);
                    }
                }
            }
            if (have_hand_group)
                for (auto &index:rois.get_slice_index(hand_group_idx,mahjongROI::TFind::group)){
                    auto hai=yolo::gesture_classes_dict.find(rois.get(index).label);
                    if (hai!=yolo::gesture_classes_dict.end()){
                        if (hai->second[0]=='0')
                            status.akadora_count++;
                    }
                }

            auto entire_result=calc_agari_score(status);
            auto result=entire_result.points;
            std::string ScoreText;
            std::string Yakuname;
            if (entire_result.valid){
                std::string Tiername;
                if (result.yakuman_multiplier!=0){
                    Tiername=std::to_string(result.yakuman_multiplier)+" Bei Yakuman";
                }
                else{
                    if (result.tier!=agariCalculator::ScoreTier::Normal)
                        Tiername=static_cast<std::string>(agariCalculator::score_tier_name_romaji(result.tier));
                }
                ScoreText=std::to_string(entire_result.fu)+" Fu "+std::to_string(entire_result.han)+" Han "+
                (result.is_tsumo?
                 (result.is_oya?
                  (std::to_string(result.tsumo_ko_pay)+" All"):(std::to_string(result.tsumo_ko_pay)+"/"+std::to_string(result.tsumo_oya_pay))):
                 std::to_string(result.ron_pay))+" "+Tiername;

                
                for (auto &yaku:entire_result.yakus){
                    Yakuname+=static_cast<std::string>(yaku_name_romaji(yaku.type))+"  ";
                }
                if (entire_result.dora!=0) Yakuname+="dora "+std::to_string(entire_result.dora)+"  ";
                if (entire_result.uradora!=0) Yakuname+="ura "+std::to_string(entire_result.uradora)+"  ";
                if (entire_result.akadora!=0) Yakuname+="aka "+std::to_string(entire_result.akadora)+"  ";
            }
            else{
                ScoreText=entire_result.error_reason;
            }
            const DisplayResult filtered = result_filter.update(
                DisplayResult{entire_result.valid, ScoreText, Yakuname});
            ScoreText = filtered.score;
            Yakuname = filtered.yaku;
#ifdef XWINDOW_FORWARD
            //group可视化
            for (size_t i = 0; i < n_rois; ++i) {
                if (rois.find(i, mahjongROI::TFind::group) != i) {
                    continue;
                }
                const auto index =
                    rois.get_slice_index(i, mahjongROI::TFind::group);
                const auto group_boxes = rois.get(index);
                const std::string groupText =
                    is_fuuro_group[i]
                        ? "fuuro"
                        : ((have_hand_group&& i == hand_group_idx)
                               ? "hand"
                               : "G" + std::to_string(i));

                for (const auto& box : group_boxes) {
                    cv::Rect bbox = box.box.boundingRect();
                    const cv::Point2f center = box.box.center;
                    const int64_t label = box.label;
                    const float conf=box.conf;
                    const auto it = yolo::gesture_classes_dict.find(label);

                    const std::string labelText =
                        (it != yolo::gesture_classes_dict.end())
                            ? it->second
                            : std::to_string(label);

                    bbox.width = static_cast<int>(bbox.width / scale);
                    bbox.height = static_cast<int>(bbox.height / scale);
                    bbox.x = static_cast<int>(bbox.x / scale);
                    bbox.y = static_cast<int>(bbox.y / scale);

                    cv::putText(
                        raw,
                        labelText + groupText,
                        cv::Point(static_cast<int>(center.x / scale),
                                  static_cast<int>(center.y / scale)),
                        cv::FONT_HERSHEY_PLAIN,
                        1.5,
                        cv::Scalar(0, 0, 255));
                    cv::rectangle(
                        raw,
                        bbox,
                        cv::Scalar(0, 255*conf, 255*(1-conf)));
                }
            }
            cv::putText(raw,Yakuname,cv::Point(10,20),cv::FONT_HERSHEY_PLAIN,1.5,cv::Scalar(0,0,255));
            cv::putText(raw,ScoreText,cv::Point(10,40),cv::FONT_HERSHEY_PLAIN,1.5,cv::Scalar(0,0,255));
            cv::imshow("result", raw);
            if (cv::waitKey(10) == 27) {
                break;
            }
#endif
#ifdef ON_BOARD
            Screen.clear();
            Screen.drawText(6,0,ScoreText);
            Screen.drawText(6,8,Yakuname,1);
            for (int i=p;i<std::min(static_cast<int64_t>(agariCalculator::kSituationalYakuFields.size()),p+5);i++){
                std::string ConfigText;
                switch (i){
                    case -6:ConfigText=std::string("Rule: ")+rulestring[static_cast<size_t>(status.rule)]; break;
                    case -5:ConfigText="Riichi Sticks: "+std::to_string(status.riichi_sticks); break;
                    case -4:ConfigText="Honba: "+std::to_string(status.honba); break;
                    case -3:ConfigText=std::string("Round Wind: ")+windstring[status.round_wind]; break;
                    case -2:ConfigText=std::string("Seat Wind: ")+windstring[status.seat_wind]; break;
                    case -1:ConfigText=std::string("Enable Tsumo: ")+boolstring[static_cast<size_t>(status.is_tsumo)]; break;
                    default:ConfigText=std::string(agariCalculator::kSituationalYakuFields[i].name)+" "
                            +boolstring[static_cast<size_t>(status.extra_yaku.*(agariCalculator::kSituationalYakuFields[i].member))];
                            break;
                }
                if (!enable_cfg) ConfigText+=" Locked";
                if (i==p) Screen.fillRect(0,16+(i-p)*8,128,8,true);
                Screen.drawText(6,16+(i-p)*8,ConfigText,1,!(i==p));
            }
            Screen.display();
#ifndef XWINDOW_FORWARD
            sleep(0.01);
#endif
#endif
#ifndef Release
            writer.write(raw);

        }
        writer.release();
#else
        }
#endif
#ifdef XWINDOW_FORWARD
        cv::destroyAllWindows();
#endif
        vstream.release();

#ifdef ON_BOARD
        if (joy_thread.joinable()) {
                joy_thread.request_stop();  // 1. 让线程里的 st.stop_requested() 变成 true
                joy_thread.join();          // 2. 等后台线程跑完当前这轮循环并彻底退出
            }

        if (fd>=0) close(fd);
#endif
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}
