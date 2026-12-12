#include "YOLO/decode.hpp"
#include "YOLO/preprocess.hpp"
#include "backend/InferBackend.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace {

std::string format_frame_name(const std::string& stem, size_t frame_idx) {
    std::ostringstream oss;
    oss << stem << "_f" << std::setw(6) << std::setfill('0') << frame_idx;
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <model_path> <data_yml> <video_path> <output_dir>"
                  << " [stride=15] [conf_thresh=0.45] [nms_iou=0.5]"
                  << " [save_vis=1] [device_id=0]"
                  << std::endl;
        return -1;
    }

    try {
        const std::string model_path = argv[1];
        const std::string data_yml = argv[2];
        const std::string video_path = argv[3];
        const std::filesystem::path output_dir = argv[4];
        const size_t stride =
            (argc >= 6) ? static_cast<size_t>(std::stoul(argv[5])) : 15;
        const float conf_thresh = (argc >= 7) ? std::stof(argv[6]) : 0.45f;
        const float nms_iou = (argc >= 8) ? std::stof(argv[7]) : 0.5f;
        const bool save_vis = (argc >= 9) ? (std::stoi(argv[8]) != 0) : true;
        int device_id = (argc >= 10) ? std::stoi(argv[9]) : 0;

        if (stride == 0) {
            std::cerr << "stride must be >= 1." << std::endl;
            return -1;
        }
        if (yolo::initGestureMap(data_yml) < 0) {
            std::cerr << "Failed to parse data.yml: " << data_yml << std::endl;
            return -1;
        }

        infer::InferBackend backend;
        backend.init(model_path, device_id);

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
            if (locShape.size() != 4 || clsShape.size() != 4 ||
                locShape[1] != 7 || clsShape[1] != numClass ||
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

        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            std::cerr << "Failed to open video: " << video_path << std::endl;
            return -1;
        }

        const std::filesystem::path images_dir = output_dir / "images";
        const std::filesystem::path labels_dir = output_dir / "labels";
        const std::filesystem::path vis_dir = output_dir / "vis";
        std::filesystem::create_directories(images_dir);
        std::filesystem::create_directories(labels_dir);
        if (save_vis) {
            std::filesystem::create_directories(vis_dir);
        }

        {
            std::ofstream cls_ofs(output_dir / "classes.txt", std::ios::trunc);
            for (const auto& [id, name] : yolo::gesture_classes_dict) {
                (void)id;
                cls_ofs << name << "\n";
            }
        }

        const std::string video_stem =
            std::filesystem::path(video_path).stem().string();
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

        size_t frame_idx = 0;
        size_t saved_frames = 0;
        size_t total_boxes = 0;
        cv::Mat raw;

        while (cap.read(raw)) {
            if (raw.empty()) {
                continue;
            }
            if (frame_idx % stride != 0) {
                ++frame_idx;
                continue;
            }

            const double scale =
                yolo::preprocessFlow(raw, inputPlanes, w, h);
            if (scale <= 0.0) {
                ++frame_idx;
                continue;
            }

            try {
                backend.infer(inputBuf.data(), inBytes, outputs);
            } catch (const std::exception& e) {
                if (device_id >= 0) {
                    std::cerr << "[Prelabel] Inference with device_id="
                              << device_id << " failed (" << e.what()
                              << "), falling back to CPU (device_id=-1)."
                              << std::endl;
                    device_id = -1;
                    backend.init(model_path, device_id);
                    backend.infer(inputBuf.data(), inBytes, outputs);
                } else {
                    throw;
                }
            }
            for (size_t i = 0; i < numHeads; ++i) {
                loc_pic[i].swap(outputs[2 * i]);
                cls_pic[i].swap(outputs[2 * i + 1]);
            }

            const std::vector<yolo::obb> boxes = yolo::get_boxes(
                loc_pic, cls_pic, step, conf_thresh, p_w, p_h, numClass);
            const std::vector<size_t> idx = yolo::nms(boxes, nms_iou);

            const std::string base_name =
                format_frame_name(video_stem, frame_idx);
            const std::filesystem::path img_path =
                images_dir / (base_name + ".jpg");
            const std::filesystem::path lbl_path =
                labels_dir / (base_name + ".txt");

            if (!cv::imwrite(img_path.string(), raw)) {
                throw std::runtime_error(
                    "Failed to write image: " + img_path.string());
            }

            std::ofstream lbl_ofs(lbl_path, std::ios::trunc);
            lbl_ofs << std::fixed << std::setprecision(6);

            cv::Mat vis_img;
            if (save_vis) {
                vis_img = raw.clone();
            }

            const float img_w = static_cast<float>(raw.cols);
            const float img_h = static_cast<float>(raw.rows);
            const float inv_scale = static_cast<float>(1.0 / scale);

            for (size_t id : idx) {
                const auto& b = boxes[id];
                const cv::Rect2f rect = b.box.boundingRect2f();
                const float x1 = std::clamp(rect.x * inv_scale, 0.0f, img_w);
                const float y1 = std::clamp(rect.y * inv_scale, 0.0f, img_h);
                const float x2 = std::clamp(
                    (rect.x + rect.width) * inv_scale, 0.0f, img_w);
                const float y2 = std::clamp(
                    (rect.y + rect.height) * inv_scale, 0.0f, img_h);
                if (x2 <= x1 || y2 <= y1) {
                    continue;
                }

                const float cx = 0.5f * (x1 + x2) / img_w;
                const float cy = 0.5f * (y1 + y2) / img_h;
                const float bw = (x2 - x1) / img_w;
                const float bh = (y2 - y1) / img_h;

                lbl_ofs << b.label << " " << cx << " " << cy << " " << bw << " "
                        << bh << "\n";
                ++total_boxes;

                if (save_vis) {
                    const cv::Rect draw_box(
                        static_cast<int>(std::round(x1)),
                        static_cast<int>(std::round(y1)),
                        static_cast<int>(std::round(x2 - x1)),
                        static_cast<int>(std::round(y2 - y1)));
                    cv::rectangle(vis_img, draw_box, cv::Scalar(0, 220, 0), 2);
                    const auto it = yolo::gesture_classes_dict.find(
                        static_cast<int64_t>(b.label));
                    const std::string name =
                        (it != yolo::gesture_classes_dict.end())
                            ? it->second
                            : std::to_string(b.label);
                    std::ostringstream txt;
                    txt << name << " " << std::fixed << std::setprecision(2)
                        << std::sqrt(b.conf);
                    cv::putText(vis_img,
                                txt.str(),
                                cv::Point(draw_box.x,
                                          std::max(14, draw_box.y - 4)),
                                cv::FONT_HERSHEY_PLAIN,
                                1.1,
                                cv::Scalar(0, 0, 255),
                                1);
                }
            }

            if (save_vis) {
                const std::filesystem::path vis_path =
                    vis_dir / (base_name + ".jpg");
                cv::imwrite(vis_path.string(), vis_img);
            }

            ++saved_frames;
            ++frame_idx;
        }

        std::cout << "[Prelabel] Done. read_frames=" << frame_idx
                  << ", saved_frames=" << saved_frames
                  << ", total_boxes=" << total_boxes
                  << ", output_dir=" << output_dir << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
