#include "YOLO/decode.hpp"
#include "YOLO/preprocess.hpp"
#include "backend/InferBackend.hpp"

#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace {

volatile sig_atomic_t is_running = 1;

void handler(int sig) {
    (void)sig;
    is_running = 0;
}

constexpr const char* kDefaultCamera = "/dev/video0";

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

        infer::InferBackend backend;
        backend.init(argv[1]);

        const int w = backend.inputWidth();
        const int h = backend.inputHeight();
        const size_t inBytes = backend.inputBytes();
        const auto& outShapes = backend.outputShapes();

        if (w <= 0 || h <= 0) {
            std::cerr << "Invalid model input size: " << w << "x" << h
                      << std::endl;
            return -1;
        }
        const size_t expectedInBytes =
            static_cast<size_t>(w) * static_cast<size_t>(h) * 3 * sizeof(float);
        if (inBytes != expectedInBytes) {
            std::cerr << "Unexpected model input byte size: got " << inBytes
                      << ", expected " << expectedInBytes << " (1x3x" << h
                      << "x" << w << " FP32)" << std::endl;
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

        cv::VideoCapture vstream;
        if (argc >= 4) {
            vstream.open(argv[3]);
        } else {
            vstream.open(kDefaultCamera);
        }
        if (!vstream.isOpened()) {
            std::cerr << "Cannot open the camera." << std::endl;
            return -1;
        }
        vstream.set(cv::CAP_PROP_BUFFERSIZE, 1);

        cv::VideoWriter writer;
        double fps=vstream.get(cv::CAP_PROP_FPS);
        if (fps<=1.0||fps>120.0) fps=30.0;

        std::vector<float> inputBuf(inBytes / sizeof(float));
        std::vector<std::vector<float>> outputs;
        std::vector<std::vector<float>> loc_pic(numHeads);
        std::vector<std::vector<float>> cls_pic(numHeads);

        cv::namedWindow("result", cv::WINDOW_AUTOSIZE);
        while (is_running) {
            cv::Mat raw;
            vstream >> raw;
            if (raw.empty()) {
                continue;
            }
            
            if (!writer.isOpened()){
                const int fourcc=cv::VideoWriter::fourcc('m','p','4','v');
                if (!writer.open("result.mp4",fourcc,fps,raw.size(),true)){
                    throw std::runtime_error("Failed to open VideoWriter");
                }
            }

            const double scale =
                yolo::preprocessFlow(raw, inputBuf.data(), w, h);
            if (scale <= 0.0) {
                continue;
            }

            backend.infer(inputBuf.data(), inBytes, outputs);
            for (size_t i = 0; i < numHeads; ++i) {
                loc_pic[i].swap(outputs[2 * i]);
                cls_pic[i].swap(outputs[2 * i + 1]);
            }

            const std::vector<yolo::obb> boxes = yolo::get_boxes(
                loc_pic, cls_pic, step, 0.7f, p_w, p_h, numClass);
            const std::vector<size_t> idx = yolo::nms(boxes, 0.5f);

            for (size_t i = 0; i < idx.size(); ++i) {
                const size_t id = idx[i];
                cv::Rect bbox = boxes[id].box.boundingRect();
                const float conf = std::sqrt(boxes[id].conf);
                const int64_t label = boxes[id].label;

                bbox.x = static_cast<int>(bbox.x / scale);
                bbox.y = static_cast<int>(bbox.y / scale);
                bbox.width = static_cast<int>(bbox.width / scale);
                bbox.height = static_cast<int>(bbox.height / scale);
                cv::rectangle(
                    raw, bbox, cv::Scalar(0, 255 * conf, 255 * (1 - conf)));

                const cv::Point2f center = boxes[id].box.center;
                const auto it = yolo::gesture_classes_dict.find(label);
                const std::string labelText =
                    (it != yolo::gesture_classes_dict.end())
                        ? it->second
                        : std::to_string(label);
                cv::putText(
                    raw,
                    labelText,
                    cv::Point(static_cast<int>(center.x / scale),
                              static_cast<int>(center.y / scale)),
                    cv::FONT_HERSHEY_PLAIN,
                    1.5,
                    cv::Scalar(0, 0, 255));
            }

            cv::imshow("result", raw);
            writer.write(raw);
            if (cv::waitKey(10) == 27) {
                break;
            }
        }

        writer.release();
        cv::destroyAllWindows();
        vstream.release();
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
