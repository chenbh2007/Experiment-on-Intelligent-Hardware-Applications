#ifndef MAHJONG_HELPER_OLED_OPENCV_HPP
#define MAHJONG_HELPER_OLED_OPENCV_HPP

#include "SSD1306.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace oled {

enum class BinarizeMode {
    Threshold,      // Fixed threshold (opts.threshold)
    Otsu,           // Automatic Otsu threshold (good for varied lighting / camera frames)
    FloydSteinberg, // Error-diffusion dithering (preserves grayscale tone on 1-bit OLED)
};

struct MatDrawOptions {
    BinarizeMode mode = BinarizeMode::Threshold;
    uint8_t threshold = 128;
    bool keepAspect = true;      // Letterbox centered on black background when true; stretch when false
    bool invert = false;         // Invert monochrome output polarity
    bool clearBeforeDraw = true; // Clear framebuffer before blitting
};

// Converts an OpenCV cv::Mat (1/3/4 channels, 8U or convertible) into the 128x64 OLED framebuffer.
// Call oled.display() afterwards to flush the framebuffer to hardware.
inline void drawMat(SSD1306& oled, const cv::Mat& image, const MatDrawOptions& opts = {}) {
    if (image.empty()) {
        throw std::invalid_argument("oled::drawMat received an empty cv::Mat");
    }

    cv::Mat gray8;
    if (image.channels() == 1) {
        if (image.depth() == CV_8U) {
            gray8 = image;
        } else {
            image.convertTo(gray8, CV_8U);
        }
    } else if (image.channels() == 3) {
        cv::Mat bgr8;
        if (image.depth() == CV_8U) {
            bgr8 = image;
        } else {
            image.convertTo(bgr8, CV_8U);
        }
        cv::cvtColor(bgr8, gray8, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::Mat bgra8;
        if (image.depth() == CV_8U) {
            bgra8 = image;
        } else {
            image.convertTo(bgra8, CV_8U);
        }
        cv::cvtColor(bgra8, gray8, cv::COLOR_BGRA2GRAY);
    } else {
        throw std::invalid_argument("oled::drawMat only supports 1, 3, or 4 channel cv::Mat");
    }

    int targetW = SSD1306::kWidth;
    int targetH = SSD1306::kHeight;
    int offsetX = 0;
    int offsetY = 0;

    if (opts.keepAspect) {
        const double scaleX = static_cast<double>(SSD1306::kWidth) / static_cast<double>(gray8.cols);
        const double scaleY = static_cast<double>(SSD1306::kHeight) / static_cast<double>(gray8.rows);
        const double scale = std::min(scaleX, scaleY);
        targetW = std::clamp(static_cast<int>(std::lround(gray8.cols * scale)), 1, SSD1306::kWidth);
        targetH = std::clamp(static_cast<int>(std::lround(gray8.rows * scale)), 1, SSD1306::kHeight);
        offsetX = (SSD1306::kWidth - targetW) / 2;
        offsetY = (SSD1306::kHeight - targetH) / 2;
    }

    cv::Mat resized;
    if (gray8.cols == targetW && gray8.rows == targetH) {
        resized = gray8.isContinuous() ? gray8 : gray8.clone();
    } else {
        const int interp = (targetW < gray8.cols || targetH < gray8.rows)
                               ? cv::INTER_AREA
                               : cv::INTER_LINEAR;
        cv::resize(gray8, resized, cv::Size(targetW, targetH), 0.0, 0.0, interp);
    }

    if (opts.clearBeforeDraw) {
        oled.clear(false);
    }

    if (opts.mode == BinarizeMode::FloydSteinberg) {
        std::vector<float> work(static_cast<size_t>(targetW * targetH));
        for (int y = 0; y < targetH; ++y) {
            const uint8_t* row = resized.ptr<uint8_t>(y);
            for (int x = 0; x < targetW; ++x) {
                work[static_cast<size_t>(y * targetW + x)] = static_cast<float>(row[x]);
            }
        }

        const float thresh = static_cast<float>(opts.threshold);
        for (int y = 0; y < targetH; ++y) {
            for (int x = 0; x < targetW; ++x) {
                const size_t idx = static_cast<size_t>(y * targetW + x);
                const float oldVal = work[idx];
                const bool lit = (oldVal >= thresh);
                const float newVal = lit ? 255.0f : 0.0f;
                const float err = oldVal - newVal;

                oled.setPixel(offsetX + x, offsetY + y, opts.invert ? !lit : lit);

                if (x + 1 < targetW) {
                    work[idx + 1] += err * (7.0f / 16.0f);
                }
                if (y + 1 < targetH) {
                    const size_t nextRow = static_cast<size_t>((y + 1) * targetW + x);
                    if (x > 0) {
                        work[nextRow - 1] += err * (3.0f / 16.0f);
                    }
                    work[nextRow] += err * (5.0f / 16.0f);
                    if (x + 1 < targetW) {
                        work[nextRow + 1] += err * (1.0f / 16.0f);
                    }
                }
            }
        }
        return;
    }

    cv::Mat binary;
    const int threshType = opts.invert ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;
    if (opts.mode == BinarizeMode::Otsu) {
        cv::threshold(resized, binary, 0.0, 255.0, threshType | cv::THRESH_OTSU);
    } else {
        // Use threshold - 1 with THRESH_BINARY so pixel >= opts.threshold maps to 255, matching drawGrayscaleImage.
        if (opts.threshold == 0) {
            binary = cv::Mat(resized.size(), CV_8UC1, cv::Scalar(opts.invert ? 0 : 255));
        } else {
            cv::threshold(resized, binary, static_cast<double>(opts.threshold - 1), 255.0, threshType);
        }
    }

    for (int y = 0; y < targetH; ++y) {
        const uint8_t* row = binary.ptr<uint8_t>(y);
        for (int x = 0; x < targetW; ++x) {
            oled.setPixel(offsetX + x, offsetY + y, row[x] != 0);
        }
    }
}

} // namespace oled

#endif // MAHJONG_HELPER_OLED_OPENCV_HPP
