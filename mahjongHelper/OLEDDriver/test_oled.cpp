#include "SSD1306.hpp"

#ifdef OLED_TEST_HAS_OPENCV
#include "OledOpenCV.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct SpyState {
    struct Event {
        enum class Kind { SetDc, SetRes, SpiWrite, SleepMs } kind;
        bool level = false;
        uint32_t ms = 0;
        std::vector<uint8_t> bytes;
    };

    bool currentDc = false;
    bool currentRes = true;
    std::vector<Event> events;
    std::vector<std::vector<uint8_t>> commandWrites;
    std::vector<std::vector<uint8_t>> dataWrites;
};

class MockTransport final : public oled::ISpiGpioTransport {
public:
    explicit MockTransport(std::shared_ptr<SpyState> spy) : spy_(std::move(spy)) {}

    void setDc(bool high) override {
        spy_->currentDc = high;
        spy_->events.push_back({SpyState::Event::Kind::SetDc, high, 0, {}});
    }

    void setRes(bool high) override {
        spy_->currentRes = high;
        spy_->events.push_back({SpyState::Event::Kind::SetRes, high, 0, {}});
    }

    void spiWrite(std::span<const uint8_t> data) override {
        std::vector<uint8_t> copy(data.begin(), data.end());
        spy_->events.push_back({SpyState::Event::Kind::SpiWrite, spy_->currentDc, 0, copy});
        if (spy_->currentDc) {
            spy_->dataWrites.push_back(std::move(copy));
        } else {
            spy_->commandWrites.push_back(std::move(copy));
        }
    }

    void sleepMs(uint32_t milliseconds) override {
        spy_->events.push_back({SpyState::Event::Kind::SleepMs, false, milliseconds, {}});
    }

private:
    std::shared_ptr<SpyState> spy_;
};

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void testInitSequenceAndReset() {
    auto spy = std::make_shared<SpyState>();
    oled::SSD1306::Config cfg;
    cfg.contrast = 0xAA;
    cfg.resetLowMs = 15;
    cfg.resetHighMs = 25;

    oled::SSD1306 disp(std::make_unique<MockTransport>(spy), cfg);
    require(!disp.isSimulation(), "MockTransport should report hardware mode");

    // 1. Verify reset pulse comes first: RES=0, sleep 15, RES=1, sleep 25
    require(spy->events.size() >= 4, "Expected reset events");
    require(spy->events[0].kind == SpyState::Event::Kind::SetRes && !spy->events[0].level, "First event RES=LOW");
    require(spy->events[1].kind == SpyState::Event::Kind::SleepMs && spy->events[1].ms == 15, "Reset low delay");
    require(spy->events[2].kind == SpyState::Event::Kind::SetRes && spy->events[2].level, "Second RES=HIGH");
    require(spy->events[3].kind == SpyState::Event::Kind::SleepMs && spy->events[3].ms == 25, "Reset high delay");

    // 2. Verify init command stream, initial zero GDDRAM flush, then Display ON (0xAF)
    require(spy->commandWrites.size() == 3, "Expected 3 command transfers during init (init, window, displayOn)");
    const auto& initCmds = spy->commandWrites[0];
    require(initCmds.front() == 0xAE, "Init must start with Display OFF (0xAE)");
    require(std::find(initCmds.begin(), initCmds.end(), 0xA1) != initCmds.end(), "Normal seg remap 0xA1");
    require(std::find(initCmds.begin(), initCmds.end(), 0xC8) != initCmds.end(), "Normal COM scan 0xC8");
    require(std::find(initCmds.begin(), initCmds.end(), 0xAA) != initCmds.end(), "Custom contrast 0xAA");
    require(initCmds.back() == 0xA6, "Normal display 0xA6");

    const auto& winCmds = spy->commandWrites[1];
    const std::vector<uint8_t> expectedWin = {0x21, 0, 127, 0x22, 0, 7};
    require(winCmds == expectedWin, "Window addressing commands mismatch");

    require(spy->dataWrites.size() == 1, "Expected 1 data write clearing GDDRAM during init");
    require(spy->dataWrites[0].size() == 1024, "GDDRAM clear must be 1024 bytes");
    require(std::all_of(spy->dataWrites[0].begin(), spy->dataWrites[0].end(),
                        [](uint8_t b) { return b == 0; }),
            "Initial GDDRAM flush must be all zeros");

    require(spy->commandWrites[2] == std::vector<uint8_t>{0xAF}, "Final init command must be Display ON (0xAF)");
}

void testRotationInvertAndRuntimeCommands() {
    auto spy = std::make_shared<SpyState>();
    oled::SSD1306::Config cfg;
    cfg.rotate180 = true;
    cfg.invertDisplay = true;

    oled::SSD1306 disp(std::make_unique<MockTransport>(spy), cfg);
    const auto& initCmds = spy->commandWrites[0];
    require(std::find(initCmds.begin(), initCmds.end(), 0xA0) != initCmds.end(), "Rotated seg remap 0xA0");
    require(std::find(initCmds.begin(), initCmds.end(), 0xC0) != initCmds.end(), "Rotated COM scan 0xC0");
    require(initCmds.back() == 0xA7, "Inverted display 0xA7");

    spy->commandWrites.clear();
    disp.setContrast(0x42);
    disp.setInverted(false);
    disp.setDisplayOn(false);
    disp.setRotation180(false);

    require(spy->commandWrites.size() == 4, "Expected 4 runtime command writes");
    require(spy->commandWrites[0] == (std::vector<uint8_t>{0x81, 0x42}), "setContrast bytes");
    require(spy->commandWrites[1] == (std::vector<uint8_t>{0xA6}), "setInverted(false) bytes");
    require(spy->commandWrites[2] == (std::vector<uint8_t>{0xAE}), "setDisplayOn(false) bytes");
    require(spy->commandWrites[3] == (std::vector<uint8_t>{0xA1, 0xC8}), "setRotation180(false) bytes");
}

void testFramebufferLayoutAndClipping() {
    auto spy = std::make_shared<SpyState>();
    oled::SSD1306 disp(std::make_unique<MockTransport>(spy));

    // Verify SSD1306 vertical byte paging: buffer[x + (y / 8) * 128] |= (1 << (y % 8))
    disp.setPixel(0, 0, true);
    disp.setPixel(0, 7, true);
    disp.setPixel(0, 8, true);
    disp.setPixel(127, 63, true);
    disp.setPixel(5, 19, true); // page 2, bit 3 -> idx = 5 + 2*128 = 261, mask = 0x08

    // Out-of-bounds pixels must be safely ignored
    disp.setPixel(-1, 0, true);
    disp.setPixel(128, 0, true);
    disp.setPixel(0, -1, true);
    disp.setPixel(0, 64, true);

    const auto fb = disp.framebuffer();
    require(fb[0] == 0x81, "Page 0 col 0 should have bits 0 and 7 set (0x81)");
    require(fb[128] == 0x01, "Page 1 col 0 should have bit 0 set (0x01)");
    require(fb[1023] == 0x80, "Page 7 col 127 should have bit 7 set (0x80)");
    require(fb[261] == 0x08, "Page 2 col 5 should have bit 3 set (0x08)");

    require(disp.getPixel(5, 19), "getPixel(5, 19) should be true");
    require(!disp.getPixel(-1, 0) && !disp.getPixel(128, 64), "Out-of-bounds getPixel must be false");

    disp.setPixel(0, 7, false);
    require(fb[0] == 0x01, "Clearing pixel (0, 7) must preserve (0, 0)");

    spy->dataWrites.clear();
    disp.display();
    require(spy->dataWrites.size() == 1 && spy->dataWrites[0].size() == 1024, "display() writes 1024 bytes");
    require(spy->dataWrites[0][261] == 0x08, "Flushed SPI payload matches framebuffer");
}

void testPrimitivesTextBitmapAndPbm() {
    auto spy = std::make_shared<SpyState>();
    oled::SSD1306 disp(std::make_unique<MockTransport>(spy));

    // Line & rect
    disp.drawLine(0, 0, 10, 10, true);
    for (int i = 0; i <= 10; ++i) {
        require(disp.getPixel(i, i), "Diagonal line pixel missing");
    }

    disp.clear();
    disp.drawRect(10, 10, 20, 10, true);
    require(disp.getPixel(10, 10) && disp.getPixel(29, 19), "Rect corners lit");
    require(!disp.getPixel(15, 15), "Rect interior unlit");

    disp.fillRect(12, 12, 4, 4, true);
    require(disp.getPixel(15, 15), "fillRect interior lit");

    // Circle
    disp.clear();
    disp.drawCircle(64, 32, 10, true);
    require(disp.getPixel(74, 32) && disp.getPixel(54, 32) && disp.getPixel(64, 42) && disp.getPixel(64, 22),
            "Circle cardinal points lit");
    require(!disp.getPixel(64, 32), "Unfilled circle center unlit");

    disp.fillCircle(64, 32, 5, true);
    require(disp.getPixel(64, 32), "Filled circle center lit");

    // 8x2 bitmap: row 0 = 0b10101010 (0xAA), row 1 = 0b01010101 (0x55)
    disp.clear();
    const uint8_t bmp[2] = {0xAA, 0x55};
    disp.drawBitmap(4, 4, bmp, 8, 2, true);
    require(disp.getPixel(4, 4) && !disp.getPixel(5, 4) && !disp.getPixel(4, 5) && disp.getPixel(5, 5),
            "Bitmap MSB-first layout check");

    // Text & newline & wrap & scaling
    disp.clear();
    disp.drawText(0, 0, "1m2p\nHi!", 1, true, false);
    bool line1HasPixels = false;
    bool line2HasPixels = false;
    for (int x = 0; x < 30; ++x) {
        for (int y = 0; y < 7; ++y) {
            if (disp.getPixel(x, y)) line1HasPixels = true;
            if (disp.getPixel(x, y + 8)) line2HasPixels = true;
        }
    }
    require(line1HasPixels && line2HasPixels, "Multi-line drawText should render on both lines");

    // Grayscale blit
    disp.clear();
    const uint8_t gray[4] = {0, 255, 255, 0}; // 2x2 checkerboard
    disp.drawGrayscaleImage(gray, 2, 2, 128, 0, 0, 4, 4);
    require(!disp.getPixel(0, 0) && disp.getPixel(2, 0) && disp.getPixel(0, 2) && !disp.getPixel(2, 2),
            "Scaled drawGrayscaleImage checkerboard");

    // ASCII art dimensions
    const std::string ascii = disp.toAsciiArt('#', '.');
    require(ascii.size() == static_cast<size_t>((128 + 1) * 64), "toAsciiArt exact size");

    // PBM export
    const std::string pbmPath = "/tmp/oled_driver_unit_test.pbm";
    disp.savePbm(pbmPath);
    std::ifstream ifs(pbmPath, std::ios::binary);
    require(ifs.is_open(), "PBM file readable");
    std::string headerLine1, headerLine2;
    std::getline(ifs, headerLine1);
    std::getline(ifs, headerLine2);
    require(headerLine1 == "P4" && headerLine2 == "128 64", "PBM header check");
    std::vector<uint8_t> pbmBody((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    require(pbmBody.size() == 1024, "PBM payload must be 1024 bytes");
    // Pixel (0,0) is dark -> bit 7 of byte 0 is 1; pixel (2,0) is lit -> bit 5 of byte 0 is 0
    require((pbmBody[0] & 0x80u) != 0 && (pbmBody[0] & 0x20u) == 0, "PBM pixel polarity check");
    std::filesystem::remove(pbmPath);
}

void testTurnOffOnDestroyAndMove() {
    auto spy = std::make_shared<SpyState>();
    {
        oled::SSD1306::Config cfg;
        cfg.turnOffOnDestroy = false;
        oled::SSD1306 d1(std::make_unique<MockTransport>(spy), cfg);
        oled::SSD1306 d2(std::move(d1));
        spy->commandWrites.clear();
    }
    require(spy->commandWrites.empty(), "turnOffOnDestroy=false must not emit 0xAE");

    {
        oled::SSD1306::Config cfg;
        cfg.turnOffOnDestroy = true;
        oled::SSD1306 d1(std::make_unique<MockTransport>(spy), cfg);
        oled::SSD1306 d2(std::move(d1));
        spy->commandWrites.clear();
    }
    require(spy->commandWrites.size() == 1 && spy->commandWrites[0] == (std::vector<uint8_t>{0xAE}),
            "turnOffOnDestroy=true must emit single 0xAE even after move");
}

void testHardwareErrorAndFallback() {
    oled::SSD1306::Config cfg;
    cfg.transport.spiDevice = "/dev/spidev_definitely_missing_99.99";
    cfg.allowSimulationFallback = false;

    bool threw = false;
    try {
        oled::SSD1306 disp(cfg);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "Missing SPI device must throw when allowSimulationFallback=false");

    cfg.allowSimulationFallback = true;
    oled::SSD1306 simDisp(cfg);
    require(simDisp.isSimulation(), "Must fall back to simulation mode when enabled");
    require(!simDisp.fallbackReason().empty(), "fallbackReason must explain why hardware open failed");
    simDisp.drawText(0, 0, "Fallback OK");
    simDisp.display();
}

#ifdef OLED_TEST_HAS_OPENCV
void testOpenCvAdapter() {
    auto spy = std::make_shared<SpyState>();
    oled::SSD1306 disp(std::make_unique<MockTransport>(spy));

    // Empty Mat must throw
    bool threwEmpty = false;
    try {
        oled::drawMat(disp, cv::Mat{});
    } catch (const std::invalid_argument&) {
        threwEmpty = true;
    }
    require(threwEmpty, "drawMat must reject empty cv::Mat");

    // 3-channel BGR square image (64x64 white) with keepAspect=true -> centered at x in [32, 95]
    cv::Mat whiteSquare(64, 64, CV_8UC3, cv::Scalar(255, 255, 255));
    oled::MatDrawOptions opts;
    opts.keepAspect = true;
    opts.mode = oled::BinarizeMode::Threshold;
    opts.threshold = 128;
    oled::drawMat(disp, whiteSquare, opts);

    require(!disp.getPixel(10, 32), "Letterbox left margin must stay dark");
    require(disp.getPixel(64, 32), "Letterbox center must be lit");
    require(!disp.getPixel(118, 32), "Letterbox right margin must stay dark");

    // Stretch mode (keepAspect=false) + invert=true
    opts.keepAspect = false;
    opts.invert = true;
    oled::drawMat(disp, whiteSquare, opts);
    require(!disp.getPixel(64, 32) && !disp.getPixel(0, 0), "Inverted white image must be dark");

    // Floyd-Steinberg on 50% gray image should produce a mix of lit and dark pixels
    cv::Mat midGray(64, 128, CV_8UC1, cv::Scalar(128));
    opts.invert = false;
    opts.mode = oled::BinarizeMode::FloydSteinberg;
    oled::drawMat(disp, midGray, opts);
    int litCount = 0;
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 128; ++x) {
            if (disp.getPixel(x, y)) ++litCount;
        }
    }
    require(litCount > 3000 && litCount < 5200, "Floyd-Steinberg on 50% gray should light ~50% pixels");

    // Otsu on bimodal image (left black, right white)
    cv::Mat bimodal(64, 128, CV_8UC4, cv::Scalar(20, 20, 20, 255));
    bimodal(cv::Rect(64, 0, 64, 64)).setTo(cv::Scalar(240, 240, 240, 255));
    opts.mode = oled::BinarizeMode::Otsu;
    oled::drawMat(disp, bimodal, opts);
    require(!disp.getPixel(16, 32) && disp.getPixel(96, 32), "Otsu on 4-ch BGRA bimodal image");
}
#endif

} // namespace

int main() {
    try {
        testInitSequenceAndReset();
        testRotationInvertAndRuntimeCommands();
        testFramebufferLayoutAndClipping();
        testPrimitivesTextBitmapAndPbm();
        testTurnOffOnDestroyAndMove();
        testHardwareErrorAndFallback();
#ifdef OLED_TEST_HAS_OPENCV
        testOpenCvAdapter();
        std::cout << "All OLED driver + OpenCV adapter tests PASSED.\n";
#else
        std::cout << "All OLED driver tests PASSED (OpenCV not linked).\n";
#endif
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
