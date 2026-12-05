#include "SSD1306.hpp"
#include "Font5x7.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace oled {
namespace {

constexpr uint8_t kCmdSetMemoryMode = 0x20;
constexpr uint8_t kCmdColumnAddr = 0x21;
constexpr uint8_t kCmdPageAddr = 0x22;
constexpr uint8_t kCmdDeactivateScroll = 0x2E;
constexpr uint8_t kCmdSetStartLine0 = 0x40;
constexpr uint8_t kCmdSetContrast = 0x81;
constexpr uint8_t kCmdChargePump = 0x8D;
constexpr uint8_t kCmdSegRemapNormal = 0xA1;
constexpr uint8_t kCmdSegRemapFlip = 0xA0;
constexpr uint8_t kCmdDisplayAllOnResume = 0xA4;
constexpr uint8_t kCmdNormalDisplay = 0xA6;
constexpr uint8_t kCmdInvertDisplay = 0xA7;
constexpr uint8_t kCmdSetMultiplex = 0xA8;
constexpr uint8_t kCmdDisplayOff = 0xAE;
constexpr uint8_t kCmdDisplayOn = 0xAF;
constexpr uint8_t kCmdComScanDec = 0xC8;
constexpr uint8_t kCmdComScanInc = 0xC0;
constexpr uint8_t kCmdSetDisplayOffset = 0xD3;
constexpr uint8_t kCmdSetDisplayClockDiv = 0xD5;
constexpr uint8_t kCmdSetPrecharge = 0xD9;
constexpr uint8_t kCmdSetComPins = 0xDA;
constexpr uint8_t kCmdSetVcomDetect = 0xDB;

std::unique_ptr<ISpiGpioTransport> createDefaultTransport(const SSD1306::Config& config,
                                                          std::string& fallbackReason) {
    try {
        return std::make_unique<LinuxSpiGpioTransport>(config.transport);
    } catch (const std::exception& ex) {
        if (!config.allowSimulationFallback) {
            throw;
        }
        fallbackReason = ex.what();
        return std::make_unique<NullTransport>();
    }
}

} // namespace

SSD1306::SSD1306(const Config& config)
    : config_(config) {
    transport_ = createDefaultTransport(config_, fallbackReason_);
    init();
}

SSD1306::SSD1306(std::unique_ptr<ISpiGpioTransport> transport, const Config& config)
    : config_(config), transport_(std::move(transport)) {
    if (!transport_) {
        throw std::invalid_argument("SSD1306 transport must not be null");
    }
    init();
}

SSD1306::~SSD1306() noexcept {
    if (transport_ && config_.turnOffOnDestroy) {
        try {
            setDisplayOn(false);
        } catch (...) {
            // Destructors must never throw.
        }
    }
}

SSD1306::SSD1306(SSD1306&&) noexcept = default;
SSD1306& SSD1306::operator=(SSD1306&&) noexcept = default;

void SSD1306::reset() {
    transport_->setRes(false);
    transport_->sleepMs(config_.resetLowMs);
    transport_->setRes(true);
    transport_->sleepMs(config_.resetHighMs);
}

void SSD1306::init() {
    reset();

    const std::array<uint8_t, 25> initSequence = {
        kCmdDisplayOff,
        kCmdSetDisplayClockDiv, 0x80,
        kCmdSetMultiplex, static_cast<uint8_t>(kHeight - 1),
        kCmdSetDisplayOffset, 0x00,
        kCmdSetStartLine0,
        kCmdChargePump, 0x14,
        kCmdSetMemoryMode, 0x00, // Horizontal addressing mode
        config_.rotate180 ? kCmdSegRemapFlip : kCmdSegRemapNormal,
        config_.rotate180 ? kCmdComScanInc : kCmdComScanDec,
        kCmdSetComPins, 0x12,
        kCmdSetContrast, config_.contrast,
        kCmdSetPrecharge, 0xF1,
        kCmdSetVcomDetect, 0x40,
        kCmdDeactivateScroll,
        kCmdDisplayAllOnResume,
        config_.invertDisplay ? kCmdInvertDisplay : kCmdNormalDisplay,
    };
    sendCommands(initSequence);

    // Clear GDDRAM while panel is still OFF to prevent power-on static noise.
    clear(false);
    display();
    sendCommand(kCmdDisplayOn);
}

void SSD1306::display() {
    const std::array<uint8_t, 6> windowCmds = {
        kCmdColumnAddr, 0, static_cast<uint8_t>(kWidth - 1),
        kCmdPageAddr, 0, static_cast<uint8_t>(kPages - 1),
    };
    sendCommands(windowCmds);
    sendData(buffer_);
}

void SSD1306::setDisplayOn(bool on) {
    sendCommand(on ? kCmdDisplayOn : kCmdDisplayOff);
}

void SSD1306::setContrast(uint8_t contrast) {
    config_.contrast = contrast;
    const std::array<uint8_t, 2> cmds = {kCmdSetContrast, contrast};
    sendCommands(cmds);
}

void SSD1306::setInverted(bool inverted) {
    config_.invertDisplay = inverted;
    sendCommand(inverted ? kCmdInvertDisplay : kCmdNormalDisplay);
}

void SSD1306::setRotation180(bool rotate) {
    config_.rotate180 = rotate;
    const std::array<uint8_t, 2> cmds = {
        rotate ? kCmdSegRemapFlip : kCmdSegRemapNormal,
        rotate ? kCmdComScanInc : kCmdComScanDec,
    };
    sendCommands(cmds);
}

void SSD1306::sendCommand(uint8_t cmd) {
    const std::array<uint8_t, 1> buf = {cmd};
    sendCommands(buf);
}

void SSD1306::sendCommands(std::span<const uint8_t> cmds) {
    if (cmds.empty()) {
        return;
    }
    transport_->setDc(false);
    transport_->spiWrite(cmds);
}

void SSD1306::sendData(std::span<const uint8_t> data) {
    if (data.empty()) {
        return;
    }
    transport_->setDc(true);
    transport_->spiWrite(data);
}

void SSD1306::clear(bool fillWhite) noexcept {
    buffer_.fill(fillWhite ? 0xFF : 0x00);
}

void SSD1306::setPixel(int x, int y, bool on) noexcept {
    if (x < 0 || x >= kWidth || y < 0 || y >= kHeight) {
        return;
    }
    const size_t idx = static_cast<size_t>(x + (y / 8) * kWidth);
    const uint8_t mask = static_cast<uint8_t>(1u << (y & 7));
    if (on) {
        buffer_[idx] |= mask;
    } else {
        buffer_[idx] &= static_cast<uint8_t>(~mask);
    }
}

bool SSD1306::getPixel(int x, int y) const noexcept {
    if (x < 0 || x >= kWidth || y < 0 || y >= kHeight) {
        return false;
    }
    const size_t idx = static_cast<size_t>(x + (y / 8) * kWidth);
    const uint8_t mask = static_cast<uint8_t>(1u << (y & 7));
    return (buffer_[idx] & mask) != 0;
}

void SSD1306::drawHLine(int x, int y, int length, bool on) noexcept {
    if (y < 0 || y >= kHeight || length <= 0) {
        return;
    }
    const int xStart = std::max(0, x);
    const int xEnd = std::min(kWidth, x + length);
    for (int px = xStart; px < xEnd; ++px) {
        setPixel(px, y, on);
    }
}

void SSD1306::drawVLine(int x, int y, int length, bool on) noexcept {
    if (x < 0 || x >= kWidth || length <= 0) {
        return;
    }
    const int yStart = std::max(0, y);
    const int yEnd = std::min(kHeight, y + length);
    for (int py = yStart; py < yEnd; ++py) {
        setPixel(x, py, on);
    }
}

void SSD1306::drawLine(int x0, int y0, int x1, int y1, bool on) noexcept {
    if (y0 == y1) {
        const int xMin = std::min(x0, x1);
        drawHLine(xMin, y0, std::abs(x1 - x0) + 1, on);
        return;
    }
    if (x0 == x1) {
        const int yMin = std::min(y0, y1);
        drawVLine(x0, yMin, std::abs(y1 - y0) + 1, on);
        return;
    }

    const int dx = std::abs(x1 - x0);
    const int sx = (x0 < x1) ? 1 : -1;
    const int dy = -std::abs(y1 - y0);
    const int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;

    while (true) {
        setPixel(x0, y0, on);
        if (x0 == x1 && y0 == y1) {
            break;
        }
        const int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
}

void SSD1306::drawRect(int x, int y, int w, int h, bool on) noexcept {
    if (w <= 0 || h <= 0) {
        return;
    }
    drawHLine(x, y, w, on);
    drawHLine(x, y + h - 1, w, on);
    drawVLine(x, y, h, on);
    drawVLine(x + w - 1, y, h, on);
}

void SSD1306::fillRect(int x, int y, int w, int h, bool on) noexcept {
    if (w <= 0 || h <= 0) {
        return;
    }
    const int yStart = std::max(0, y);
    const int yEnd = std::min(kHeight, y + h);
    for (int py = yStart; py < yEnd; ++py) {
        drawHLine(x, py, w, on);
    }
}

void SSD1306::drawCircle(int cx, int cy, int r, bool on) noexcept {
    if (r < 0) {
        return;
    }
    if (r == 0) {
        setPixel(cx, cy, on);
        return;
    }

    int x = r;
    int y = 0;
    int err = 1 - r;
    while (x >= y) {
        setPixel(cx + x, cy + y, on);
        setPixel(cx + y, cy + x, on);
        setPixel(cx - y, cy + x, on);
        setPixel(cx - x, cy + y, on);
        setPixel(cx - x, cy - y, on);
        setPixel(cx - y, cy - x, on);
        setPixel(cx + y, cy - x, on);
        setPixel(cx + x, cy - y, on);
        ++y;
        if (err < 0) {
            err += 2 * y + 1;
        } else {
            --x;
            err += 2 * (y - x) + 1;
        }
    }
}

void SSD1306::fillCircle(int cx, int cy, int r, bool on) noexcept {
    if (r < 0) {
        return;
    }
    drawVLine(cx, cy - r, 2 * r + 1, on);
    int x = r;
    int y = 0;
    int err = 1 - r;
    while (x >= y) {
        drawVLine(cx + x, cy - y, 2 * y + 1, on);
        drawVLine(cx - x, cy - y, 2 * y + 1, on);
        drawVLine(cx + y, cy - x, 2 * x + 1, on);
        drawVLine(cx - y, cy - x, 2 * x + 1, on);
        ++y;
        if (err < 0) {
            err += 2 * y + 1;
        } else {
            --x;
            err += 2 * (y - x) + 1;
        }
    }
}

void SSD1306::drawBitmap(int x, int y, const uint8_t* bitmap, int w, int h, bool on) noexcept {
    if (bitmap == nullptr || w <= 0 || h <= 0) {
        return;
    }
    const int strideBytes = (w + 7) / 8;
    for (int row = 0; row < h; ++row) {
        const uint8_t* rowPtr = bitmap + static_cast<size_t>(row * strideBytes);
        for (int col = 0; col < w; ++col) {
            const uint8_t byteVal = rowPtr[col / 8];
            const bool bitSet = (byteVal & static_cast<uint8_t>(0x80u >> (col & 7))) != 0;
            if (bitSet) {
                setPixel(x + col, y + row, on);
            }
        }
    }
}

void SSD1306::drawChar(int x, int y, char c, int scale, bool on) noexcept {
    if (scale <= 0) {
        return;
    }
    const auto& glyph = glyph5x7(c);
    for (int col = 0; col < kFont5x7Width; ++col) {
        const uint8_t bits = glyph[static_cast<size_t>(col)];
        for (int row = 0; row < kFont5x7Height; ++row) {
            if ((bits & static_cast<uint8_t>(1u << row)) != 0) {
                if (scale == 1) {
                    setPixel(x + col, y + row, on);
                } else {
                    fillRect(x + col * scale, y + row * scale, scale, scale, on);
                }
            }
        }
    }
}

void SSD1306::drawText(int x, int y, std::string_view text, int scale, bool on, bool wrap) noexcept {
    if (scale <= 0) {
        return;
    }
    const int advanceX = (kFont5x7Width + 1) * scale;
    const int advanceY = (kFont5x7Height + 1) * scale;
    int cursorX = x;
    int cursorY = y;

    for (char c : text) {
        if (c == '\r') {
            continue;
        }
        if (c == '\n') {
            cursorX = x;
            cursorY += advanceY;
            continue;
        }
        if (wrap && cursorX + kFont5x7Width * scale > kWidth && cursorX > x) {
            cursorX = x;
            cursorY += advanceY;
        }
        drawChar(cursorX, cursorY, c, scale, on);
        cursorX += advanceX;
    }
}

void SSD1306::drawGrayscaleImage(const uint8_t* pixels, int width, int height,
                                 uint8_t threshold,
                                 int dstX, int dstY,
                                 int dstW, int dstH) noexcept {
    if (pixels == nullptr || width <= 0 || height <= 0) {
        return;
    }
    const int targetW = (dstW > 0) ? dstW : width;
    const int targetH = (dstH > 0) ? dstH : height;

    for (int dy = 0; dy < targetH; ++dy) {
        const int py = dstY + dy;
        if (py < 0 || py >= kHeight) {
            continue;
        }
        const int sy = (dy * height) / targetH;
        const uint8_t* srcRow = pixels + static_cast<size_t>(sy * width);
        for (int dx = 0; dx < targetW; ++dx) {
            const int px = dstX + dx;
            if (px < 0 || px >= kWidth) {
                continue;
            }
            const int sx = (dx * width) / targetW;
            setPixel(px, py, srcRow[sx] >= threshold);
        }
    }
}

bool SSD1306::isSimulation() const noexcept {
    return !transport_ || transport_->isSimulation();
}

void SSD1306::savePbm(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open PBM output file: " + path);
    }

    // Binary PBM (P4): bit 0 = white (lit OLED pixel), bit 1 = black (dark background).
    ofs << "P4\n" << kWidth << " " << kHeight << "\n";
    constexpr int rowBytes = kWidth / 8;
    std::array<uint8_t, rowBytes> rowBuf{};
    for (int y = 0; y < kHeight; ++y) {
        rowBuf.fill(0);
        for (int x = 0; x < kWidth; ++x) {
            const bool lit = getPixel(x, y);
            if (!lit) {
                rowBuf[static_cast<size_t>(x / 8)] |= static_cast<uint8_t>(0x80u >> (x & 7));
            }
        }
        ofs.write(reinterpret_cast<const char*>(rowBuf.data()), static_cast<std::streamsize>(rowBuf.size()));
    }
    if (!ofs.good()) {
        throw std::runtime_error("Failed while writing PBM file: " + path);
    }
}

std::string SSD1306::toAsciiArt(char onChar, char offChar) const {
    std::string out;
    out.reserve(static_cast<size_t>((kWidth + 1) * kHeight));
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            out.push_back(getPixel(x, y) ? onChar : offChar);
        }
        out.push_back('\n');
    }
    return out;
}

} // namespace oled
