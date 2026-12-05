#ifndef MAHJONG_HELPER_OLED_SSD1306_HPP
#define MAHJONG_HELPER_OLED_SSD1306_HPP

#include "LinuxTransport.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace oled {

struct SSD1306Config {
    LinuxTransportConfig transport{};
    uint8_t contrast = 0xCF;
    bool invertDisplay = false;
    bool rotate180 = false;
    bool allowSimulationFallback = false;
    bool turnOffOnDestroy = false; // Default false so last rendered frame stays visible after CLI exit
    uint32_t resetLowMs = 20;
    uint32_t resetHighMs = 20;
};

class SSD1306 {
public:
    using Config = SSD1306Config;

    static constexpr int kWidth = 128;
    static constexpr int kHeight = 64;
    static constexpr int kPages = kHeight / 8;
    static constexpr size_t kBufferSize = static_cast<size_t>(kWidth * kPages);

    // Opens the Linux SPI/GPIO hardware (or falls back to simulation if allowSimulationFallback is true)
    // and initializes the SSD1306 panel.
    explicit SSD1306(const Config& config = Config{});

    // Uses a caller-provided transport (e.g., NullTransport for PC simulation or MockTransport for tests)
    // and initializes the SSD1306 panel.
    explicit SSD1306(std::unique_ptr<ISpiGpioTransport> transport, const Config& config = Config{});

    ~SSD1306() noexcept;

    SSD1306(const SSD1306&) = delete;
    SSD1306& operator=(const SSD1306&) = delete;
    SSD1306(SSD1306&&) noexcept;
    SSD1306& operator=(SSD1306&&) noexcept;

    // Hardware control
    void init();
    void reset();
    void display();
    void setDisplayOn(bool on);
    void setContrast(uint8_t contrast);
    void setInverted(bool inverted);
    void setRotation180(bool rotate);

    void sendCommand(uint8_t cmd);
    void sendCommands(std::span<const uint8_t> cmds);
    void sendData(std::span<const uint8_t> data);

    // Framebuffer drawing primitives (modify RAM buffer; call display() to push to OLED)
    void clear(bool fillWhite = false) noexcept;
    void setPixel(int x, int y, bool on = true) noexcept;
    bool getPixel(int x, int y) const noexcept;

    void drawHLine(int x, int y, int length, bool on = true) noexcept;
    void drawVLine(int x, int y, int length, bool on = true) noexcept;
    void drawLine(int x0, int y0, int x1, int y1, bool on = true) noexcept;
    void drawRect(int x, int y, int w, int h, bool on = true) noexcept;
    void fillRect(int x, int y, int w, int h, bool on = true) noexcept;
    void drawCircle(int cx, int cy, int r, bool on = true) noexcept;
    void fillCircle(int cx, int cy, int r, bool on = true) noexcept;

    // Row-major, MSB-first 1-bit monochrome bitmap with row stride = (w + 7) / 8 bytes.
    void drawBitmap(int x, int y, const uint8_t* bitmap, int w, int h, bool on = true) noexcept;

    // Built-in 5x7 ASCII font rendering (6x8 cell including 1px spacing at scale=1).
    void drawChar(int x, int y, char c, int scale = 1, bool on = true) noexcept;
    void drawText(int x, int y, std::string_view text, int scale = 1, bool on = true,
                  bool wrap = false) noexcept;

    // Thresholds an 8-bit grayscale buffer into the framebuffer (nearest-neighbor scaled if dstW/dstH > 0).
    void drawGrayscaleImage(const uint8_t* pixels, int width, int height,
                            uint8_t threshold = 128,
                            int dstX = 0, int dstY = 0,
                            int dstW = -1, int dstH = -1) noexcept;

    // Inspection & PC debugging helpers
    std::span<const uint8_t, kBufferSize> framebuffer() const noexcept { return buffer_; }
    bool isSimulation() const noexcept;
    const std::string& fallbackReason() const noexcept { return fallbackReason_; }
    void savePbm(const std::string& path) const;
    std::string toAsciiArt(char onChar = '#', char offChar = '.') const;

private:
    Config config_{};
    std::unique_ptr<ISpiGpioTransport> transport_;
    std::array<uint8_t, kBufferSize> buffer_{};
    std::string fallbackReason_;
};

} // namespace oled

#endif // MAHJONG_HELPER_OLED_SSD1306_HPP
