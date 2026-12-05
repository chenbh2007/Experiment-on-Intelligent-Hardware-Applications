#ifndef MAHJONG_HELPER_OLED_LINUX_TRANSPORT_HPP
#define MAHJONG_HELPER_OLED_LINUX_TRANSPORT_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace oled {

enum class GpioBackend {
    Sysfs,   // Legacy /sys/class/gpio (default on Atlas 200I DK A2 lab image: DC=81, RES=128)
    CharDev, // Modern Linux /dev/gpiochipN ioctl (<linux/gpio.h>, no external libgpiod required)
};

struct GpioPinConfig {
    GpioBackend backend = GpioBackend::Sysfs;
    std::string chipPath;       // Used only when backend == CharDev (e.g. "/dev/gpiochip2")
    unsigned int line = 0;      // Global Linux GPIO number (Sysfs) or chip offset (CharDev)
    bool unexportOnClose = false; // Keep output state latched by default so display doesn't reset on exit

    static GpioPinConfig sysfs(unsigned int globalPin, bool unexportOnClose = false) {
        GpioPinConfig cfg;
        cfg.backend = GpioBackend::Sysfs;
        cfg.line = globalPin;
        cfg.unexportOnClose = unexportOnClose;
        return cfg;
    }

    static GpioPinConfig chardev(std::string chip, unsigned int lineOffset) {
        GpioPinConfig cfg;
        cfg.backend = GpioBackend::CharDev;
        cfg.chipPath = std::move(chip);
        cfg.line = lineOffset;
        return cfg;
    }
};

struct LinuxTransportConfig {
    // Defaults match Huawei Atlas 200I DK A2 + Pioneer600 expansion board (ailab.pdf 2.3.3).
    std::string spiDevice = "/dev/spidev0.0";
    uint8_t spiMode = 0;                // SPI_MODE_0 (CPOL=0, CPHA=0)
    uint32_t spiSpeedHz = 1'000'000;    // 1 MHz (safe default; SSD1306 supports up to 10 MHz)
    size_t maxSpiChunkBytes = 4096;     // Linux spidev default bufsiz is 4096 bytes
    GpioPinConfig dcPin = GpioPinConfig::sysfs(81);   // PIN 36 (GPIO16 / Huawei 2-17)
    GpioPinConfig resPin = GpioPinConfig::sysfs(128); // PIN 33 (GPIO13 / Huawei 4-00)
};

// Abstract low-level 4-wire SPI + DC/RES GPIO transport (enables unit tests & PC simulation).
class ISpiGpioTransport {
public:
    virtual ~ISpiGpioTransport() = default;

    virtual void setDc(bool high) = 0;
    virtual void setRes(bool high) = 0;
    virtual void spiWrite(std::span<const uint8_t> data) = 0;
    virtual void sleepMs(uint32_t milliseconds) = 0;
    virtual bool isSimulation() const noexcept { return false; }
};

// No-op transport for host/PC development and simulation mode.
class NullTransport final : public ISpiGpioTransport {
public:
    void setDc(bool /*high*/) override {}
    void setRes(bool /*high*/) override {}
    void spiWrite(std::span<const uint8_t> /*data*/) override {}
    void sleepMs(uint32_t /*milliseconds*/) override {}
    bool isSimulation() const noexcept override { return true; }
};

// Zero-dependency Linux user-space transport (/dev/spidevX.Y + sysfs or gpiochip ioctl).
class LinuxSpiGpioTransport final : public ISpiGpioTransport {
public:
    explicit LinuxSpiGpioTransport(const LinuxTransportConfig& config);
    ~LinuxSpiGpioTransport() noexcept override;

    LinuxSpiGpioTransport(const LinuxSpiGpioTransport&) = delete;
    LinuxSpiGpioTransport& operator=(const LinuxSpiGpioTransport&) = delete;
    LinuxSpiGpioTransport(LinuxSpiGpioTransport&&) noexcept;
    LinuxSpiGpioTransport& operator=(LinuxSpiGpioTransport&&) noexcept;

    void setDc(bool high) override;
    void setRes(bool high) override;
    void spiWrite(std::span<const uint8_t> data) override;
    void sleepMs(uint32_t milliseconds) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace oled

#endif // MAHJONG_HELPER_OLED_LINUX_TRANSPORT_HPP
