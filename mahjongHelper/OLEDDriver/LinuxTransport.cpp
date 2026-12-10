#include "LinuxTransport.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <linux/gpio.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace oled {
namespace {

std::string errnoMessage(const std::string& context, int err) {
    return context + ": " + std::strerror(err) + " (errno=" + std::to_string(err) + ")";
}

int openWithRetry(const std::string& path, int flags, int maxAttempts = 40, int sleepMs = 5) {
    int lastErr = 0;
    for (int attempt = 0; attempt < maxAttempts; ++attempt) {
        const int fd = ::open(path.c_str(), flags | O_CLOEXEC);
        if (fd >= 0) {
            return fd;
        }
        lastErr = errno;
        if (lastErr != ENOENT && lastErr != EACCES && lastErr != EBUSY) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(sleepMs));
    }
    throw std::runtime_error(errnoMessage("Failed to open " + path, lastErr));
}

class GpioOutputPin {
public:
    GpioOutputPin() = default;

    GpioOutputPin(const GpioPinConfig& cfg, bool initialHigh, const char* consumerLabel) {
        open(cfg, initialHigh, consumerLabel);
    }

    ~GpioOutputPin() noexcept {
        close();
    }

    GpioOutputPin(const GpioOutputPin&) = delete;
    GpioOutputPin& operator=(const GpioOutputPin&) = delete;

    GpioOutputPin(GpioOutputPin&& other) noexcept
        : backend_(other.backend_),
          pinNumber_(other.pinNumber_),
          unexportOnClose_(other.unexportOnClose_),
          exportedByUs_(other.exportedByUs_),
          fd_(other.fd_),
          lastValue_(other.lastValue_) {
        other.fd_ = -1;
        other.exportedByUs_ = false;
    }

    GpioOutputPin& operator=(GpioOutputPin&& other) noexcept {
        if (this != &other) {
            close();
            backend_ = other.backend_;
            pinNumber_ = other.pinNumber_;
            unexportOnClose_ = other.unexportOnClose_;
            exportedByUs_ = other.exportedByUs_;
            fd_ = other.fd_;
            lastValue_ = other.lastValue_;
            other.fd_ = -1;
            other.exportedByUs_ = false;
        }
        return *this;
    }

    void open(const GpioPinConfig& cfg, bool initialHigh, const char* consumerLabel) {
        close();
        backend_ = cfg.backend;
        pinNumber_ = cfg.line;
        unexportOnClose_ = cfg.unexportOnClose;

        if (backend_ == GpioBackend::Sysfs) {
            openSysfs(cfg.line, initialHigh);
        } else {
            openCharDev(cfg.chipPath, cfg.line, initialHigh, consumerLabel);
        }
    }

    void write(bool high) {
        if (fd_ < 0) {
            throw std::runtime_error("Attempted to write to unopened GPIO pin");
        }
        if (lastValue_ == (high ? 1 : 0)) {
            return;
        }

        if (backend_ == GpioBackend::Sysfs) {
            const char val = high ? '1' : '0';
            if (::lseek(fd_, 0, SEEK_SET) < 0) {
                throw std::runtime_error(errnoMessage("Failed to seek sysfs GPIO value", errno));
            }
            for (;;) {
                const ssize_t n = ::write(fd_, &val, 1);
                if (n == 1) {
                    break;
                }
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(errnoMessage("Failed to write sysfs GPIO value", errno));
            }
        } else {
            struct gpiohandle_data data{};
            data.values[0] = high ? 1 : 0;
            if (::ioctl(fd_, GPIOHANDLE_SET_LINE_VALUES_IOCTL, &data) < 0) {
                throw std::runtime_error(errnoMessage("GPIOHANDLE_SET_LINE_VALUES_IOCTL failed", errno));
            }
        }
        lastValue_ = high ? 1 : 0;
    }

    void close() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (backend_ == GpioBackend::Sysfs && exportedByUs_ && unexportOnClose_) {
            const int ufd = ::open("/sys/class/gpio/unexport", O_WRONLY | O_CLOEXEC);
            if (ufd >= 0) {
                const std::string pinStr = std::to_string(pinNumber_);
                const ssize_t ignored = ::write(ufd, pinStr.data(), pinStr.size());
                (void)ignored;
                ::close(ufd);
            }
        }
        exportedByUs_ = false;
        lastValue_ = -1;
    }

private:
    void openSysfs(unsigned int pin, bool initialHigh) {
        const std::string pinStr = std::to_string(pin);
        const std::string baseDir = "/sys/class/gpio/gpio" + pinStr;

        if (::access(baseDir.c_str(), F_OK) != 0) {
            const int efd = ::open("/sys/class/gpio/export", O_WRONLY | O_CLOEXEC);
            if (efd < 0) {
                throw std::runtime_error(errnoMessage("Failed to open /sys/class/gpio/export", errno));
            }
            const ssize_t written = ::write(efd, pinStr.data(), pinStr.size());
            const int writeErr = errno;
            ::close(efd);
            if (written < 0 && writeErr != EBUSY) {
                throw std::runtime_error(errnoMessage("Failed to export GPIO " + pinStr, writeErr));
            }
            if (written >= 0) {
                exportedByUs_ = true;
            }
        }

        // Wait briefly for udev/sysfs attributes to become ready.
        const std::string dirPath = baseDir + "/direction";
        const int dirFd = openWithRetry(dirPath, O_WRONLY);
        const std::string atomicDir = initialHigh ? "high" : "low";
        ssize_t n = ::write(dirFd, atomicDir.data(), atomicDir.size());
        bool setAtomicLevel = (n == static_cast<ssize_t>(atomicDir.size()));
        if (!setAtomicLevel) {
            // Fallback for GPIO drivers that only accept "out" rather than "high"/"low".
            const char outStr[] = "out";
            ::lseek(dirFd, 0, SEEK_SET);
            n = ::write(dirFd, outStr, 3);
            if (n != 3) {
                const int err = errno;
                ::close(dirFd);
                throw std::runtime_error(errnoMessage("Failed to set GPIO " + pinStr + " direction", err));
            }
        }
        ::close(dirFd);

        const std::string valPath = baseDir + "/value";
        fd_ = openWithRetry(valPath, O_WRONLY);
        if (setAtomicLevel) {
            lastValue_ = initialHigh ? 1 : 0;
        } else {
            lastValue_ = -1;
            write(initialHigh);
        }
    }

    void openCharDev(const std::string& chipPath, unsigned int lineOffset,
                     bool initialHigh, const char* consumerLabel) {
        if (chipPath.empty()) {
            throw std::invalid_argument("GPIO CharDev backend requires a non-empty chipPath (e.g. /dev/gpiochip0)");
        }

        const int chipFd = ::open(chipPath.c_str(), O_RDONLY | O_CLOEXEC);
        if (chipFd < 0) {
            throw std::runtime_error(errnoMessage("Failed to open GPIO chip " + chipPath, errno));
        }

        struct gpiohandle_request req{};
        req.lineoffsets[0] = lineOffset;
        req.flags = GPIOHANDLE_REQUEST_OUTPUT;
        req.default_values[0] = initialHigh ? 1 : 0;
        req.lines = 1;
        if (consumerLabel != nullptr) {
            std::strncpy(req.consumer_label, consumerLabel, sizeof(req.consumer_label) - 1);
        }

        if (::ioctl(chipFd, GPIO_GET_LINEHANDLE_IOCTL, &req) < 0) {
            const int err = errno;
            ::close(chipFd);
            throw std::runtime_error(errnoMessage(
                "GPIO_GET_LINEHANDLE_IOCTL failed on " + chipPath + " line " + std::to_string(lineOffset), err));
        }

        ::close(chipFd);
        fd_ = req.fd;
        lastValue_ = initialHigh ? 1 : 0;
    }

    GpioBackend backend_ = GpioBackend::Sysfs;
    unsigned int pinNumber_ = 0;
    bool unexportOnClose_ = false;
    bool exportedByUs_ = false;
    int fd_ = -1;
    int lastValue_ = -1;
};

} // namespace

struct LinuxSpiGpioTransport::Impl {
    int spiFd = -1;
    uint32_t spiSpeedHz = 1'000'000;
    uint8_t bitsPerWord = 8;
    size_t maxChunkBytes = 4096;
    std::vector<uint8_t> rxBuf;
    GpioOutputPin dcPin;
    GpioOutputPin resPin;

    explicit Impl(const LinuxTransportConfig& cfg)
        : spiSpeedHz(cfg.spiSpeedHz),
          maxChunkBytes(std::max<size_t>(1, cfg.maxSpiChunkBytes)) {
        if (cfg.spiDevice.empty()) {
            throw std::invalid_argument("spiDevice path must not be empty");
        }
        if (cfg.spiSpeedHz == 0) {
            throw std::invalid_argument("spiSpeedHz must be > 0");
        }

        spiFd = ::open(cfg.spiDevice.c_str(), O_RDWR | O_CLOEXEC);
        if (spiFd < 0) {
            throw std::runtime_error(errnoMessage("Failed to open SPI device " + cfg.spiDevice, errno));
        }

        try {
            uint8_t mode = cfg.spiMode;
            if (::ioctl(spiFd, SPI_IOC_WR_MODE, &mode) < 0) {
                throw std::runtime_error(errnoMessage("SPI_IOC_WR_MODE failed on " + cfg.spiDevice, errno));
            }
            uint32_t speed = spiSpeedHz;
            if (::ioctl(spiFd, SPI_IOC_WR_MAX_SPEED_HZ, &speed) < 0) {
                throw std::runtime_error(errnoMessage("SPI_IOC_WR_MAX_SPEED_HZ failed on " + cfg.spiDevice, errno));
            }
            if (::ioctl(spiFd, SPI_IOC_WR_BITS_PER_WORD, &bitsPerWord) < 0) {
                throw std::runtime_error(errnoMessage("SPI_IOC_WR_BITS_PER_WORD failed on " + cfg.spiDevice, errno));
            }

            // Initialize D/C low (command mode) and RES high (not in reset) before explicit init sequence.
            dcPin.open(cfg.dcPin, false, "oled-dc");
            resPin.open(cfg.resPin, true, "oled-res");
        } catch (...) {
            if (spiFd >= 0) {
                ::close(spiFd);
                spiFd = -1;
            }
            throw;
        }
    }

    ~Impl() noexcept {
        dcPin.close();
        resPin.close();
        if (spiFd >= 0) {
            ::close(spiFd);
            spiFd = -1;
        }
    }
};

LinuxSpiGpioTransport::LinuxSpiGpioTransport(const LinuxTransportConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

LinuxSpiGpioTransport::~LinuxSpiGpioTransport() noexcept = default;
LinuxSpiGpioTransport::LinuxSpiGpioTransport(LinuxSpiGpioTransport&&) noexcept = default;
LinuxSpiGpioTransport& LinuxSpiGpioTransport::operator=(LinuxSpiGpioTransport&&) noexcept = default;

void LinuxSpiGpioTransport::setDc(bool high) {
    impl_->dcPin.write(high);
}

void LinuxSpiGpioTransport::setRes(bool high) {
    impl_->resPin.write(high);
}

void LinuxSpiGpioTransport::spiWrite(std::span<const uint8_t> data) {
    if (data.empty()) {
        return;
    }
    if (impl_->spiFd < 0) {
        throw std::runtime_error("SPI device is not open");
    }

    size_t offset = 0;
    while (offset < data.size()) {
        const size_t chunk = std::min(impl_->maxChunkBytes, data.size() - offset);
        if (impl_->rxBuf.size() < chunk) {
            impl_->rxBuf.resize(chunk);
        }
        struct spi_ioc_transfer tr;
        std::memset(&tr, 0, sizeof(tr));
        tr.tx_buf = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(data.data() + offset));
        tr.rx_buf = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(impl_->rxBuf.data()));
        tr.len = static_cast<uint32_t>(chunk);
        // Leave tr.speed_hz = 0 and tr.bits_per_word = 0 so spidev uses fd defaults
        // configured via SPI_IOC_WR_MAX_SPEED_HZ / SPI_IOC_WR_BITS_PER_WORD (matching python-periphery).

        if (::ioctl(impl_->spiFd, SPI_IOC_MESSAGE(1), &tr) < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(errnoMessage(
                "SPI_IOC_MESSAGE transfer failed (len=" + std::to_string(chunk) +
                ", speed_hz=" + std::to_string(impl_->spiSpeedHz) + ")", errno));
        }
        offset += chunk;
    }
}

void LinuxSpiGpioTransport::sleepMs(uint32_t milliseconds) {
    if (milliseconds > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
    }
}

} // namespace oled
