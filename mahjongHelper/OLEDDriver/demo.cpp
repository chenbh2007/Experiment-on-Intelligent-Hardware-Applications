#include "SSD1306.hpp"

#include <csignal>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>

namespace {

volatile std::sig_atomic_t gStopRequested = 0;

void handleSignal(int /*sig*/) {
    gStopRequested = 1;
}

void printUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << "  --spi <path>          SPI device path (default: /dev/spidev0.0)\n"
        << "  --speed <hz>          SPI clock speed in Hz (default: 1000000)\n"
        << "  --dc <pin>            Sysfs GPIO number for D/C (default: 81)\n"
        << "  --res <pin>           Sysfs GPIO number for RES (default: 128)\n"
        << "  --dc-chip <path>      Use CharDev GPIO chip for D/C (e.g. /dev/gpiochip2)\n"
        << "  --res-chip <path>     Use CharDev GPIO chip for RES (e.g. /dev/gpiochip4)\n"
        << "  --contrast <0..255>   Display contrast (default: 207 / 0xCF)\n"
        << "  --rotate180           Rotate display by 180 degrees\n"
        << "  --invert              Invert display colors\n"
        << "  --text <string>       Custom text to display (supports \\n)\n"
        << "  --sim                 Force simulation mode (no hardware access)\n"
        << "  --fallback-sim        Fall back to simulation if hardware open fails\n"
        << "  --ascii               Print 128x64 ASCII preview to stdout\n"
        << "  --save-pbm <path>     Save framebuffer as binary PBM image\n"
        << "  --help                Show this help message\n";
}

std::string unescapeNewlines(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') {
            out.push_back('\n');
            ++i;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);

    oled::SSD1306::Config cfg;
    bool forceSim = false;
    bool printAscii = false;
    std::string customText;
    std::string savePbmPath;
    std::string dcChip;
    std::string resChip;
    unsigned int dcLine = 81;
    unsigned int resLine = 128;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto requireValue = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Missing value for " + flag);
                }
                return argv[++i];
            };

            if (arg == "--help" || arg == "-h") {
                printUsage(argv[0]);
                return 0;
            } else if (arg == "--spi") {
                cfg.transport.spiDevice = requireValue(arg);
            } else if (arg == "--speed") {
                cfg.transport.spiSpeedHz = static_cast<uint32_t>(std::stoul(requireValue(arg)));
            } else if (arg == "--dc") {
                dcLine = static_cast<unsigned int>(std::stoul(requireValue(arg)));
            } else if (arg == "--res") {
                resLine = static_cast<unsigned int>(std::stoul(requireValue(arg)));
            } else if (arg == "--dc-chip") {
                dcChip = requireValue(arg);
            } else if (arg == "--res-chip") {
                resChip = requireValue(arg);
            } else if (arg == "--contrast") {
                const unsigned long val = std::stoul(requireValue(arg));
                if (val > 255) {
                    throw std::invalid_argument("--contrast must be in range 0..255");
                }
                cfg.contrast = static_cast<uint8_t>(val);
            } else if (arg == "--rotate180") {
                cfg.rotate180 = true;
            } else if (arg == "--invert") {
                cfg.invertDisplay = true;
            } else if (arg == "--text") {
                customText = unescapeNewlines(requireValue(arg));
            } else if (arg == "--sim") {
                forceSim = true;
            } else if (arg == "--fallback-sim") {
                cfg.allowSimulationFallback = true;
            } else if (arg == "--ascii") {
                printAscii = true;
            } else if (arg == "--save-pbm") {
                savePbmPath = requireValue(arg);
            } else {
                throw std::invalid_argument("Unknown option: " + arg);
            }
        }

        cfg.transport.dcPin = dcChip.empty()
                                  ? oled::GpioPinConfig::sysfs(dcLine)
                                  : oled::GpioPinConfig::chardev(dcChip, dcLine);
        cfg.transport.resPin = resChip.empty()
                                   ? oled::GpioPinConfig::sysfs(resLine)
                                   : oled::GpioPinConfig::chardev(resChip, resLine);

        std::unique_ptr<oled::SSD1306> display;
        if (forceSim) {
            display = std::make_unique<oled::SSD1306>(std::make_unique<oled::NullTransport>(), cfg);
        } else {
            display = std::make_unique<oled::SSD1306>(cfg);
        }

        if (display->isSimulation()) {
            std::cout << "[OLED] Running in simulation mode";
            if (!display->fallbackReason().empty()) {
                std::cout << " (" << display->fallbackReason() << ")";
            }
            std::cout << ".\n";
        } else {
            std::cout << "[OLED] Connected on " << cfg.transport.spiDevice
                      << " @ " << cfg.transport.spiSpeedHz << " Hz.\n";
        }

        display->clear();
        if (!customText.empty()) {
            display->drawText(0, 0, customText, 1, true, true);
        } else {
            // Sample Riichi Mahjong Helper HUD layout
            display->drawRect(0, 0, oled::SSD1306::kWidth, oled::SSD1306::kHeight);
            display->fillRect(0, 0, oled::SSD1306::kWidth, 12, true);
            display->drawText(4, 2, "MAHJONG HELPER", 1, false);

            display->drawText(4, 16, "Hand: 123m 456p 78s", 1, true);
            display->drawText(4, 28, "Cut : 0p", 2, true);
            display->drawHLine(2, 47, oled::SSD1306::kWidth - 4, true);
            display->drawText(4, 51, "Wait: 6s 9s  SH:0", 1, true);
        }

        if (!gStopRequested) {
            display->display();
        }

        if (!savePbmPath.empty()) {
            display->savePbm(savePbmPath);
            std::cout << "[OLED] Saved PBM preview to " << savePbmPath << "\n";
        }

        if (printAscii) {
            std::cout << display->toAsciiArt('#', ' ');
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[OLED Error] " << ex.what() << "\n";
        return 1;
    }
}
