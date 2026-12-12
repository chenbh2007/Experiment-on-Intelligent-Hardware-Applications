#include "YOLOStructure.hpp"
#include "preprocess.hpp"
#include "toml.hpp"

#include <torch/torch.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

template <typename T, size_t N>
std::array<T, N> parseScalarOrArray(const toml::node_view<const toml::node>& node,
                                    const std::array<T, N>& defaults,
                                    const std::string& fieldName) {
    if (!node) {
        return defaults;
    }
    if (const auto* arr = node.as_array()) {
        if (arr->size() != N) {
            throw std::runtime_error(
                fieldName + " expected array of length " + std::to_string(N) +
                ", got " + std::to_string(arr->size()));
        }
        std::array<T, N> out{};
        for (size_t i = 0; i < N; ++i) {
            const auto v = (*arr)[i].value<T>();
            if (!v.has_value()) {
                throw std::runtime_error(
                    fieldName + "[" + std::to_string(i) + "] has invalid type");
            }
            out[i] = *v;
        }
        return out;
    }
    const auto scalar = node.value<T>();
    if (!scalar.has_value()) {
        throw std::runtime_error(
            fieldName + " expected scalar or array of length " +
            std::to_string(N));
    }
    std::array<T, N> out{};
    out.fill(*scalar);
    return out;
}

yolo::NeckBranchConfig parseNeckBranch(
    const toml::node_view<const toml::node>& tbl,
    const yolo::NeckBranchConfig& defaults,
    const std::string& prefix) {
    yolo::NeckBranchConfig branch = defaults;
    if (!tbl) {
        return branch;
    }
    const auto numBottleneck = parseScalarOrArray<int, 2>(
        tbl["num_bottleneck"],
        {defaults.c3.num_bottleneck, defaults.c4.num_bottleneck},
        prefix + ".num_bottleneck");
    const auto rC2f = parseScalarOrArray<float, 2>(
        tbl["r_C2f"], {defaults.c3.r_C2f, defaults.c4.r_C2f}, prefix + ".r_C2f");
    const auto rBottleneck = parseScalarOrArray<float, 2>(
        tbl["r_bottleneck"],
        {defaults.c3.r_bottleneck, defaults.c4.r_bottleneck},
        prefix + ".r_bottleneck");
    const auto pBottleneck = parseScalarOrArray<int, 2>(
        tbl["p_bottleneck"],
        {defaults.c3.p_bottleneck, defaults.c4.p_bottleneck},
        prefix + ".p_bottleneck");
    const auto shortcut = parseScalarOrArray<bool, 2>(
        tbl["shortcut"],
        {defaults.c3.shortcut, defaults.c4.shortcut},
        prefix + ".shortcut");

    branch.c3.num_bottleneck = numBottleneck[0];
    branch.c4.num_bottleneck = numBottleneck[1];
    branch.c3.r_C2f = rC2f[0];
    branch.c4.r_C2f = rC2f[1];
    branch.c3.r_bottleneck = rBottleneck[0];
    branch.c4.r_bottleneck = rBottleneck[1];
    branch.c3.p_bottleneck = pBottleneck[0];
    branch.c4.p_bottleneck = pBottleneck[1];
    branch.c3.shortcut = shortcut[0];
    branch.c4.shortcut = shortcut[1];
    return branch;
}

yolo::HeadBranchConfig parseHeadBranch(
    const toml::node_view<const toml::node>& tbl,
    const yolo::HeadBranchConfig& defaults,
    const std::string& prefix) {
    yolo::HeadBranchConfig branch = defaults;
    if (!tbl) {
        return branch;
    }
    if (const auto ratioNode = tbl["hidden_ratio"]) {
        const auto ratio = ratioNode.value<float>();
        if (!ratio.has_value()) {
            throw std::runtime_error(prefix + ".hidden_ratio has invalid type");
        }
        branch.hidden_ratio = *ratio;
    }
    branch.hidden_channels = parseScalarOrArray<int, 3>(
        tbl["hidden_channels"], defaults.hidden_channels, prefix + ".hidden_channels");
    return branch;
}

yolo::YOLOConfig parseYoloConfig(const toml::table& config, int num_class) {
    yolo::YOLOConfig cfg;
    const auto yoloTbl = config["YOLO"];
    if (yoloTbl) {
        if (const auto inChNode = yoloTbl["in_channels"]) {
            const auto inCh = inChNode.value<int>();
            if (!inCh.has_value()) {
                throw std::runtime_error("YOLO.in_channels has invalid type");
            }
            cfg.backbone.in_channels = *inCh;
        }
        if (const auto locChNode = yoloTbl["loc_channels"]) {
            const auto locCh = locChNode.value<int>();
            if (!locCh.has_value()) {
                throw std::runtime_error("YOLO.loc_channels has invalid type");
            }
            cfg.head.loc_channels = *locCh;
        }

        if (const auto bbTbl = yoloTbl["backbone"]) {
            if (const auto stemNode = bbTbl["stem_channels"]) {
                const auto stem = stemNode.value<int>();
                if (!stem.has_value()) {
                    throw std::runtime_error(
                        "YOLO.backbone.stem_channels has invalid type");
                }
                cfg.backbone.stem_channels = *stem;
            }
            const auto stageCh = parseScalarOrArray<int, 4>(
                bbTbl["stage_channels"],
                {cfg.backbone.stages[0].out_channels,
                 cfg.backbone.stages[1].out_channels,
                 cfg.backbone.stages[2].out_channels,
                 cfg.backbone.stages[3].out_channels},
                "YOLO.backbone.stage_channels");
            const auto numBn = parseScalarOrArray<int, 4>(
                bbTbl["num_bottleneck"],
                {cfg.backbone.stages[0].c2f.num_bottleneck,
                 cfg.backbone.stages[1].c2f.num_bottleneck,
                 cfg.backbone.stages[2].c2f.num_bottleneck,
                 cfg.backbone.stages[3].c2f.num_bottleneck},
                "YOLO.backbone.num_bottleneck");
            const auto rC2f = parseScalarOrArray<float, 4>(
                bbTbl["r_C2f"],
                {cfg.backbone.stages[0].c2f.r_C2f,
                 cfg.backbone.stages[1].c2f.r_C2f,
                 cfg.backbone.stages[2].c2f.r_C2f,
                 cfg.backbone.stages[3].c2f.r_C2f},
                "YOLO.backbone.r_C2f");
            const auto rBn = parseScalarOrArray<float, 4>(
                bbTbl["r_bottleneck"],
                {cfg.backbone.stages[0].c2f.r_bottleneck,
                 cfg.backbone.stages[1].c2f.r_bottleneck,
                 cfg.backbone.stages[2].c2f.r_bottleneck,
                 cfg.backbone.stages[3].c2f.r_bottleneck},
                "YOLO.backbone.r_bottleneck");
            const auto pBn = parseScalarOrArray<int, 4>(
                bbTbl["p_bottleneck"],
                {cfg.backbone.stages[0].c2f.p_bottleneck,
                 cfg.backbone.stages[1].c2f.p_bottleneck,
                 cfg.backbone.stages[2].c2f.p_bottleneck,
                 cfg.backbone.stages[3].c2f.p_bottleneck},
                "YOLO.backbone.p_bottleneck");
            const auto shortcut = parseScalarOrArray<bool, 4>(
                bbTbl["shortcut"],
                {cfg.backbone.stages[0].c2f.shortcut,
                 cfg.backbone.stages[1].c2f.shortcut,
                 cfg.backbone.stages[2].c2f.shortcut,
                 cfg.backbone.stages[3].c2f.shortcut},
                "YOLO.backbone.shortcut");

            for (size_t i = 0; i < 4; ++i) {
                cfg.backbone.stages[i].out_channels = stageCh[i];
                cfg.backbone.stages[i].c2f.num_bottleneck = numBn[i];
                cfg.backbone.stages[i].c2f.r_C2f = rC2f[i];
                cfg.backbone.stages[i].c2f.r_bottleneck = rBn[i];
                cfg.backbone.stages[i].c2f.p_bottleneck = pBn[i];
                cfg.backbone.stages[i].c2f.shortcut = shortcut[i];
            }
        }

        if (const auto neckTbl = yoloTbl["neck"]) {
            cfg.neck.channels = parseScalarOrArray<int, 3>(
                neckTbl["channels"], cfg.neck.channels, "YOLO.neck.channels");
            cfg.neck.fpn =
                parseNeckBranch(neckTbl["fpn"], cfg.neck.fpn, "YOLO.neck.fpn");
            cfg.neck.pan =
                parseNeckBranch(neckTbl["pan"], cfg.neck.pan, "YOLO.neck.pan");
        }

        if (const auto headTbl = yoloTbl["head"]) {
            cfg.head.locate = parseHeadBranch(
                headTbl["locate"], cfg.head.locate, "YOLO.head.locate");
            cfg.head.classify = parseHeadBranch(
                headTbl["classify"], cfg.head.classify, "YOLO.head.classify");
        }
    }

    cfg.head.num_classes = num_class;
    return cfg;
}

int resolveNumClasses(const toml::table& config, int argc, char** argv) {
    if (argc >= 8) {
        const int n = std::stoi(argv[7]);
        if (n <= 0) {
            throw std::runtime_error("num_classes must be > 0, got " +
                                     std::to_string(n));
        }
        return n;
    }
    const auto dataTbl = config["data"];
    const auto dataYamlNode = dataTbl["data_yaml"];
    const auto dataYaml = dataYamlNode.value<std::string>();
    if (!dataYaml.has_value() || dataYaml->empty()) {
        throw std::runtime_error(
            "Missing [data].data_yaml in config.toml and num_classes was not provided.");
    }
    if (yolo::initGestureMap(*dataYaml) != 0 || yolo::gesture_classes.empty()) {
        throw std::runtime_error("Failed to load classes from data_yaml: " +
                                 *dataYaml);
    }
    return static_cast<int>(yolo::gesture_classes.size());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <config.toml> <input_pt> <output_pt>"
                  << " <old_in_channels> <new_in_channels>"
                  << " [init_mode=zero|mean|normal] [num_classes]"
                  << std::endl;
        return -1;
    }

    try {
        const std::string config_path = argv[1];
        const std::string input_pt = argv[2];
        const std::string output_pt = argv[3];
        const int old_in_channels = std::stoi(argv[4]);
        const int new_in_channels = std::stoi(argv[5]);
        const std::string init_mode = (argc >= 7) ? argv[6] : "zero";

        if (old_in_channels <= 0 || new_in_channels <= old_in_channels) {
            std::cerr << "Invalid input channel counts: old=" << old_in_channels
                      << ", new=" << new_in_channels
                      << " (require 0 < old < new)." << std::endl;
            return -1;
        }
        if (init_mode != "zero" && init_mode != "mean" && init_mode != "normal") {
            std::cerr << "Invalid init_mode '" << init_mode
                      << "' (expected zero, mean, or normal)." << std::endl;
            return -1;
        }
        if (!std::filesystem::exists(input_pt)) {
            std::cerr << "Input checkpoint does not exist: " << input_pt
                      << std::endl;
            return -1;
        }

        const auto config = toml::parse_file(config_path);
        const int num_classes = resolveNumClasses(config, argc, argv);

        auto old_cfg = parseYoloConfig(config, num_classes);
        old_cfg.backbone.in_channels = old_in_channels;
        auto new_cfg = old_cfg;
        new_cfg.backbone.in_channels = new_in_channels;

        auto old_net = std::make_shared<yolo::YOLO>(old_cfg);
        auto new_net = std::make_shared<yolo::YOLO>(new_cfg);
        torch::load(old_net, input_pt, torch::kCPU);

        const int64_t added_channels = new_in_channels - old_in_channels;

        torch::NoGradGuard no_grad;

        auto old_buffers = old_net->named_buffers(true);
        auto new_buffers = new_net->named_buffers(true);
        if (old_buffers.size() != new_buffers.size()) {
            throw std::runtime_error(
                "Buffer count mismatch between old and new models");
        }
        for (const auto& item : old_buffers) {
            auto* dst = new_buffers.find(item.key());
            if (dst == nullptr || dst->sizes() != item.value().sizes()) {
                throw std::runtime_error("Buffer mismatch at key: " +
                                         item.key());
            }
            dst->copy_(item.value());
        }

        auto old_params = old_net->named_parameters(true);
        auto new_params = new_net->named_parameters(true);
        if (old_params.size() != new_params.size()) {
            throw std::runtime_error(
                "Parameter count mismatch between old and new models");
        }

        size_t copied_count = 0;
        size_t expanded_count = 0;
        for (const auto& item : old_params) {
            auto* dst = new_params.find(item.key());
            if (dst == nullptr) {
                throw std::runtime_error("Missing parameter key in new model: " +
                                         item.key());
            }
            const torch::Tensor& src = item.value();
            if (dst->sizes() == src.sizes()) {
                dst->copy_(src);
                ++copied_count;
                continue;
            }
            if (src.dim() == 4 && dst->dim() == 4 &&
                src.size(0) == dst->size(0) &&
                src.size(1) == old_in_channels &&
                dst->size(1) == new_in_channels &&
                src.size(2) == dst->size(2) &&
                src.size(3) == dst->size(3)) {
                dst->narrow(1, 0, old_in_channels).copy_(src);
                auto added = dst->narrow(1, old_in_channels, added_channels);
                if (init_mode == "zero") {
                    added.zero_();
                } else if (init_mode == "mean") {
                    added.copy_(src.mean(1, true).expand(
                        {src.size(0), added_channels, src.size(2), src.size(3)}));
                    dst->mul_(static_cast<float>(old_in_channels) /
                              static_cast<float>(new_in_channels));
                } else {
                    torch::nn::init::normal_(added, 0.0, 0.01);
                }
                ++expanded_count;
                std::cout << "[Expand] " << item.key() << ": " << src.sizes()
                          << " -> " << dst->sizes()
                          << " (init=" << init_mode << ")" << std::endl;
                continue;
            }
            throw std::runtime_error("Unexpected shape mismatch at key: " +
                                     item.key());
        }

        if (expanded_count != 1) {
            throw std::runtime_error(
                "Expected 1 expanded input conv tensor (backbone.cv1.conv.weight), got " +
                std::to_string(expanded_count));
        }

        const auto out_parent = std::filesystem::path(output_pt).parent_path();
        if (!out_parent.empty()) {
            std::filesystem::create_directories(out_parent);
        }
        torch::save(new_net, output_pt);

        std::cout << "Saved expanded model to " << output_pt << "\n"
                  << "  buffers_copied=" << old_buffers.size()
                  << ", params_copied=" << copied_count
                  << ", params_expanded=" << expanded_count
                  << ", init_mode=" << init_mode
                  << ", num_classes=" << num_classes << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
