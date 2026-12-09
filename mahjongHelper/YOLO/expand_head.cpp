#include "YOLOStructure.hpp"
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

bool trailing_dims_equal(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.dim() != b.dim() || a.dim() < 1) {
        return false;
    }
    for (int64_t d = 1; d < a.dim(); ++d) {
        if (a.size(d) != b.size(d)) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <config.toml> <input_pt> <output_pt>"
                  << " <old_num_classes> <new_num_classes> [prior_prob=0.01]"
                  << std::endl;
        return -1;
    }

    try {
        const std::string config_path = argv[1];
        const std::string input_pt = argv[2];
        const std::string output_pt = argv[3];
        const int old_num_classes = std::stoi(argv[4]);
        const int new_num_classes = std::stoi(argv[5]);
        const double prior_prob = (argc >= 7) ? std::stod(argv[6]) : 0.01;

        if (old_num_classes <= 0 || new_num_classes <= old_num_classes) {
            std::cerr << "Invalid class counts: old=" << old_num_classes
                      << ", new=" << new_num_classes
                      << " (require 0 < old < new)." << std::endl;
            return -1;
        }
        if (prior_prob <= 0.0 || prior_prob >= 1.0) {
            std::cerr << "prior_prob must be in (0, 1), got " << prior_prob
                      << std::endl;
            return -1;
        }
        if (!std::filesystem::exists(input_pt)) {
            std::cerr << "Input checkpoint does not exist: " << input_pt
                      << std::endl;
            return -1;
        }

        const auto config = toml::parse_file(config_path);
        const auto old_cfg = parseYoloConfig(config, old_num_classes);
        const auto new_cfg = parseYoloConfig(config, new_num_classes);

        auto old_net = std::make_shared<yolo::YOLO>(old_cfg);
        auto new_net = std::make_shared<yolo::YOLO>(new_cfg);
        torch::load(old_net, input_pt, torch::kCPU);

        const float prior_bias =
            static_cast<float>(-std::log((1.0 - prior_prob) / prior_prob));
        const int64_t added_classes = new_num_classes - old_num_classes;

        torch::NoGradGuard no_grad;

        auto old_buffers = old_net->named_buffers(true);
        auto new_buffers = new_net->named_buffers(true);
        if (old_buffers.size() != new_buffers.size()) {
            throw std::runtime_error("Buffer count mismatch between old and new models");
        }
        for (const auto& item : old_buffers) {
            auto* dst = new_buffers.find(item.key());
            if (dst == nullptr || dst->sizes() != item.value().sizes()) {
                throw std::runtime_error("Buffer mismatch at key: " + item.key());
            }
            dst->copy_(item.value());
        }

        auto old_params = old_net->named_parameters(true);
        auto new_params = new_net->named_parameters(true);
        if (old_params.size() != new_params.size()) {
            throw std::runtime_error("Parameter count mismatch between old and new models");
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
            if (src.size(0) == old_num_classes &&
                dst->size(0) == new_num_classes &&
                trailing_dims_equal(src, *dst)) {
                dst->narrow(0, 0, old_num_classes).copy_(src);
                auto added = dst->narrow(0, old_num_classes, added_classes);
                if (dst->dim() == 4) {
                    torch::nn::init::normal_(added, 0.0, 0.01);
                } else if (dst->dim() == 1) {
                    added.fill_(prior_bias);
                } else {
                    throw std::runtime_error(
                        "Unsupported tensor dim for expansion at key: " +
                        item.key());
                }
                ++expanded_count;
                std::cout << "[Expand] " << item.key() << ": " << src.sizes()
                          << " -> " << dst->sizes() << std::endl;
                continue;
            }
            throw std::runtime_error("Unexpected shape mismatch at key: " +
                                     item.key());
        }

        if (expanded_count != 6) {
            throw std::runtime_error(
                "Expected 6 expanded ClassifyHead tensors (3 weights + 3 biases), got " +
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
                  << ", prior_bias=" << prior_bias << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
