#ifndef YOLO_net
#define YOLO_net

#include <torch/torch.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace yolo {

struct C2fBlockConfig {
    float r_C2f = 0.5f;         // middle_channels = static_cast<int>(out_channels * r_C2f)
    float r_bottleneck = 0.5f;  // hidden_channels = static_cast<int>(out_channels * r_bottleneck)
    int num_bottleneck = 1;
    int p_bottleneck = 1;
    bool shortcut = true;
};

struct C2fConfig {
    int in_channels = 0;
    int middle_channels = 0;
    int out_channels = 0;
    int hidden_channels = 0;
    int num_bottleneck = 1;
    int p = 1;
    bool shortcut = false;

    static C2fConfig fromBlock(int in_ch, int out_ch, const C2fBlockConfig& blk) {
        return C2fConfig{
            .in_channels = in_ch,
            .middle_channels = static_cast<int>(out_ch * blk.r_C2f),
            .out_channels = out_ch,
            .hidden_channels = static_cast<int>(out_ch * blk.r_bottleneck),
            .num_bottleneck = blk.num_bottleneck,
            .p = blk.p_bottleneck,
            .shortcut = blk.shortcut,
        };
    }
};

struct BackboneStageConfig {
    int out_channels = 64;
    C2fBlockConfig c2f{};
};

struct BackboneConfig {
    int in_channels = 3;
    int stem_channels = 32;  // cv1 output channels
    // Stages corresponding to c2f2 (P2), c2f3 (P3), c2f4 (P4), c2f5 (P5)
    std::array<BackboneStageConfig, 4> stages = {{
        {.out_channels = 64,
         .c2f = {.r_C2f = 0.5f,
                 .r_bottleneck = 0.5f,
                 .num_bottleneck = 1,
                 .p_bottleneck = 1,
                 .shortcut = true}},
        {.out_channels = 128,
         .c2f = {.r_C2f = 0.5f,
                 .r_bottleneck = 0.5f,
                 .num_bottleneck = 2,
                 .p_bottleneck = 1,
                 .shortcut = true}},
        {.out_channels = 256,
         .c2f = {.r_C2f = 0.5f,
                 .r_bottleneck = 0.5f,
                 .num_bottleneck = 2,
                 .p_bottleneck = 1,
                 .shortcut = true}},
        {.out_channels = 512,
         .c2f = {.r_C2f = 0.5f,
                 .r_bottleneck = 0.5f,
                 .num_bottleneck = 1,
                 .p_bottleneck = 1,
                 .shortcut = true}},
    }};

    int p3Channels() const { return stages[1].out_channels; }
    int p4Channels() const { return stages[2].out_channels; }
    int p5Channels() const { return stages[3].out_channels; }
    std::array<int, 3> pyramidChannels() const {
        return {p3Channels(), p4Channels(), p5Channels()};
    }
};

struct NeckBranchConfig {
    // Independent C2f configs for c3 and c4 within FPN or PAN
    C2fBlockConfig c3{.r_C2f = 0.5f,
                      .r_bottleneck = 0.5f,
                      .num_bottleneck = 1,
                      .p_bottleneck = 1,
                      .shortcut = false};
    C2fBlockConfig c4{.r_C2f = 0.5f,
                      .r_bottleneck = 0.5f,
                      .num_bottleneck = 1,
                      .p_bottleneck = 1,
                      .shortcut = false};
};

struct NeckConfig {
    // Independent pyramid output channels for {P3, P4, P5}
    std::array<int, 3> channels = {128, 256, 512};
    NeckBranchConfig fpn{};
    NeckBranchConfig pan{};
};

struct HeadBranchConfig {
    // Hidden channels for {P3, P4, P5}; any entry <= 0 falls back to static_cast<int>(in_channel * hidden_ratio)
    std::array<int, 3> hidden_channels = {0, 0, 0};
    float hidden_ratio = 0.5f;

    int resolveHiddenChannels(size_t level, int in_channel) const {
        if (hidden_channels[level] > 0) {
            return hidden_channels[level];
        }
        return static_cast<int>(in_channel * hidden_ratio);
    }
};

struct HeadConfig {
    int num_classes = 38;
    int loc_channels = 7;
    HeadBranchConfig locate{};
    HeadBranchConfig classify{};
};

struct YOLOConfig {
    BackboneConfig backbone{};
    NeckConfig neck{};
    HeadConfig head{};
};

inline void validateC2fBlock(int out_ch,
                             const C2fBlockConfig& blk,
                             const char* name) {
    TORCH_CHECK(out_ch > 0, name, ": out_channels must be > 0");
    TORCH_CHECK(blk.num_bottleneck >= 0, name, ": num_bottleneck must be >= 0");
    TORCH_CHECK(blk.p_bottleneck >= 0, name, ": p_bottleneck must be >= 0");
    TORCH_CHECK(static_cast<int>(out_ch * blk.r_C2f) > 0,
                name,
                ": C2f middle_channels must be > 0");
    TORCH_CHECK(static_cast<int>(out_ch * blk.r_bottleneck) > 0,
                name,
                ": C2f hidden_channels must be > 0");
}

inline void validateBackboneConfig(const BackboneConfig& cfg) {
    TORCH_CHECK(cfg.in_channels > 0, "BackboneConfig.in_channels must be > 0");
    TORCH_CHECK(cfg.stem_channels > 0,
                "BackboneConfig.stem_channels must be > 0");
    constexpr std::array<const char*, 4> stage_names = {
        "backbone.c2f2", "backbone.c2f3", "backbone.c2f4", "backbone.c2f5"};
    for (size_t i = 0; i < cfg.stages.size(); ++i) {
        validateC2fBlock(
            cfg.stages[i].out_channels, cfg.stages[i].c2f, stage_names[i]);
    }
}

inline void validateNeckConfig(const NeckConfig& cfg) {
    for (size_t i = 0; i < cfg.channels.size(); ++i) {
        TORCH_CHECK(cfg.channels[i] > 0,
                    "NeckConfig.channels[",
                    i,
                    "] must be > 0");
    }
    validateC2fBlock(cfg.channels[0], cfg.fpn.c3, "neck.fpn.c3");
    validateC2fBlock(cfg.channels[1], cfg.fpn.c4, "neck.fpn.c4");
    validateC2fBlock(cfg.channels[1], cfg.pan.c3, "neck.pan.c3");
    validateC2fBlock(cfg.channels[2], cfg.pan.c4, "neck.pan.c4");
}

inline void validateHeadConfig(const std::array<int, 3>& neck_channels,
                               const HeadConfig& cfg) {
    TORCH_CHECK(cfg.num_classes > 0, "HeadConfig.num_classes must be > 0");
    TORCH_CHECK(cfg.loc_channels > 0, "HeadConfig.loc_channels must be > 0");
    for (size_t l = 0; l < 3; ++l) {
        TORCH_CHECK(
            neck_channels[l] > 0, "Head input neck_channels[", l, "] must be > 0");
        TORCH_CHECK(
            cfg.locate.resolveHiddenChannels(l, neck_channels[l]) > 0,
            "HeadConfig.locate hidden_channels at level ",
            l,
            " must be > 0");
        TORCH_CHECK(
            cfg.classify.resolveHiddenChannels(l, neck_channels[l]) > 0,
            "HeadConfig.classify hidden_channels at level ",
            l,
            " must be > 0");
    }
}

inline void validateYOLOConfig(const YOLOConfig& cfg) {
    validateBackboneConfig(cfg.backbone);
    validateNeckConfig(cfg.neck);
    validateHeadConfig(cfg.neck.channels, cfg.head);
}

struct Conv : torch::nn::Module {
    torch::nn::Conv2d conv{nullptr};
    torch::nn::BatchNorm2d bn{nullptr};

    Conv(int in_channel, int out_channel, int kernel_size, int s = 1, int p = 0) {
        conv = register_module(
            "conv",
            torch::nn::Conv2d(
                torch::nn::Conv2dOptions(in_channel, out_channel, kernel_size)
                    .stride(s)
                    .padding(p)
                    .bias(false)));
        bn = register_module("bn", torch::nn::BatchNorm2d(out_channel));
    }

    torch::Tensor forward(torch::Tensor input) {
        torch::Tensor x = conv->forward(input);
        x = bn->forward(x);
        return torch::silu(x);
    }
};

struct bottleneck : torch::nn::Module {
    std::shared_ptr<Conv> conv1;
    std::shared_ptr<Conv> conv2;
    bool act_shortcut;

    bottleneck(int in_channel,
               int out_channel,
               int hidden_channel,
               int p = 1,
               bool shortcut = true) {
        conv1 = register_module(
            "conv1", std::make_shared<Conv>(in_channel, hidden_channel, 1, 1, 0));
        conv2 = register_module(
            "conv2", std::make_shared<Conv>(hidden_channel, out_channel, 3, 1, p));
        act_shortcut = (shortcut && in_channel == out_channel && p == 1);
    }

    torch::Tensor forward(torch::Tensor input) {
        torch::Tensor x = conv2->forward(conv1->forward(input));
        if (act_shortcut) {
            return x + input;
        }
        return x;
    }
};

struct C2f : torch::nn::Module {
    std::shared_ptr<Conv> conv1;
    std::shared_ptr<Conv> conv2;
    torch::nn::ModuleList bns;
    int c_mid;

    explicit C2f(const C2fConfig& cfg) {
        TORCH_CHECK(cfg.in_channels > 0 && cfg.middle_channels > 0 &&
                        cfg.out_channels > 0 && cfg.hidden_channels > 0 &&
                        cfg.num_bottleneck >= 0,
                    "Invalid C2fConfig");
        bns = register_module("bns", torch::nn::ModuleList());
        for (int i = 0; i < cfg.num_bottleneck; ++i) {
            bns->push_back(std::make_shared<bottleneck>(cfg.middle_channels,
                                                        cfg.middle_channels,
                                                        cfg.hidden_channels,
                                                        cfg.p,
                                                        cfg.shortcut));
        }
        c_mid = cfg.middle_channels;
        conv1 = register_module(
            "conv1",
            std::make_shared<Conv>(
                cfg.in_channels, 2 * cfg.middle_channels, 1, 1, 0));
        conv2 = register_module(
            "conv2",
            std::make_shared<Conv>((cfg.num_bottleneck + 2) * cfg.middle_channels,
                                   cfg.out_channels,
                                   1,
                                   1,
                                   0));
    }

    torch::Tensor forward(torch::Tensor input) {
        torch::Tensor x = conv1->forward(input);
        std::vector<int64_t> sections = {c_mid, c_mid};
        std::vector<torch::Tensor> parts = torch::split(x, sections, 1);
        torch::Tensor y = parts[1];
        for (auto& bn : *bns) {
            y = bn->as<bottleneck>()->forward(y);
            parts.push_back(y);
        }
        torch::Tensor output = torch::cat(parts, 1);
        return conv2->forward(output);
    }
};

struct Backbone : torch::nn::Module {
    std::shared_ptr<Conv> cv1, cv2, cv3, cv4, cv5;
    std::shared_ptr<C2f> c2, c3, c4, c5;
    torch::nn::ModuleList SPPF;

    explicit Backbone(const BackboneConfig& cfg) {
        validateBackboneConfig(cfg);
        const int c2_ch = cfg.stages[0].out_channels;
        const int c3_ch = cfg.stages[1].out_channels;
        const int c4_ch = cfg.stages[2].out_channels;
        const int c5_ch = cfg.stages[3].out_channels;

        cv1 = register_module(
            "cv1",
            std::make_shared<Conv>(cfg.in_channels, cfg.stem_channels, 3, 2, 1));
        cv2 = register_module(
            "cv2", std::make_shared<Conv>(cfg.stem_channels, c2_ch, 3, 2, 1));
        cv3 = register_module(
            "cv3", std::make_shared<Conv>(c2_ch, c3_ch, 3, 2, 1));
        cv4 = register_module(
            "cv4", std::make_shared<Conv>(c3_ch, c4_ch, 3, 2, 1));
        cv5 = register_module(
            "cv5", std::make_shared<Conv>(c4_ch, c5_ch, 3, 2, 1));

        auto makeStageC2f = [](const BackboneStageConfig& stage) {
            return std::make_shared<C2f>(C2fConfig::fromBlock(
                stage.out_channels, stage.out_channels, stage.c2f));
        };
        c2 = register_module("c2f2", makeStageC2f(cfg.stages[0]));
        c3 = register_module("c2f3", makeStageC2f(cfg.stages[1]));
        c4 = register_module("c2f4", makeStageC2f(cfg.stages[2]));
        c5 = register_module("c2f5", makeStageC2f(cfg.stages[3]));

        SPPF = register_module("SPPF", torch::nn::ModuleList());
        SPPF->push_back(torch::nn::MaxPool2d(
            torch::nn::MaxPool2dOptions(5).stride(1).padding(2)));
        SPPF->push_back(std::make_shared<Conv>(c5_ch * 4, c5_ch, 1, 1, 0));
    }

    std::vector<torch::Tensor> forward(torch::Tensor input) {
        torch::Tensor x = c2->forward(cv2->forward(cv1->forward(input)));
        std::vector<torch::Tensor> output;
        x = c3->forward(cv3->forward(x));
        output.push_back(x);
        x = c4->forward(cv4->forward(x));
        output.push_back(x);
        x = c5->forward(cv5->forward(x));
        torch::Tensor y = x;
        for (int i = 0; i < 3; ++i) {
            x = SPPF[0]->as<torch::nn::MaxPool2d>()->forward(x);
            y = torch::cat({x, y}, 1);
        }
        y = SPPF[1]->as<Conv>()->forward(y);
        output.push_back(y);
        return output;
    }
};

struct FPN : torch::nn::Module {
    std::shared_ptr<Conv> cv3, cv4, cv5;
    std::shared_ptr<C2f> c4, c3;

    FPN(const std::array<int, 3>& in_channels, const NeckConfig& cfg) {
        validateNeckConfig(cfg);
        const int p3_out = cfg.channels[0];
        const int p4_out = cfg.channels[1];
        const int p5_out = cfg.channels[2];

        TORCH_CHECK(in_channels[0] > 0 && in_channels[1] > 0 &&
                        in_channels[2] > 0,
                    "FPN input channels must be > 0");

        cv5 = register_module(
            "cv5", std::make_shared<Conv>(in_channels[2], p5_out, 1, 1, 0));
        cv4 = register_module(
            "cv4", std::make_shared<Conv>(in_channels[1], p4_out, 1, 1, 0));
        cv3 = register_module(
            "cv3", std::make_shared<Conv>(in_channels[0], p3_out, 1, 1, 0));

        c4 = register_module(
            "c4",
            std::make_shared<C2f>(
                C2fConfig::fromBlock(p5_out + p4_out, p4_out, cfg.fpn.c4)));
        c3 = register_module(
            "c3",
            std::make_shared<C2f>(
                C2fConfig::fromBlock(p4_out + p3_out, p3_out, cfg.fpn.c3)));
    }

    std::vector<torch::Tensor> forward(std::vector<torch::Tensor> input) {
        torch::Tensor x = cv5->forward(input[2]);
        torch::Tensor y = cv4->forward(input[1]);
        torch::Tensor z = cv3->forward(input[0]);
        y = torch::cat(
            {torch::upsample_nearest2d(x, {y.size(2), y.size(3)}), y}, 1);
        y = c4->forward(y);
        z = torch::cat(
            {torch::upsample_nearest2d(y, {z.size(2), z.size(3)}), z}, 1);
        z = c3->forward(z);
        return {z, y, x};
    }
};

struct PAN : torch::nn::Module {
    std::shared_ptr<Conv> cv3, cv4;
    std::shared_ptr<C2f> c3, c4;

    explicit PAN(const NeckConfig& cfg) {
        validateNeckConfig(cfg);
        const int p3 = cfg.channels[0];
        const int p4 = cfg.channels[1];
        const int p5 = cfg.channels[2];

        cv3 = register_module("cv3", std::make_shared<Conv>(p3, p3, 3, 2, 1));
        cv4 = register_module("cv4", std::make_shared<Conv>(p4, p4, 3, 2, 1));

        c3 = register_module(
            "c3",
            std::make_shared<C2f>(C2fConfig::fromBlock(p3 + p4, p4, cfg.pan.c3)));
        c4 = register_module(
            "c4",
            std::make_shared<C2f>(C2fConfig::fromBlock(p4 + p5, p5, cfg.pan.c4)));
    }

    std::vector<torch::Tensor> forward(std::vector<torch::Tensor> input) {
        torch::Tensor x = input[0];
        torch::Tensor y = input[1];
        torch::Tensor z = input[2];
        y = torch::cat({cv3->forward(x), y}, 1);
        y = c3->forward(y);
        z = torch::cat({cv4->forward(y), z}, 1);
        z = c4->forward(z);
        return {x, y, z};
    }
};

struct Neck : torch::nn::Module {
    std::shared_ptr<FPN> fpn;
    std::shared_ptr<PAN> pan;

    Neck(const std::array<int, 3>& in_channels, const NeckConfig& cfg) {
        validateNeckConfig(cfg);
        fpn = register_module("FPN", std::make_shared<FPN>(in_channels, cfg));
        pan = register_module("PAN", std::make_shared<PAN>(cfg));
    }

    std::vector<torch::Tensor> forward(std::vector<torch::Tensor> input) {
        return pan->forward(fpn->forward(input));
    }
};

struct SingleHead : torch::nn::Module {
    std::shared_ptr<Conv> in;
    std::shared_ptr<Conv> middle;
    torch::nn::Conv2d out{nullptr};

    SingleHead(int in_channel, int hidden_channel, int out_channel) {
        TORCH_CHECK(in_channel > 0 && hidden_channel > 0 && out_channel > 0,
                    "Invalid SingleHead channels");
        in = register_module(
            "in_conv", std::make_shared<Conv>(in_channel, hidden_channel, 3, 1, 1));
        middle = register_module(
            "mid", std::make_shared<Conv>(hidden_channel, hidden_channel, 3, 1, 1));
        out = register_module(
            "out",
            torch::nn::Conv2d(
                torch::nn::Conv2dOptions(hidden_channel, out_channel, 1)
                    .stride(1)
                    .padding(0)));
    }

    torch::Tensor forward(torch::Tensor input) {
        return out->forward(middle->forward(in->forward(input)));
    }
};

struct Head : torch::nn::Module {
    std::shared_ptr<SingleHead> LocateHeadP3, LocateHeadP4, LocateHeadP5;
    std::shared_ptr<SingleHead> ClassifyHeadP3, ClassifyHeadP4, ClassifyHeadP5;

    Head(const std::array<int, 3>& in_channels, const HeadConfig& cfg) {
        validateHeadConfig(in_channels, cfg);
        LocateHeadP3 = register_module(
            "LocateHeadP3",
            std::make_shared<SingleHead>(
                in_channels[0],
                cfg.locate.resolveHiddenChannels(0, in_channels[0]),
                cfg.loc_channels));
        LocateHeadP4 = register_module(
            "LocateHeadP4",
            std::make_shared<SingleHead>(
                in_channels[1],
                cfg.locate.resolveHiddenChannels(1, in_channels[1]),
                cfg.loc_channels));
        LocateHeadP5 = register_module(
            "LocateHeadP5",
            std::make_shared<SingleHead>(
                in_channels[2],
                cfg.locate.resolveHiddenChannels(2, in_channels[2]),
                cfg.loc_channels));
        ClassifyHeadP3 = register_module(
            "ClassifyHeadP3",
            std::make_shared<SingleHead>(
                in_channels[0],
                cfg.classify.resolveHiddenChannels(0, in_channels[0]),
                cfg.num_classes));
        ClassifyHeadP4 = register_module(
            "ClassifyHeadP4",
            std::make_shared<SingleHead>(
                in_channels[1],
                cfg.classify.resolveHiddenChannels(1, in_channels[1]),
                cfg.num_classes));
        ClassifyHeadP5 = register_module(
            "ClassifyHeadP5",
            std::make_shared<SingleHead>(
                in_channels[2],
                cfg.classify.resolveHiddenChannels(2, in_channels[2]),
                cfg.num_classes));
    }

    std::vector<torch::Tensor> forward(std::vector<torch::Tensor> input) {
        torch::Tensor P3 = input[0];
        torch::Tensor P4 = input[1];
        torch::Tensor P5 = input[2];
        return {LocateHeadP3->forward(P3),
                ClassifyHeadP3->forward(P3),
                LocateHeadP4->forward(P4),
                ClassifyHeadP4->forward(P4),
                LocateHeadP5->forward(P5),
                ClassifyHeadP5->forward(P5)};
    }
};

struct YOLO : torch::nn::Module {
    std::shared_ptr<Backbone> backbone;
    std::shared_ptr<Neck> neck;
    std::shared_ptr<Head> head;

    explicit YOLO(const YOLOConfig& cfg) {
        validateYOLOConfig(cfg);
        backbone =
            register_module("Backbone", std::make_shared<Backbone>(cfg.backbone));
        neck = register_module(
            "Neck",
            std::make_shared<Neck>(cfg.backbone.pyramidChannels(), cfg.neck));
        head = register_module(
            "Head", std::make_shared<Head>(cfg.neck.channels, cfg.head));
    }

    std::vector<torch::Tensor> forward(torch::Tensor input) {
        return head->forward(neck->forward(backbone->forward(input)));
    }
};

}  // namespace yolo

#endif
