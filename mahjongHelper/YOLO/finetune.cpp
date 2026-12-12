#include "YOLOStructure.hpp"
#include "preprocess.hpp"
#include "toml.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

volatile sig_atomic_t is_running = 1;

void handler(int sig) {
    (void)sig;
    is_running = 0;
}

struct FinetuneSample {
    torch::Tensor data;
    std::vector<torch::Tensor> target;
    torch::Tensor trusted_back;
};

struct FinetuneBatch {
    torch::Tensor data;
    std::vector<torch::Tensor> target;
    torch::Tensor trusted_mask;
};

struct FinetuneItem {
    std::string pic_path;
    std::vector<int64_t> labels;
    std::vector<std::array<float, 6>> bboxes;
    bool trusted_back = false;
};

std::filesystem::path find_image_for_stem(const std::filesystem::path& dir,
                                          const std::string& stem) {
    for (const char* ext : {".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"}) {
        const auto candidate = dir / (stem + ext);
        if (std::filesystem::exists(candidate)) {
            return candidate;
        }
    }
    return {};
}

class FinetuneDataset
    : public torch::data::datasets::Dataset<FinetuneDataset, FinetuneSample> {
private:
    std::vector<FinetuneItem> items_;
    std::vector<size_t> sample_indices_;
    int width_ = 640;
    int height_ = 640;
    int in_channels_ = 3;
    int num_class_ = 0;
    int back_class_id_ = -1;
    size_t trusted_unique_ = 0;
    size_t untrusted_unique_ = 0;
    size_t trusted_repeat_used_ = 1;

    size_t load_source(const std::string& annotations_dir,
                       const std::string& picture_dir,
                       bool is_trusted,
                       bool pre_train) {
        if (annotations_dir.empty() || picture_dir.empty()) {
            return 0;
        }
        if (!std::filesystem::exists(annotations_dir)) {
            throw std::runtime_error(
                "Annotations directory does not exist: " + annotations_dir);
        }
        if (!std::filesystem::exists(picture_dir)) {
            throw std::runtime_error(
                "Picture directory does not exist: " + picture_dir);
        }

        std::vector<std::filesystem::path> label_files;
        for (const auto& entry :
             std::filesystem::directory_iterator(annotations_dir)) {
            if (entry.path().extension() == ".txt") {
                label_files.push_back(entry.path());
            }
        }
        std::sort(label_files.begin(), label_files.end());

        size_t loaded = 0;
        for (const auto& txt_path : label_files) {
            const std::string stem = txt_path.filename().stem().string();
            const auto pic_path = find_image_for_stem(picture_dir, stem);
            if (pic_path.empty()) {
                continue;
            }

            FinetuneItem item;
            item.pic_path = pic_path.string();
            item.trusted_back = is_trusted;

            std::ifstream ifs(txt_path);
            int cls = 0;
            float cx = 0.0f, cy = 0.0f, bw = 0.0f, bh = 0.0f;
            float s = 0.0f, c = 1.0f;
            if (!pre_train) {
                while (ifs >> cls >> cx >> cy >> bw >> bh >> s >> c) {
                    if (cls < 0 || cls >= num_class_) {
                        continue;
                    }
                    if (!is_trusted && cls == back_class_id_) {
                        continue;
                    }
                    item.labels.push_back(cls);
                    item.bboxes.push_back({cx, cy, bw, bh, s, c});
                }
            } else {
                while (ifs >> cls >> cx >> cy >> bw >> bh) {
                    if (cls < 0 || cls >= num_class_) {
                        continue;
                    }
                    if (!is_trusted && cls == back_class_id_) {
                        continue;
                    }
                    item.labels.push_back(cls);
                    item.bboxes.push_back({cx, cy, bw, bh, 0.0f, 1.0f});
                }
            }
            items_.push_back(std::move(item));
            ++loaded;
        }
        return loaded;
    }

public:
    FinetuneDataset(const std::string& trusted_ann_dir,
                    const std::string& trusted_pic_dir,
                    const std::string& untrusted_ann_dir,
                    const std::string& untrusted_pic_dir,
                    int w,
                    int h,
                    bool pre_train,
                    int num_class,
                    int back_class_id,
                    double trusted_ratio,
                    int trusted_repeat,
                    int in_channels = 3)
        : width_(w),
          height_(h),
          in_channels_(in_channels),
          num_class_(num_class),
          back_class_id_(back_class_id) {
        TORCH_CHECK(in_channels_ > 0, "Invalid input channels: ", in_channels_);
        trusted_unique_ =
            load_source(trusted_ann_dir, trusted_pic_dir, true, pre_train);
        untrusted_unique_ =
            load_source(untrusted_ann_dir, untrusted_pic_dir, false, pre_train);

        for (size_t i = trusted_unique_;
             i < trusted_unique_ + untrusted_unique_;
             ++i) {
            sample_indices_.push_back(i);
        }

        if (trusted_unique_ > 0) {
            if (trusted_repeat > 0) {
                trusted_repeat_used_ = static_cast<size_t>(trusted_repeat);
            } else if (untrusted_unique_ > 0 && trusted_ratio > 0.0 &&
                       trusted_ratio < 1.0) {
                const double raw_rep =
                    static_cast<double>(untrusted_unique_) * trusted_ratio /
                    ((1.0 - trusted_ratio) *
                     static_cast<double>(trusted_unique_));
                trusted_repeat_used_ = std::max<size_t>(
                    1, static_cast<size_t>(std::llround(raw_rep)));
            } else {
                trusted_repeat_used_ = 1;
            }
            for (size_t r = 0; r < trusted_repeat_used_; ++r) {
                for (size_t i = 0; i < trusted_unique_; ++i) {
                    sample_indices_.push_back(i);
                }
            }
        }
    }

    size_t trusted_unique() const noexcept { return trusted_unique_; }
    size_t untrusted_unique() const noexcept { return untrusted_unique_; }
    size_t trusted_repeat_used() const noexcept { return trusted_repeat_used_; }

    FinetuneSample get(size_t index) override {
        const FinetuneItem& item = items_[sample_indices_[index]];
        const int64_t w = width_;
        const int64_t h = height_;
        cv::Mat raw = cv::imread(item.pic_path, cv::IMREAD_COLOR);
        TORCH_CHECK(!raw.empty(), "Failed to read image: ", item.pic_path);

        const int w0 = raw.cols;
        const int h0 = raw.rows;
        torch::Tensor input = torch::empty(
            {in_channels_, h, w},
            torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
        float* data = input.data_ptr<float>();
        const int64_t planesize = w * h;
        std::vector<cv::Mat> dst;
        dst.reserve(static_cast<size_t>(in_channels_));
        for (int c = 0; c < in_channels_; ++c) {
            dst.emplace_back(static_cast<int>(h),
                             static_cast<int>(w),
                             CV_32FC1,
                             data + c * planesize);
        }
        // Keep exact HSV preprocessing alignment with YOLO/YoloDataset.cpp
        const double scale = yolo::preprocessFlow(raw, dst, static_cast<int>(w),
                                                  static_cast<int>(h));

        std::vector<torch::Tensor> target;
        target.reserve(6);
        for (int s = 8; s <= 32; s *= 2) {
            const int64_t gw = w / s;
            const int64_t gh = h / s;
            torch::Tensor locatepic = torch::zeros(
                {7, gh, gw},
                torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
            torch::Tensor predictpic = torch::zeros(
                {num_class_, gh, gw},
                torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
            auto locate = locatepic.accessor<float, 3>();
            auto predict = predictpic.accessor<float, 3>();
            std::vector<int64_t> mask(static_cast<size_t>(gw * gh), -1);

            for (size_t j = 0; j < item.bboxes.size(); ++j) {
                const double xc = static_cast<double>(w0) * item.bboxes[j][0] *
                                  scale / static_cast<double>(s);
                const double yc = static_cast<double>(h0) * item.bboxes[j][1] *
                                  scale / static_cast<double>(s);
                const double n_w = std::max(
                    static_cast<double>(w0) * item.bboxes[j][2] * scale /
                        static_cast<double>(s),
                    1e-5);
                const double n_h = std::max(
                    static_cast<double>(h0) * item.bboxes[j][3] * scale /
                        static_cast<double>(s),
                    1e-5);
                const double s_2 = item.bboxes[j][4];
                const double c_2 = item.bboxes[j][5];
                const double theta = 0.5 * std::atan2(s_2, c_2);
                const float ct = static_cast<float>(std::cos(theta));
                const float st = static_cast<float>(std::sin(theta));

                for (int y = static_cast<int>(yc - 1.5); y < yc + 1.5; ++y) {
                    for (int x = static_cast<int>(xc - 1.5); x < xc + 1.5; ++x) {
                        if (x < 0 || x >= gw || y < 0 || y >= gh) {
                            continue;
                        }
                        const float dx = static_cast<float>(x - xc);
                        const float dy = static_cast<float>(y - yc);
                        const float l =
                            dx * ct + dy * st + static_cast<float>(n_w * 0.5);
                        const float r = static_cast<float>(n_w) - l;
                        const float t =
                            -dx * st + dy * ct + static_cast<float>(n_h * 0.5);
                        const float b = static_cast<float>(n_h) - t;
                        if (l < 0.0f || r < 0.0f || t < 0.0f || b < 0.0f) {
                            continue;
                        }
                        const float ctr = std::sqrt(
                            (std::min(l, r) / std::max(l, r)) *
                            (std::min(t, b) / std::max(t, b)));
                        if (ctr < locate[0][y][x]) {
                            continue;
                        }
                        locate[0][y][x] = ctr;
                        locate[1][y][x] = l;
                        locate[2][y][x] = r;
                        locate[3][y][x] = t;
                        locate[4][y][x] = b;
                        locate[5][y][x] = static_cast<float>(s_2);
                        locate[6][y][x] = static_cast<float>(c_2);
                        const size_t pos = static_cast<size_t>(gw * y + x);
                        if (mask[pos] >= 0) {
                            predict[mask[pos]][y][x] = 0.0f;
                        }
                        predict[item.labels[j]][y][x] = 1.0f;
                        mask[pos] = item.labels[j];
                    }
                }
            }
            target.push_back(std::move(locatepic));
            target.push_back(std::move(predictpic));
        }

        torch::Tensor trusted = torch::tensor(
            item.trusted_back ? 1.0f : 0.0f,
            torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
        return {std::move(input), std::move(target), std::move(trusted)};
    }

    torch::optional<size_t> size() const override {
        return sample_indices_.size();
    }
};

FinetuneBatch stack_finetune_batch(std::vector<FinetuneSample> samples) {
    std::vector<torch::Tensor> inputs;
    std::vector<torch::Tensor> trusted;
    inputs.reserve(samples.size());
    trusted.reserve(samples.size());
    std::vector<std::vector<torch::Tensor>> targets(
        samples.front().target.size());
    for (size_t k = 0; k < samples.size(); ++k) {
        inputs.push_back(std::move(samples[k].data));
        trusted.push_back(std::move(samples[k].trusted_back));
        for (size_t l = 0; l < targets.size(); ++l) {
            targets[l].push_back(std::move(samples[k].target[l]));
        }
    }
    std::vector<torch::Tensor> stacked_targets;
    stacked_targets.reserve(targets.size());
    for (auto& t : targets) {
        stacked_targets.push_back(torch::stack(t, 0));
    }
    return {torch::stack(inputs, 0),
            std::move(stacked_targets),
            torch::stack(trusted, 0)};
}

std::pair<torch::Tensor, std::vector<torch::Tensor>> finetune_loss_func(
    const std::vector<torch::Tensor>& res,
    const std::vector<torch::Tensor>& tar,
    const torch::Tensor& trusted_mask,
    int back_class_id,
    float l_cls,
    float l_box,
    float l_ctr,
    float l_ang,
    float alpha = 0.25f,
    float gamma = 2.0f) {
    torch::nn::BCEWithLogitsLoss bceloss(
        torch::nn::BCEWithLogitsLossOptions().reduction(torch::kNone));
    const auto f32_opts = res[0].options().dtype(torch::kFloat32);
    torch::Tensor box_loss_tot = torch::zeros({}, f32_opts);
    torch::Tensor weight_sum = torch::zeros({}, f32_opts);
    torch::Tensor ctr_loss_tot = torch::zeros({}, f32_opts);
    torch::Tensor pos_sum = torch::zeros({}, f32_opts);
    torch::Tensor cls_loss_tot = torch::zeros({}, f32_opts);
    torch::Tensor size_sum = torch::zeros({}, f32_opts);
    torch::Tensor ang_loss_tot = torch::zeros({}, f32_opts);

    const int64_t batch_size = res[0].size(0);
    const int64_t num_class = res[1].size(1);

    for (int i = 0; i < 3; ++i) {
        torch::Tensor positive = tar[i * 2 + 1].gt(0).any(1);
        torch::Tensor ctr_target = tar[i * 2].select(1, 0).index({positive});
        ctr_loss_tot +=
            bceloss->forward(res[i * 2].select(1, 0).index({positive}),
                             ctr_target)
                .sum();
        pos_sum += positive.sum();

        torch::Tensor box_target =
            tar[i * 2].permute({0, 2, 3, 1}).index({positive});
        torch::Tensor box_res =
            torch::softplus(res[i * 2].permute({0, 2, 3, 1}).index({positive}));
        torch::Tensor p1_target = box_target.slice(1, 1, 5, 2);
        torch::Tensor p3_target = box_target.slice(1, 2, 5, 2);
        torch::Tensor p1_res = box_res.slice(1, 1, 5, 2);
        torch::Tensor p3_res = box_res.slice(1, 2, 5, 2);
        torch::Tensor I_area =
            (torch::minimum(p1_target, p1_res) +
             torch::minimum(p3_target, p3_res))
                .prod(1);
        torch::Tensor C_area =
            (torch::maximum(p1_target, p1_res) +
             torch::maximum(p3_target, p3_res))
                .prod(1);
        torch::Tensor U_area = (p1_target + p3_target).prod(1) +
                               (p1_res + p3_res).prod(1) - I_area;
        torch::Tensor giou = I_area / U_area.clamp_min(1e-7) -
                             (C_area - U_area) / C_area.clamp_min(1e-7);
        torch::Tensor weight = ctr_target.to(torch::kFloat32);
        box_loss_tot += ((1.0f - giou) * weight).sum();
        weight_sum += weight.sum();

        torch::Tensor ang_target = box_target.slice(1, 5, 7, 1);
        torch::Tensor ang_res = res[i * 2]
                                    .slice(1, 5, 7, 1)
                                    .permute({0, 2, 3, 1})
                                    .index({positive});
        torch::Tensor ang_err = ang_target - ang_res;
        ang_loss_tot += (ang_err * ang_err * weight.unsqueeze(1)).sum();

        torch::Tensor bce = bceloss->forward(res[i * 2 + 1], tar[i * 2 + 1]);
        torch::Tensor pt = (-bce).exp();
        torch::Tensor alpha_t =
            alpha * tar[i * 2 + 1] + (1.0f - alpha) * (1.0f - tar[i * 2 + 1]);

        torch::Tensor cls_weight =
            torch::ones({batch_size, num_class, 1, 1}, res[i * 2 + 1].options());
        if (back_class_id >= 0 && back_class_id < num_class) {
            cls_weight.select(1, back_class_id)
                .copy_(trusted_mask.view({batch_size, 1, 1}));
        }
        cls_loss_tot +=
            (alpha_t * (1.0f - pt).pow(gamma) * bce * cls_weight).sum();
        size_sum += tar[i * 2].size(2) * tar[i * 2].size(3) * tar[i * 2].size(0);
    }

    torch::Tensor cls_loss_avg = cls_loss_tot / size_sum.clamp_min(1);
    torch::Tensor box_loss_avg = box_loss_tot / weight_sum.clamp_min(1e-7);
    torch::Tensor ctr_loss_avg = ctr_loss_tot / pos_sum.clamp_min(1);
    torch::Tensor ang_loss_avg = ang_loss_tot / weight_sum.clamp_min(1e-7);
    torch::Tensor total = l_cls * cls_loss_avg + l_box * box_loss_avg +
                          l_ctr * ctr_loss_avg + l_ang * ang_loss_avg;
    return {total, {cls_loss_avg, box_loss_avg, ctr_loss_avg, ang_loss_avg}};
}

std::vector<torch::Tensor> getboxes(const std::vector<torch::Tensor>& output,
                                    float threshold,
                                    int p,
                                    int s0,
                                    bool is_target = false,
                                    bool is_pretrain = false) {
    const int num_class = static_cast<int>(yolo::gesture_classes.size());
    std::vector<std::vector<torch::Tensor>> boxes(num_class);
    int s = s0;
    const int64_t batchsize = output[0].size(0);
    torch::Tensor batchidx =
        torch::arange(batchsize, output[0].options()).view({batchsize, 1, 1});
    for (int i = 0; i < p && is_running; ++i) {
        torch::Tensor loc = output[i * 2].permute({0, 2, 3, 1});
        torch::Tensor cls_score = output[i * 2 + 1].permute({0, 2, 3, 1});
        torch::Tensor ctr_score = loc.slice(-1, 0, 1);
        torch::Tensor score =
            is_target ? cls_score : (cls_score * ctr_score).sqrt();
        torch::Tensor conf = score.amax(-1);
        torch::Tensor positive = conf.gt(threshold);
        const int64_t w = loc.size(2);
        const int64_t h = loc.size(1);
        torch::Tensor xs = torch::arange(w, loc.options()).view({1, 1, w});
        torch::Tensor ys = torch::arange(h, loc.options()).view({1, h, 1});
        std::vector<torch::Tensor> cltrbsc = loc.unbind(-1);
        torch::Tensor theta = is_pretrain
                                  ? torch::zeros_like(cltrbsc[5])
                                  : (0.5 * torch::atan2(cltrbsc[5], cltrbsc[6]));
        torch::Tensor du = 0.5 * (cltrbsc[2] - cltrbsc[1]);
        torch::Tensor dv = 0.5 * (cltrbsc[4] - cltrbsc[3]);
        torch::Tensor st = torch::sin(theta);
        torch::Tensor ct = torch::cos(theta);
        torch::Tensor dx = du * ct - dv * st;
        torch::Tensor dy = du * st + dv * ct;
        torch::Tensor w_ = cltrbsc[1] + cltrbsc[2];
        torch::Tensor h_ = cltrbsc[3] + cltrbsc[4];
        torch::Tensor cxcywhthetaconf = torch::stack(
            {(xs + dx) * s + batchidx * 10000.0f,
             (ys + dy) * s + batchidx * 10000.0f,
             w_ * s,
             h_ * s,
             theta,
             conf},
            -1);
        torch::Tensor index = score.argmax(-1);
        for (int j = 0; j < num_class && is_running; ++j) {
            torch::Tensor cls_index = index.eq(j) & positive;
            boxes[j].push_back(cxcywhthetaconf.index({cls_index}));
        }
        s *= 2;
    }
    std::vector<torch::Tensor> result;
    result.reserve(num_class);
    for (int i = 0; i < num_class && is_running; ++i) {
        result.push_back(torch::cat(boxes[i], 0));
    }
    return result;
}

std::vector<torch::Tensor> nms(const std::vector<torch::Tensor>& boxes,
                               float threshold,
                               int max_det = -1) {
    std::vector<torch::Tensor> result;
    const int64_t channel = boxes[0].size(1);
    const size_t num_class = boxes.size();
    result.reserve(num_class);
    for (size_t i = 0; i < num_class && is_running; ++i) {
        if (boxes[i].size(0) == 0) {
            result.push_back(torch::empty(
                {0, channel}, boxes[i].options().device(torch::kCPU)));
            continue;
        }
        torch::Tensor cpu_boxes = boxes[i].cpu().contiguous();
        const int64_t n = cpu_boxes.size(0);
        auto acc = cpu_boxes.accessor<float, 2>();
        std::vector<cv::RotatedRect> obb(static_cast<size_t>(n));
        for (int64_t j = 0; j < n; ++j) {
            obb[static_cast<size_t>(j)] = cv::RotatedRect(
                cv::Point2f(acc[j][0], acc[j][1]),
                cv::Size2f(acc[j][2], acc[j][3]),
                static_cast<float>(acc[j][4] / std::numbers::pi * 180.0));
        }
        std::vector<int64_t> order(static_cast<size_t>(n));
        std::iota(order.begin(), order.end(), 0);
        const int64_t limit = (max_det >= 0) ? std::min<int64_t>(n, 2000) : n;
        if (limit < n) {
            std::partial_sort(order.begin(),
                              order.begin() + limit,
                              order.end(),
                              [&](int64_t a, int64_t b) {
                                  return acc[a][5] > acc[b][5];
                              });
            order.resize(static_cast<size_t>(limit));
        } else {
            std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                return acc[a][5] > acc[b][5];
            });
        }
        std::vector<int64_t> kept_idx;
        std::vector<bool> suppressed(static_cast<size_t>(n), false);
        for (int64_t p = 0; p < limit; ++p) {
            const int64_t idx = order[static_cast<size_t>(p)];
            if (suppressed[static_cast<size_t>(idx)]) {
                continue;
            }
            kept_idx.push_back(idx);
            if (max_det >= 0 && static_cast<int>(kept_idx.size()) >= max_det) {
                break;
            }
            const float area_a = acc[idx][2] * acc[idx][3];
            for (int64_t q = p + 1; q < limit; ++q) {
                const int64_t j = order[static_cast<size_t>(q)];
                if (suppressed[static_cast<size_t>(j)]) {
                    continue;
                }
                std::vector<cv::Point2f> inter_area;
                const int type = cv::rotatedRectangleIntersection(
                    obb[static_cast<size_t>(idx)],
                    obb[static_cast<size_t>(j)],
                    inter_area);
                if (type == cv::INTERSECT_NONE) {
                    continue;
                }
                const float inter = static_cast<float>(cv::contourArea(inter_area));
                const float area_b = acc[j][2] * acc[j][3];
                const float iou = inter / std::max(area_a + area_b - inter, 1e-7f);
                if (iou >= threshold) {
                    suppressed[static_cast<size_t>(j)] = true;
                }
            }
        }
        torch::Tensor idx_tensor =
            torch::from_blob(kept_idx.data(),
                             {static_cast<int64_t>(kept_idx.size())},
                             torch::kLong)
                .clone();
        result.push_back(cpu_boxes.index({idx_tensor}));
    }
    return result;
}

struct EvalStats {
    std::array<std::vector<float>, 5> precision;
    std::array<std::vector<float>, 5> err_rate;
    std::array<std::vector<float>, 5> avg_iou;
    std::array<std::vector<int64_t>, 5> raw_tot;
};

template <typename DataLoaderType>
void accumulate_eval_loader(DataLoaderType& loader,
                            const std::shared_ptr<yolo::YOLO>& Net,
                            float box_threshold,
                            torch::Device device,
                            bool is_pretrain,
                            int back_class_id,
                            bool eval_back_class,
                            std::array<std::vector<int64_t>, 5>& cls_TP,
                            std::array<std::vector<int64_t>, 5>& cls_FP,
                            std::array<std::vector<float>, 5>& cls_IoU,
                            std::array<std::vector<int64_t>, 5>& cls_tot) {
    const int num_class = static_cast<int>(yolo::gesture_classes.size());
    for (auto& batch : loader) {
        if (!is_running) {
            break;
        }
        torch::Tensor data = batch.data.to(device);
        const int64_t batch_size = data.size(0);
        std::vector<torch::Tensor> target;
        target.reserve(batch.target.size());
        for (const torch::Tensor& t : batch.target) {
            target.push_back(t.to(device));
        }
        std::vector<torch::Tensor> output = Net->forward(data);
        for (int i = 0; i < 3; ++i) {
            output[i * 2] = torch::cat(
                {output[i * 2].slice(1, 0, 1).sigmoid(),
                 torch::softplus(output[i * 2].slice(1, 1, 5)),
                 output[i * 2].slice(1, 5, 7)},
                1);
            output[i * 2 + 1] = output[i * 2 + 1].sigmoid();
        }
        std::vector<torch::Tensor> boxes_target =
            nms(getboxes(target, 0.5f, 3, 8, true, is_pretrain), 0.99f);
        std::vector<torch::Tensor> base_boxes =
            getboxes(output, 0.4f, 3, 8, false, is_pretrain);
        for (torch::Tensor& b : base_boxes) {
            b = b.cpu();
        }

        for (int l = 0; l < 5; ++l) {
            const float threshold = 0.4f + l * 0.1f;
            std::vector<torch::Tensor> filtered(static_cast<size_t>(num_class));
            for (int c = 0; c < num_class; ++c) {
                if (l == 0 || base_boxes[c].size(0) == 0) {
                    filtered[c] = base_boxes[c];
                } else {
                    filtered[c] = base_boxes[c].index(
                        {base_boxes[c].select(-1, 5).gt(threshold)});
                }
            }
            std::vector<torch::Tensor> boxes_output =
                nms(filtered, box_threshold, static_cast<int>(batch_size * 150));
            if (!is_running) {
                break;
            }
            for (int c = 0; c < num_class; ++c) {
                if (!eval_back_class && c == back_class_id) {
                    continue;
                }
                const int64_t tot = boxes_target[c].size(0);
                const int64_t pred_tot = boxes_output[c].size(0);
                int64_t TP = 0;
                float IoU_sum = 0.0f;
                if (tot == 0 || pred_tot == 0) {
                    cls_FP[l][c] += pred_tot;
                    cls_tot[l][c] += tot;
                    continue;
                }

                auto acc_target = boxes_target[c].accessor<float, 2>();
                auto acc_predict = boxes_output[c].accessor<float, 2>();
                std::vector<cv::RotatedRect> obb_target(static_cast<size_t>(tot));
                std::vector<cv::RotatedRect> obb_predict(
                    static_cast<size_t>(pred_tot));
                std::vector<float> area_target(static_cast<size_t>(tot));
                std::vector<float> area_predict(static_cast<size_t>(pred_tot));
                for (int64_t j = 0; j < tot; ++j) {
                    obb_target[static_cast<size_t>(j)] = cv::RotatedRect(
                        cv::Point2f(acc_target[j][0], acc_target[j][1]),
                        cv::Size2f(acc_target[j][2], acc_target[j][3]),
                        static_cast<float>(acc_target[j][4] / std::numbers::pi *
                                           180.0));
                    area_target[static_cast<size_t>(j)] =
                        acc_target[j][2] * acc_target[j][3];
                }
                for (int64_t j = 0; j < pred_tot; ++j) {
                    obb_predict[static_cast<size_t>(j)] = cv::RotatedRect(
                        cv::Point2f(acc_predict[j][0], acc_predict[j][1]),
                        cv::Size2f(acc_predict[j][2], acc_predict[j][3]),
                        static_cast<float>(acc_predict[j][4] / std::numbers::pi *
                                           180.0));
                    area_predict[static_cast<size_t>(j)] =
                        acc_predict[j][2] * acc_predict[j][3];
                }

                std::vector<float> iou_mat(static_cast<size_t>(tot * pred_tot),
                                           0.0f);
                std::vector<cv::Point2f> inter_area;
                for (int64_t j = 0; j < tot; ++j) {
                    for (int64_t k = 0; k < pred_tot; ++k) {
                        const int type = cv::rotatedRectangleIntersection(
                            obb_target[static_cast<size_t>(j)],
                            obb_predict[static_cast<size_t>(k)],
                            inter_area);
                        const float inter =
                            (type == cv::INTERSECT_NONE)
                                ? 0.0f
                                : static_cast<float>(cv::contourArea(inter_area));
                        const float denom =
                            area_target[static_cast<size_t>(j)] +
                            area_predict[static_cast<size_t>(k)] - inter;
                        iou_mat[static_cast<size_t>(j * pred_tot + k)] =
                            (denom > 0.0f) ? (inter / denom) : 0.0f;
                    }
                }
                torch::Tensor IoU = torch::from_blob(
                    iou_mat.data(), {tot, pred_tot}, torch::kFloat32);
                for (int64_t j = 0; j < tot; ++j) {
                    const int64_t max_index =
                        IoU.select(0, j).argmax(-1).item<int64_t>();
                    const float best_iou =
                        iou_mat[static_cast<size_t>(j * pred_tot + max_index)];
                    if (best_iou < 0.0f) {
                        break;
                    }
                    if (best_iou > 0.5f) {
                        ++TP;
                        IoU_sum += best_iou;
                        for (int64_t k = 0; k < tot; ++k) {
                            iou_mat[static_cast<size_t>(k * pred_tot +
                                                        max_index)] = -1.0f;
                        }
                    }
                }
                const int64_t FP = pred_tot - TP;
                cls_FP[l][c] += FP;
                cls_TP[l][c] += TP;
                cls_IoU[l][c] += IoU_sum;
                cls_tot[l][c] += tot;
            }
        }
    }
}

template <typename TrustedLoaderPtr, typename UntrustedLoaderPtr>
EvalStats eval_finetune_model(const TrustedLoaderPtr& trusted_loader,
                              const UntrustedLoaderPtr& untrusted_loader,
                              const std::shared_ptr<yolo::YOLO>& Net,
                              float box_threshold,
                              torch::Device device,
                              bool is_pretrain,
                              int back_class_id) {
    Net->eval();
    torch::NoGradGuard no_grad;
    const int num_class = static_cast<int>(yolo::gesture_classes.size());
    std::array<std::vector<int64_t>, 5> cls_TP;
    std::array<std::vector<int64_t>, 5> cls_FP;
    std::array<std::vector<float>, 5> cls_IoU;
    std::array<std::vector<int64_t>, 5> cls_tot;
    for (int l = 0; l < 5; ++l) {
        cls_TP[l].assign(static_cast<size_t>(num_class), 0);
        cls_FP[l].assign(static_cast<size_t>(num_class), 0);
        cls_IoU[l].assign(static_cast<size_t>(num_class), 0.0f);
        cls_tot[l].assign(static_cast<size_t>(num_class), 0);
    }

    if (trusted_loader) {
        accumulate_eval_loader(*trusted_loader,
                               Net,
                               box_threshold,
                               device,
                               is_pretrain,
                               back_class_id,
                               true,
                               cls_TP,
                               cls_FP,
                               cls_IoU,
                               cls_tot);
    }
    if (untrusted_loader && is_running) {
        accumulate_eval_loader(*untrusted_loader,
                               Net,
                               box_threshold,
                               device,
                               is_pretrain,
                               back_class_id,
                               false,
                               cls_TP,
                               cls_FP,
                               cls_IoU,
                               cls_tot);
    }

    EvalStats stats;
    for (int l = 0; l < 5; ++l) {
        stats.raw_tot[l] = cls_tot[l];
        stats.precision[l].resize(static_cast<size_t>(num_class));
        stats.err_rate[l].resize(static_cast<size_t>(num_class));
        stats.avg_iou[l].resize(static_cast<size_t>(num_class));
        for (int c = 0; c < num_class; ++c) {
            const int64_t denom = std::max<int64_t>(cls_tot[l][c], 1);
            stats.precision[l][c] =
                static_cast<float>(cls_TP[l][c]) / static_cast<float>(denom);
            stats.err_rate[l][c] =
                static_cast<float>(cls_FP[l][c]) / static_cast<float>(denom);
            stats.avg_iou[l][c] =
                cls_IoU[l][c] /
                static_cast<float>(std::max<int64_t>(cls_TP[l][c], 1));
        }
    }
    return stats;
}

std::ofstream open_tsv(const std::filesystem::path& p,
                       const std::string& header) {
    const bool need_header =
        !std::filesystem::exists(p) || std::filesystem::file_size(p) == 0;
    std::ofstream ofs(p, std::ios::app);
    if (need_header && ofs.is_open()) {
        ofs << header << "\n" << std::flush;
    }
    return ofs;
}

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

struct FreezeConfig {
    bool backbone = true;
    bool neck = false;
    bool locate_head = false;
    bool classify_head = false;
};

void freeze_module_params(const std::shared_ptr<torch::nn::Module>& mod) {
    if (!mod) {
        return;
    }
    for (auto& p : mod->parameters()) {
        p.set_requires_grad(false);
    }
}

void apply_freeze_policy(const std::shared_ptr<yolo::YOLO>& Net,
                         const FreezeConfig& cfg) {
    if (cfg.backbone) {
        freeze_module_params(Net->backbone);
    }
    if (cfg.neck) {
        freeze_module_params(Net->neck);
    }
    if (cfg.locate_head) {
        freeze_module_params(Net->head->LocateHeadP3);
        freeze_module_params(Net->head->LocateHeadP4);
        freeze_module_params(Net->head->LocateHeadP5);
    }
    if (cfg.classify_head) {
        freeze_module_params(Net->head->ClassifyHeadP3);
        freeze_module_params(Net->head->ClassifyHeadP4);
        freeze_module_params(Net->head->ClassifyHeadP5);
    }
}

void set_train_mode(const std::shared_ptr<yolo::YOLO>& Net,
                    const FreezeConfig& cfg) {
    Net->train();
    if (cfg.backbone) {
        Net->backbone->eval();
    }
    if (cfg.neck) {
        Net->neck->eval();
    }
    if (cfg.locate_head) {
        Net->head->LocateHeadP3->eval();
        Net->head->LocateHeadP4->eval();
        Net->head->LocateHeadP5->eval();
    }
    if (cfg.classify_head) {
        Net->head->ClassifyHeadP3->eval();
        Net->head->ClassifyHeadP4->eval();
        Net->head->ClassifyHeadP5->eval();
    }
}

void save_checkpoint(const std::shared_ptr<yolo::YOLO>& Net,
                     torch::optim::AdamW& optimizer,
                     const std::string& state_file,
                     const std::string& optim_checkpoint,
                     const std::filesystem::path& log_path,
                     int epoch,
                     int64_t step) {
    torch::save(Net, state_file);
    torch::save(optimizer, optim_checkpoint);
    std::ofstream ofs(log_path / "epoch_step", std::ios::out | std::ios::trunc);
    ofs << epoch << " " << step;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handler);
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <config.toml>" << std::endl;
        return -1;
    }

    try {
        auto config = toml::parse_file(argv[1]);

        if (!torch::cuda::is_available()) {
            std::cerr << "CUDA is required." << std::endl;
            return -1;
        }
        torch::Device device = torch::kCUDA;

        const std::string data_yaml =
            config["data"]["data_yaml"].value_or("/path/to/data.yaml");
        if (yolo::initGestureMap(data_yaml) < 0) {
            std::cerr << "Can't parse data.yaml. Init failed. Exit." << std::endl;
            return -1;
        }

        const int num_class = static_cast<int>(yolo::gesture_classes.size());
        if (num_class < 2) {
            std::cerr << "Need at least 2 classes (tiles + back)." << std::endl;
            return -1;
        }
        // Back is always the last class channel
        const int back_class_id = num_class - 1;
        std::cout << "[Finetune] num_class=" << num_class
                  << ", back_class_id=" << back_class_id << " ("
                  << yolo::gesture_classes_dict[back_class_id] << ")"
                  << std::endl;

        const auto yolo_cfg = parseYoloConfig(config, num_class);
        auto Net = std::make_shared<yolo::YOLO>(yolo_cfg);

        const std::string state_file =
            config["model"]["state_file"].value_or("state.pt");
        const std::string best_state_file =
            config["model"]["best_state_file"].value_or("best.pt");
        if (!std::filesystem::path(state_file).parent_path().empty()) {
            std::filesystem::create_directories(
                std::filesystem::path(state_file).parent_path());
        }
        if (!std::filesystem::path(best_state_file).parent_path().empty()) {
            std::filesystem::create_directories(
                std::filesystem::path(best_state_file).parent_path());
        }

        const auto ftTbl = config["finetune"];
        const std::string pretrained_weights =
            ftTbl["pretrained_weights"].value_or(std::string{});

        bool resumed = false;
        if (std::filesystem::exists(state_file)) {
            torch::load(Net, state_file);
            resumed = true;
            std::cout << "[Finetune] Resumed from state_file: " << state_file
                      << std::endl;
        } else if (!pretrained_weights.empty() &&
                   std::filesystem::exists(pretrained_weights)) {
            try {
                torch::load(Net, pretrained_weights);
            } catch (const std::exception& e) {
                std::cerr << "Failed to load pretrained_weights ("
                          << pretrained_weights << "): " << e.what() << "\n"
                          << "Hint: expand ClassifyHead to " << num_class
                          << " classes before running finetune." << std::endl;
                return -1;
            }
            std::cout << "[Finetune] Loaded pretrained_weights: "
                      << pretrained_weights << std::endl;
        } else {
            std::cerr << "Neither model.state_file (" << state_file
                      << ") nor finetune.pretrained_weights ("
                      << pretrained_weights << ") exists." << std::endl;
            return -1;
        }

        Net->to(device);

        FreezeConfig freeze_cfg;
        freeze_cfg.backbone = ftTbl["freeze_backbone"].value_or(true);
        freeze_cfg.neck = ftTbl["freeze_neck"].value_or(false);
        freeze_cfg.locate_head = ftTbl["freeze_locate_head"].value_or(false);
        freeze_cfg.classify_head = ftTbl["freeze_classify_head"].value_or(false);
        apply_freeze_policy(Net, freeze_cfg);

        std::vector<torch::Tensor> trainable_params;
        for (const auto& p : Net->parameters()) {
            if (p.requires_grad()) {
                trainable_params.push_back(p);
            }
        }
        if (trainable_params.empty()) {
            std::cerr << "No trainable parameters remain after applying freeze policy."
                      << std::endl;
            return -1;
        }
        std::cout << "[Finetune] Freeze policy: backbone=" << freeze_cfg.backbone
                  << ", neck=" << freeze_cfg.neck
                  << ", locate_head=" << freeze_cfg.locate_head
                  << ", classify_head=" << freeze_cfg.classify_head
                  << ", trainable_tensors=" << trainable_params.size()
                  << std::endl;

        const bool is_pretrain = config["data"]["pre_train"].value_or(false);
        const int w = config["data"]["width"].value_or(640);
        const int h = config["data"]["height"].value_or(640);

        const std::string trusted_train_pic =
            ftTbl["trusted_train_picture_dir"].value_or(std::string{});
        const std::string trusted_train_ann =
            ftTbl["trusted_train_annotations_dir"].value_or(std::string{});
        const std::string untrusted_train_pic =
            ftTbl["untrusted_train_picture_dir"].value_or(std::string{});
        const std::string untrusted_train_ann =
            ftTbl["untrusted_train_annotations_dir"].value_or(std::string{});

        const std::string trusted_eval_pic =
            ftTbl["trusted_eval_picture_dir"].value_or(std::string{});
        const std::string trusted_eval_ann =
            ftTbl["trusted_eval_annotations_dir"].value_or(std::string{});
        const std::string untrusted_eval_pic =
            ftTbl["untrusted_eval_picture_dir"].value_or(std::string{});
        const std::string untrusted_eval_ann =
            ftTbl["untrusted_eval_annotations_dir"].value_or(std::string{});

        const double trusted_ratio = ftTbl["trusted_ratio"].value_or(0.25);
        const int trusted_repeat = ftTbl["trusted_repeat"].value_or(0);
        const int64_t max_steps = ftTbl["max_steps"].value_or(int64_t{0});

        FinetuneDataset train_dataset(trusted_train_ann,
                                      trusted_train_pic,
                                      untrusted_train_ann,
                                      untrusted_train_pic,
                                      w,
                                      h,
                                      is_pretrain,
                                      num_class,
                                      back_class_id,
                                      trusted_ratio,
                                      trusted_repeat,
                                      yolo_cfg.backbone.in_channels);
        if (train_dataset.size().value_or(0) == 0) {
            std::cerr << "Training dataset is empty. Check [finetune] dirs."
                      << std::endl;
            return -1;
        }
        std::cout << "[Finetune] Train samples: trusted="
                  << train_dataset.trusted_unique() << " (repeat="
                  << train_dataset.trusted_repeat_used() << "), untrusted="
                  << train_dataset.untrusted_unique() << ", epoch_total="
                  << *train_dataset.size() << std::endl;

        FinetuneDataset eval_trusted_dataset(trusted_eval_ann,
                                             trusted_eval_pic,
                                             "",
                                             "",
                                             w,
                                             h,
                                             is_pretrain,
                                             num_class,
                                             back_class_id,
                                             1.0,
                                             1,
                                             yolo_cfg.backbone.in_channels);
        FinetuneDataset eval_untrusted_dataset("",
                                               "",
                                               untrusted_eval_ann,
                                               untrusted_eval_pic,
                                               w,
                                               h,
                                               is_pretrain,
                                               num_class,
                                               back_class_id,
                                               0.0,
                                               1,
                                               yolo_cfg.backbone.in_channels);
        std::cout << "[Finetune] Eval samples: trusted="
                  << eval_trusted_dataset.size().value_or(0) << ", untrusted="
                  << eval_untrusted_dataset.size().value_or(0) << std::endl;

        const int batch_size = config["control"]["batch_size"].value_or(8);
        const int opt_every_step = config["control"]["opt_every_step"].value_or(1);
        const int test_every_step =
            config["control"]["test_every_step"].value_or(1000);
        const int save_every_step =
            config["control"]["save_every_step"].value_or(200);
        const int num_worker = config["control"]["workers"].value_or(2);

        auto train_dataloader = torch::data::make_data_loader(
            std::move(train_dataset)
                .map(torch::data::transforms::BatchLambda<
                     std::vector<FinetuneSample>,
                     FinetuneBatch>(stack_finetune_batch)),
            torch::data::DataLoaderOptions()
                .batch_size(batch_size)
                .workers(num_worker));

        auto make_eval_loader = [&](FinetuneDataset& ds) {
            using MappedType = decltype(std::move(ds).map(
                torch::data::transforms::BatchLambda<
                    std::vector<FinetuneSample>,
                    FinetuneBatch>(stack_finetune_batch)));
            using LoaderType = decltype(torch::data::make_data_loader(
                std::declval<MappedType>(),
                torch::data::DataLoaderOptions()));
            LoaderType loader;
            if (ds.size().value_or(0) > 0) {
                loader = torch::data::make_data_loader(
                    std::move(ds).map(
                        torch::data::transforms::BatchLambda<
                            std::vector<FinetuneSample>,
                            FinetuneBatch>(stack_finetune_batch)),
                    torch::data::DataLoaderOptions()
                        .batch_size(batch_size)
                        .workers(num_worker));
            }
            return loader;
        };

        auto eval_trusted_loader = make_eval_loader(eval_trusted_dataset);
        auto eval_untrusted_loader = make_eval_loader(eval_untrusted_dataset);

        const float l_cls = config["loss"]["l_cls"].value_or(40.0f);
        const float l_box = config["loss"]["l_box"].value_or(1.0f);
        const float l_ctr = config["loss"]["l_ctr"].value_or(1.0f);
        float l_ang = config["loss"]["l_angle"].value_or(1.0f);
        if (is_pretrain) {
            l_ang = 0.0f;
        }
        const float alpha = config["loss"]["alpha"].value_or(0.25f);
        const float gamma = config["loss"]["gamma"].value_or(2.0f);
        const float box_threshold = config["loss"]["box_threshold"].value_or(0.6f);

        const double eps = config["optim"]["eps"].value_or(1e-8);
        const double lr = config["optim"]["lr"].value_or(5e-5);
        const double weight_decay = config["optim"]["weight_decay"].value_or(0.01);
        const std::string optim_checkpoint =
            config["optim"]["checkpoint"].value_or("optim_checkpoint.pt");
        if (!std::filesystem::path(optim_checkpoint).parent_path().empty()) {
            std::filesystem::create_directories(
                std::filesystem::path(optim_checkpoint).parent_path());
        }

        torch::optim::AdamW optimizer(
            trainable_params,
            torch::optim::AdamWOptions(lr)
                .betas({0.9, 0.999})
                .weight_decay(weight_decay)
                .eps(eps));
        if (resumed && std::filesystem::exists(optim_checkpoint)) {
            torch::load(optimizer, optim_checkpoint);
        }

        const int log_every_step = config["log"]["log_every_step"].value_or(10);
        const std::string log_dir =
            config["log"]["log_dir"].value_or("/path/to/log");
        const auto log_path = std::filesystem::path(log_dir);
        if (!std::filesystem::exists(log_path)) {
            std::filesystem::create_directories(log_path);
        }

        std::ofstream train_log = open_tsv(
            log_path / "train_log.tsv",
            "epoch\tstep\tloss_tot\tloss_cls\tloss_box\tloss_ctr\tloss_angle");
        std::ofstream eval_log = open_tsv(
            log_path / "eval_log.tsv",
            "epoch\tstep\tthreshold\tbox_threshold\tcls\tprecision\terr_rate\tavg_IoU");

        const auto best_record_path = log_path / "best_record";
        float best_fitness = -1.0f;
        if (resumed && std::filesystem::exists(best_record_path)) {
            std::ifstream ifs(best_record_path);
            ifs >> best_fitness;
        }

        int epoch = 1;
        int64_t step = 0;
        if (resumed && std::filesystem::exists(log_path / "epoch_step")) {
            std::ifstream ifs(log_path / "epoch_step");
            ifs >> epoch >> step;
        }

        set_train_mode(Net, freeze_cfg);
        optimizer.zero_grad();
        bool saved_on_last_step = false;

        while (is_running && (max_steps <= 0 || step < max_steps)) {
            for (auto& batch : *train_dataloader) {
                if (!is_running || (max_steps > 0 && step >= max_steps)) {
                    break;
                }
                ++step;
                saved_on_last_step = false;

                torch::Tensor data = batch.data.to(device);
                torch::Tensor trusted_mask = batch.trusted_mask.to(device);
                std::vector<torch::Tensor> target;
                target.reserve(batch.target.size());
                for (const torch::Tensor& t : batch.target) {
                    target.push_back(t.to(device));
                }

                std::vector<torch::Tensor> output = Net->forward(data);
                auto loss_all = finetune_loss_func(output,
                                                   target,
                                                   trusted_mask,
                                                   back_class_id,
                                                   l_cls,
                                                   l_box,
                                                   l_ctr,
                                                   l_ang,
                                                   alpha,
                                                   gamma);
                torch::Tensor loss = loss_all.first;
                (loss / opt_every_step).backward();
                const auto& losses = loss_all.second;

                if (step % opt_every_step == 0) {
                    optimizer.step();
                    optimizer.zero_grad();
                }

                if (step % log_every_step == 0) {
                    train_log << epoch << "\t" << step << "\t" << std::fixed
                              << std::setprecision(6) << loss.item<float>()
                              << "\t" << losses[0].item<float>() << "\t"
                              << losses[1].item<float>() << "\t"
                              << losses[2].item<float>() << "\t"
                              << losses[3].item<float>() << "\n"
                              << std::flush;
                    std::cout << "." << std::flush;
                }

                if (step % save_every_step == 0) {
                    std::cout << "Round " << epoch << " step " << step
                              << " completed. Saving..." << std::endl;
                    save_checkpoint(Net,
                                    optimizer,
                                    state_file,
                                    optim_checkpoint,
                                    log_path,
                                    epoch,
                                    step);
                    saved_on_last_step = true;
                }

                if (step % test_every_step == 0 &&
                    (eval_trusted_loader || eval_untrusted_loader)) {
                    const auto stats = eval_finetune_model(eval_trusted_loader,
                                                           eval_untrusted_loader,
                                                           Net,
                                                           box_threshold,
                                                           device,
                                                           is_pretrain,
                                                           back_class_id);
                    for (int l = 0; l < 5 && is_running; ++l) {
                        for (int cls = 0; cls < num_class; ++cls) {
                            eval_log << epoch << "\t" << step << "\t"
                                     << std::fixed << std::setprecision(6)
                                     << (0.4f + 0.1f * l) << "\t"
                                     << box_threshold << "\t"
                                     << yolo::gesture_classes_dict[cls] << "\t"
                                     << stats.precision[l][cls] << "\t"
                                     << stats.err_rate[l][cls] << "\t"
                                     << stats.avg_iou[l][cls] << "\n"
                                     << std::flush;
                        }
                    }

                    if (!is_running) {
                        break;
                    }

                    float cur_best_fitness = -1.0f;
                    int best_l = 0;
                    for (int l = 0; l < 5; ++l) {
                        double f1_sum = 0.0;
                        double iou_sum = 0.0;
                        int valid_f1_cls = 0;
                        int valid_iou_cls = 0;
                        for (int cls = 0; cls < num_class; ++cls) {
                            if (stats.raw_tot[l][cls] <= 0) {
                                continue;
                            }
                            const float r = stats.precision[l][cls];
                            const float f = stats.err_rate[l][cls];
                            const float iou = stats.avg_iou[l][cls];
                            const float f1 =
                                (r > 0.0f) ? (2.0f * r / (1.0f + r + f)) : 0.0f;
                            f1_sum += f1;
                            ++valid_f1_cls;
                            if (r > 0.0f) {
                                iou_sum += iou;
                                ++valid_iou_cls;
                            }
                        }
                        const float macro_f1 =
                            (valid_f1_cls > 0)
                                ? static_cast<float>(f1_sum / valid_f1_cls)
                                : 0.0f;
                        const float mean_iou =
                            (valid_iou_cls > 0)
                                ? static_cast<float>(iou_sum / valid_iou_cls)
                                : 0.0f;
                        const float fitness = 0.7f * macro_f1 + 0.3f * mean_iou;
                        if (fitness > cur_best_fitness) {
                            cur_best_fitness = fitness;
                            best_l = l;
                        }
                    }

                    std::cout << "\n[Eval step " << step
                              << "] best_thresh=" << (0.4f + 0.1f * best_l)
                              << " fitness=" << cur_best_fitness
                              << " (hist_best=" << best_fitness << ")"
                              << std::endl;

                    if (cur_best_fitness > best_fitness) {
                        best_fitness = cur_best_fitness;
                        torch::save(Net, best_state_file);

                        auto tmp_path = best_record_path;
                        tmp_path += ".tmp";
                        {
                            std::ofstream ofs(
                                tmp_path, std::ios::out | std::ios::trunc);
                            ofs << std::fixed << std::setprecision(6)
                                << best_fitness << "\t" << epoch << "\t" << step
                                << "\t" << (0.4f + 0.1f * best_l) << "\n";
                            for (int cls = 0; cls < num_class; ++cls) {
                                ofs << yolo::gesture_classes_dict[cls] << "\t"
                                    << stats.precision[best_l][cls] << "\t"
                                    << stats.err_rate[best_l][cls] << "\t"
                                    << stats.avg_iou[best_l][cls] << "\n";
                            }
                        }
                        std::filesystem::rename(tmp_path, best_record_path);
                        std::cout << "New best model saved to "
                                  << best_state_file << std::endl;
                    }

                    set_train_mode(Net, freeze_cfg);
                }
            }
            if (is_running && (max_steps <= 0 || step < max_steps)) {
                ++epoch;
            }
        }

        if (step % opt_every_step != 0) {
            optimizer.step();
            optimizer.zero_grad();
        }
        if (step > 0 && !saved_on_last_step) {
            save_checkpoint(Net,
                            optimizer,
                            state_file,
                            optim_checkpoint,
                            log_path,
                            epoch,
                            step);
        }
        std::cout << "\n[Finetune] Finished at epoch=" << epoch
                  << ", step=" << step << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
