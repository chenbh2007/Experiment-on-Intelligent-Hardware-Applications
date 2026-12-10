#ifndef MAHJONG_TILE_TRACKER_HPP
#define MAHJONG_TILE_TRACKER_HPP

#include "YOLO/decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace mahjongROI {

/**
 * Configuration parameters for temporal detection tracking and smoothing.
 */
struct TileTrackerConfig {
    float match_iou_thresh = 0.25f;
    float ghost_suppress_iou = 0.30f;
    float ema_alpha = 0.4f;
    size_t min_hits = 2;
    size_t max_miss = 5;
    size_t label_window = 7;
};

/**
 * Compute Intersection-over-Union between two oriented bounding boxes.
 */
inline float compute_obb_iou(const cv::RotatedRect& a, const cv::RotatedRect& b) {
    const float area_a = a.size.width * a.size.height;
    const float area_b = b.size.width * b.size.height;
    if (area_a <= 0.0f || area_b <= 0.0f) {
        return 0.0f;
    }

    if (std::abs(a.angle) < 1e-3f && std::abs(b.angle) < 1e-3f) {
        const float ax0 = a.center.x - a.size.width * 0.5f;
        const float ax1 = a.center.x + a.size.width * 0.5f;
        const float ay0 = a.center.y - a.size.height * 0.5f;
        const float ay1 = a.center.y + a.size.height * 0.5f;

        const float bx0 = b.center.x - b.size.width * 0.5f;
        const float bx1 = b.center.x + b.size.width * 0.5f;
        const float by0 = b.center.y - b.size.height * 0.5f;
        const float by1 = b.center.y + b.size.height * 0.5f;

        const float iw = std::max(0.0f, std::min(ax1, bx1) - std::max(ax0, bx0));
        const float ih = std::max(0.0f, std::min(ay1, by1) - std::max(ay0, by0));
        const float inter_area = iw * ih;
        if (inter_area <= 0.0f) {
            return 0.0f;
        }
        const float denom = area_a + area_b - inter_area;
        return denom > 0.0f ? (inter_area / denom) : 0.0f;
    }

    const float ra = 0.5f * std::hypot(a.size.width, a.size.height);
    const float rb = 0.5f * std::hypot(b.size.width, b.size.height);
    const float dist = std::hypot(a.center.x - b.center.x, a.center.y - b.center.y);
    if (dist > ra + rb) {
        return 0.0f;
    }

    std::vector<cv::Point2f> inter;
    const int inter_type = cv::rotatedRectangleIntersection(a, b, inter);
    if (inter_type == cv::INTERSECT_NONE || inter.size() < 3) {
        return 0.0f;
    }

    std::vector<cv::Point2f> hull;
    cv::convexHull(inter, hull);
    const float inter_area = static_cast<float>(cv::contourArea(hull));
    if (inter_area <= 0.0f) {
        return 0.0f;
    }
    const float denom = area_a + area_b - inter_area;
    return denom > 0.0f ? (inter_area / denom) : 0.0f;
}

/**
 * Wrap an angle difference or value into [-90, 90) degrees (tile OBB period = 180 deg)
 * and apply exponential moving average smoothing.
 */
inline float smooth_angle_deg(float prev_deg, float curr_deg, float alpha) {
    auto wrap90 = [](float deg) {
        float x = std::fmod(deg + 90.0f, 180.0f);
        if (x < 0.0f) {
            x += 180.0f;
        }
        return x - 90.0f;
    };
    const float delta = wrap90(curr_deg - prev_deg);
    return wrap90(prev_deg + alpha * delta);
}

/**
 * Multi-object OBB tracker that recovers brief tile dropouts, suppresses 1-frame
 * false positives, stabilizes class labels via confidence-weighted voting, and
 * smooths box geometry via EMA.
 */
class TileTracker {
public:
    explicit TileTracker(TileTrackerConfig cfg = {}) : cfg_(cfg) {}

    void reset() noexcept { tracks_.clear(); }

    size_t active_track_count() const noexcept { return tracks_.size(); }

    std::vector<yolo::obb> update(const std::vector<yolo::obb>& detections) {
        for (auto& t : tracks_) {
            t.matched_this_frame = false;
        }

        struct MatchCandidate {
            size_t track_idx;
            size_t det_idx;
            float iou;
            bool confirmed;
        };

        std::vector<MatchCandidate> candidates;
        candidates.reserve(tracks_.size() * 2);
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            const bool confirmed = tracks_[ti].hits >= cfg_.min_hits;
            for (size_t di = 0; di < detections.size(); ++di) {
                const float iou = compute_obb_iou(tracks_[ti].box, detections[di].box);
                if (iou >= cfg_.match_iou_thresh) {
                    candidates.push_back(MatchCandidate{ti, di, iou, confirmed});
                }
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const MatchCandidate& lhs, const MatchCandidate& rhs) {
                      if (lhs.confirmed != rhs.confirmed) {
                          return lhs.confirmed > rhs.confirmed;
                      }
                      return lhs.iou > rhs.iou;
                  });

        std::vector<bool> track_used(tracks_.size(), false);
        std::vector<bool> det_used(detections.size(), false);

        for (const auto& c : candidates) {
            if (track_used[c.track_idx] || det_used[c.det_idx]) {
                continue;
            }
            track_used[c.track_idx] = true;
            det_used[c.det_idx] = true;

            Track& t = tracks_[c.track_idx];
            const yolo::obb& det = detections[c.det_idx];

            t.matched_this_frame = true;
            t.miss_count = 0;
            ++t.hits;

            const float a = cfg_.ema_alpha;
            t.box.center.x = (1.0f - a) * t.box.center.x + a * det.box.center.x;
            t.box.center.y = (1.0f - a) * t.box.center.y + a * det.box.center.y;
            t.box.size.width = (1.0f - a) * t.box.size.width + a * det.box.size.width;
            t.box.size.height = (1.0f - a) * t.box.size.height + a * det.box.size.height;
            t.box.angle = smooth_angle_deg(t.box.angle, det.box.angle, a);
            t.conf = (1.0f - a) * t.conf + a * det.conf;

            t.label_hist.push_back(LabelVote{det.label, det.conf});
            while (t.label_hist.size() > cfg_.label_window) {
                t.label_hist.pop_front();
            }
            t.label = select_voted_label(t.label_hist, t.label);
        }

        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (!track_used[ti]) {
                ++tracks_[ti].miss_count;
            }
        }

        for (size_t di = 0; di < detections.size(); ++di) {
            if (det_used[di]) {
                continue;
            }
            const yolo::obb& det = detections[di];
            Track t;
            t.box = det.box;
            t.conf = det.conf;
            t.label = det.label;
            t.hits = 1;
            t.miss_count = 0;
            t.matched_this_frame = true;
            t.label_hist.push_back(LabelVote{det.label, det.conf});
            tracks_.push_back(std::move(t));
        }

        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(),
                           [&](const Track& t) {
                               if (t.hits < cfg_.min_hits) {
                                   return t.miss_count > 0;
                               }
                               return t.miss_count > cfg_.max_miss;
                           }),
            tracks_.end());

        // Suppress unmatched coasting tracks overlapped by a freshly-matched confirmed track.
        std::vector<size_t> active_confirmed_indices;
        active_confirmed_indices.reserve(tracks_.size());
        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (tracks_[i].matched_this_frame && tracks_[i].hits >= cfg_.min_hits) {
                active_confirmed_indices.push_back(i);
            }
        }

        std::vector<bool> suppress_ghost(tracks_.size(), false);
        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (tracks_[i].miss_count == 0) {
                continue;
            }
            for (size_t ai : active_confirmed_indices) {
                if (compute_obb_iou(tracks_[i].box, tracks_[ai].box) >= cfg_.ghost_suppress_iou) {
                    suppress_ghost[i] = true;
                    break;
                }
            }
        }

        if (std::any_of(suppress_ghost.begin(), suppress_ghost.end(), [](bool b) { return b; })) {
            std::vector<Track> kept;
            kept.reserve(tracks_.size());
            for (size_t i = 0; i < tracks_.size(); ++i) {
                if (!suppress_ghost[i]) {
                    kept.push_back(std::move(tracks_[i]));
                }
            }
            tracks_ = std::move(kept);
        }

        std::vector<yolo::obb> output;
        output.reserve(tracks_.size());
        for (const auto& t : tracks_) {
            if (t.hits >= cfg_.min_hits) {
                output.push_back(yolo::obb{t.box, t.conf, t.label});
            }
        }
        return output;
    }

private:
    struct LabelVote {
        int label;
        float conf;
    };

    struct Track {
        cv::RotatedRect box;
        float conf = 0.0f;
        int label = 0;
        size_t hits = 0;
        size_t miss_count = 0;
        bool matched_this_frame = false;
        std::deque<LabelVote> label_hist;
    };

    static int select_voted_label(const std::deque<LabelVote>& hist, int current_label) {
        std::unordered_map<int, float> scores;
        scores.reserve(hist.size());
        for (const auto& v : hist) {
            scores[v.label] += v.conf;
        }
        int best_label = current_label;
        float best_score = scores.count(current_label) ? scores[current_label] : -1.0f;
        for (const auto& kv : scores) {
            if (kv.second > best_score) {
                best_score = kv.second;
                best_label = kv.first;
            }
        }
        return best_label;
    }

    TileTrackerConfig cfg_;
    std::vector<Track> tracks_;
};

}  // namespace mahjongROI

#endif  // MAHJONG_TILE_TRACKER_HPP
