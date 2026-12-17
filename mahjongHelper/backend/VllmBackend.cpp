#include "InferBackend.hpp"
#include "YOLO/preprocess.hpp"

extern "C" {
#include "third-party/cjson/cJSON.h"
}

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace infer {
namespace {

struct Detection {
    int label = -1;
    float cx = 0.0f;      // pixels in [0, inW]
    float cy = 0.0f;      // pixels in [0, inH]
    float w = 0.0f;       // pixels
    float h = 0.0f;       // pixels
    float angle = 0.0f;   // degrees in [-90, 90)
    float conf = 0.95f;   // (0, 1)
};

std::string base64Encode(const std::vector<uint8_t>& data) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);

    size_t i = 0;
    while (i + 2 < data.size()) {
        const uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                                (static_cast<uint32_t>(data[i + 1]) << 8) |
                                static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTable[(triple >> 18) & 0x3Fu]);
        out.push_back(kTable[(triple >> 12) & 0x3Fu]);
        out.push_back(kTable[(triple >> 6) & 0x3Fu]);
        out.push_back(kTable[triple & 0x3Fu]);
        i += 3;
    }
    const size_t rem = data.size() - i;
    if (rem == 1) {
        const uint32_t triple = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kTable[(triple >> 18) & 0x3Fu]);
        out.push_back(kTable[(triple >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                                (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kTable[(triple >> 18) & 0x3Fu]);
        out.push_back(kTable[(triple >> 12) & 0x3Fu]);
        out.push_back(kTable[(triple >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

float invSoftplus(float u) {
    u = std::max(u, 1e-4f);
    if (u > 20.0f) {
        return u;
    }
    return std::log(std::expm1(u));
}

float logit(float p) {
    p = std::clamp(p, 1e-4f, 1.0f - 1e-4f);
    return std::log(p / (1.0f - p));
}

float normalizeAngleDeg(float deg) {
    while (deg >= 90.0f) deg -= 180.0f;
    while (deg < -90.0f) deg += 180.0f;
    return deg;
}

std::string stripCodeFences(const std::string& raw) {
    size_t start = raw.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return {};
    size_t end = raw.find_last_not_of(" \t\r\n");
    std::string s = raw.substr(start, end - start + 1);

    if (s.rfind("```", 0) == 0) {
        size_t first_nl = s.find('\n');
        if (first_nl != std::string::npos) {
            s = s.substr(first_nl + 1);
            size_t close = s.rfind("```");
            if (close != std::string::npos) {
                s = s.substr(0, close);
            }
        }
    }

    size_t obj_start = s.find('{');
    size_t obj_end = s.rfind('}');
    if (obj_start != std::string::npos && obj_end != std::string::npos &&
        obj_end >= obj_start) {
        return s.substr(obj_start, obj_end - obj_start + 1);
    }
    return s;
}

// Reconstruct BGR image from preprocessFlow's 6-channel (HSV + BGR) float buffer.
cv::Mat reconstructBgrFromInput(const float* inputHost, int w, int h, int c) {
    if (c < 6) {
        throw std::runtime_error("VllmBackend expects 6-channel HSV+BGR input");
    }
    const size_t planeSize = static_cast<size_t>(w) * static_cast<size_t>(h);
    const float* bPlane = inputHost + 3 * planeSize;
    const float* gPlane = inputHost + 4 * planeSize;
    const float* rPlane = inputHost + 5 * planeSize;

    cv::Mat bgr(h, w, CV_8UC3);
    for (int y = 0; y < h; ++y) {
        cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
        const size_t rowOffset = static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            const size_t idx = rowOffset + static_cast<size_t>(x);
            const auto toByte = [](float v) -> uint8_t {
                const int iv = static_cast<int>(std::lround(v * 255.0f));
                return static_cast<uint8_t>(std::clamp(iv, 0, 255));
            };
            row[x] = cv::Vec3b(toByte(bPlane[idx]),
                               toByte(gPlane[idx]),
                               toByte(rPlane[idx]));
        }
    }
    return bgr;
}

// Invoke /usr/bin/curl via fork/execvp without shell interpolation.
std::string httpPostJson(const std::string& url,
                         const std::string& apiKey,
                         const std::string& jsonBody,
                         int timeoutSec) {
    int inPipe[2] = {-1, -1};
    int outPipe[2] = {-1, -1};
    int errPipe[2] = {-1, -1};

    if (pipe(inPipe) != 0 || pipe(outPipe) != 0 || pipe(errPipe) != 0) {
        if (inPipe[0] >= 0) close(inPipe[0]);
        if (inPipe[1] >= 0) close(inPipe[1]);
        if (outPipe[0] >= 0) close(outPipe[0]);
        if (outPipe[1] >= 0) close(outPipe[1]);
        if (errPipe[0] >= 0) close(errPipe[0]);
        if (errPipe[1] >= 0) close(errPipe[1]);
        throw std::runtime_error("VllmBackend: failed to create pipes for curl");
    }

    const pid_t pid = fork();
    if (pid < 0) {
        close(inPipe[0]); close(inPipe[1]);
        close(outPipe[0]); close(outPipe[1]);
        close(errPipe[0]); close(errPipe[1]);
        throw std::runtime_error("VllmBackend: fork() failed");
    }

    if (pid == 0) {
        dup2(inPipe[0], STDIN_FILENO);
        dup2(outPipe[1], STDOUT_FILENO);
        dup2(errPipe[1], STDERR_FILENO);

        close(inPipe[0]); close(inPipe[1]);
        close(outPipe[0]); close(outPipe[1]);
        close(errPipe[0]); close(errPipe[1]);

        const std::string timeoutStr = std::to_string(std::max(1, timeoutSec));
        const std::string authHeader = "Authorization: Bearer " + apiKey;

        std::vector<const char*> args = {
            "curl",
            "--silent",
            "--show-error",
            "--fail-with-body",
            "--max-time", timeoutStr.c_str(),
            "-X", "POST",
            "-H", "Content-Type: application/json",
        };
        if (!apiKey.empty()) {
            args.push_back("-H");
            args.push_back(authHeader.c_str());
        }
        args.push_back("--data-binary");
        args.push_back("@-");
        args.push_back(url.c_str());
        args.push_back(nullptr);

        execvp("curl", const_cast<char* const*>(args.data()));
        _exit(127);
    }

    close(inPipe[0]);
    close(outPipe[1]);
    close(errPipe[1]);

    // Write request body to curl stdin.
    size_t written = 0;
    while (written < jsonBody.size()) {
        const ssize_t n =
            write(inPipe[1], jsonBody.data() + written, jsonBody.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        written += static_cast<size_t>(n);
    }
    close(inPipe[1]);

    // Read stdout and stderr.
    auto readAll = [](int fd) -> std::string {
        std::string buf;
        char chunk[4096];
        while (true) {
            const ssize_t n = read(fd, chunk, sizeof(chunk));
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            buf.append(chunk, static_cast<size_t>(n));
        }
        return buf;
    };

    const std::string stdoutStr = readAll(outPipe[0]);
    const std::string stderrStr = readAll(errPipe[0]);
    close(outPipe[0]);
    close(errPipe[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::ostringstream oss;
        oss << "VllmBackend: curl HTTP request failed (exit="
            << (WIFEXITED(status) ? WEXITSTATUS(status) : -1) << "): "
            << stderrStr;
        if (!stdoutStr.empty()) {
            oss << " | body: " << stdoutStr.substr(0, 512);
        }
        throw std::runtime_error(oss.str());
    }
    return stdoutStr;
}

const std::vector<std::string>& fallbackClassNames() {
    static const std::vector<std::string> kNames = {
        "0m", "0p", "0s",
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
        "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
        "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
        "1z", "2z", "3z", "4z", "5z", "6z", "7z",
        "back"
    };
    return kNames;
}

void buildActiveLabelMaps(int numClasses,
                          std::vector<std::string>& idToName,
                          std::map<std::string, int>& nameToId) {
    idToName.clear();
    nameToId.clear();
    if (!yolo::gesture_classes_dict.empty()) {
        idToName.resize(static_cast<size_t>(numClasses));
        for (const auto& [id, name] : yolo::gesture_classes_dict) {
            if (id >= 0 && id < numClasses) {
                idToName[static_cast<size_t>(id)] = name;
                nameToId[name] = static_cast<int>(id);
            }
        }
        return;
    }

    const auto& fb = fallbackClassNames();
    const int n = std::min(numClasses, static_cast<int>(fb.size()));
    idToName.assign(fb.begin(), fb.begin() + n);
    for (int i = 0; i < n; ++i) {
        nameToId[fb[static_cast<size_t>(i)]] = i;
    }
}

std::string buildRequestJson(const std::string& model,
                             const std::string& base64Jpeg,
                             const std::vector<std::string>& allowedLabels,
                             const std::string& coordMode,
                             int inW,
                             int inH,
                             double temperature,
                             int maxTokens,
                             bool useJsonSchema,
                             bool disableThinking) {
    cJSON* root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "model", model.c_str());
    cJSON_AddNumberToObject(root, "temperature", temperature);
    cJSON_AddNumberToObject(root, "max_tokens", maxTokens);
    if (disableThinking) {
        cJSON* thinkingObj = cJSON_CreateObject();
        cJSON_AddStringToObject(thinkingObj, "type", "disabled");
        cJSON_AddItemToObject(root, "thinking", thinkingObj);
    }

    std::ostringstream labelList;
    for (size_t i = 0; i < allowedLabels.size(); ++i) {
        if (allowedLabels[i].empty()) continue;
        if (i > 0) labelList << ", ";
        labelList << allowedLabels[i];
    }

    const std::string coordDesc =
        (coordMode == "pixel")
            ? ("pixel coordinates on the " + std::to_string(inW) + "x" +
               std::to_string(inH) + " image (cx,w in [0," +
               std::to_string(inW) + "], cy,h in [0," + std::to_string(inH) +
               "])")
            : "normalized coordinates in [0, 1000] relative to image width and height";

    std::ostringstream sysPrompt;
    sysPrompt
        << "You are a Riichi Mahjong tile object detector. "
        << "Detect every visible mahjong tile in the image and output STRICT JSON only.\n"
        << "Allowed labels (MPSZ + red fives 0m/0p/0s + face-down back): "
        << labelList.str() << ".\n"
        << "Coordinate system: " << coordDesc << ".\n"
        << "For each tile return: label, cx, cy, w, h, angle (rotation in degrees in [-90, 90), 0 for upright, ~90/-90 for sideways meld tile), conf (0.0~1.0).";

    cJSON* messages = cJSON_CreateArray();

    cJSON* sysMsg = cJSON_CreateObject();
    cJSON_AddStringToObject(sysMsg, "role", "system");
    cJSON_AddStringToObject(sysMsg, "content", sysPrompt.str().c_str());
    cJSON_AddItemToArray(messages, sysMsg);

    cJSON* userMsg = cJSON_CreateObject();
    cJSON_AddStringToObject(userMsg, "role", "user");
    cJSON* contentArr = cJSON_CreateArray();

    cJSON* textPart = cJSON_CreateObject();
    cJSON_AddStringToObject(textPart, "type", "text");
    cJSON_AddStringToObject(
        textPart,
        "text",
        "Detect visible face-up mahjong tiles (hand tiles, melds, dora indicators, "
        "and discards; skip face-down wall tiles; output at most 25 tiles without "
        "repetition). Output strict JSON with key \"detections\" only.");
    cJSON_AddItemToArray(contentArr, textPart);

    cJSON* imgPart = cJSON_CreateObject();
    cJSON_AddStringToObject(imgPart, "type", "image_url");
    cJSON* imgUrlObj = cJSON_CreateObject();
    const std::string dataUri = "data:image/jpeg;base64," + base64Jpeg;
    cJSON_AddStringToObject(imgUrlObj, "url", dataUri.c_str());
    cJSON_AddItemToObject(imgPart, "image_url", imgUrlObj);
    cJSON_AddItemToArray(contentArr, imgPart);

    cJSON_AddItemToObject(userMsg, "content", contentArr);
    cJSON_AddItemToArray(messages, userMsg);
    cJSON_AddItemToObject(root, "messages", messages);

    if (useJsonSchema) {
        cJSON* respFmt = cJSON_CreateObject();
        cJSON_AddStringToObject(respFmt, "type", "json_schema");

        cJSON* js = cJSON_CreateObject();
        cJSON_AddStringToObject(js, "name", "mahjong_detections");
        cJSON_AddBoolToObject(js, "strict", 1);

        cJSON* schema = cJSON_CreateObject();
        cJSON_AddStringToObject(schema, "type", "object");
        cJSON_AddBoolToObject(schema, "additionalProperties", 0);

        cJSON* props = cJSON_CreateObject();
        cJSON* detProp = cJSON_CreateObject();
        cJSON_AddStringToObject(detProp, "type", "array");

        cJSON* itemSchema = cJSON_CreateObject();
        cJSON_AddStringToObject(itemSchema, "type", "object");
        cJSON_AddBoolToObject(itemSchema, "additionalProperties", 0);

        cJSON* itemProps = cJSON_CreateObject();

        cJSON* labelSchema = cJSON_CreateObject();
        cJSON_AddStringToObject(labelSchema, "type", "string");
        cJSON* labelEnum = cJSON_CreateArray();
        for (const auto& lbl : allowedLabels) {
            if (!lbl.empty()) {
                cJSON_AddItemToArray(labelEnum, cJSON_CreateString(lbl.c_str()));
            }
        }
        if (cJSON_GetArraySize(labelEnum) > 0) {
            cJSON_AddItemToObject(labelSchema, "enum", labelEnum);
        } else {
            cJSON_Delete(labelEnum);
        }
        cJSON_AddItemToObject(itemProps, "label", labelSchema);

        for (const char* numField : {"cx", "cy", "w", "h", "angle", "conf"}) {
            cJSON* numSchema = cJSON_CreateObject();
            cJSON_AddStringToObject(numSchema, "type", "number");
            cJSON_AddItemToObject(itemProps, numField, numSchema);
        }
        cJSON_AddItemToObject(itemSchema, "properties", itemProps);

        cJSON* itemReq = cJSON_CreateArray();
        for (const char* reqField :
             {"label", "cx", "cy", "w", "h", "angle", "conf"}) {
            cJSON_AddItemToArray(itemReq, cJSON_CreateString(reqField));
        }
        cJSON_AddItemToObject(itemSchema, "required", itemReq);

        cJSON_AddItemToObject(detProp, "items", itemSchema);
        cJSON_AddItemToObject(props, "detections", detProp);
        cJSON_AddItemToObject(schema, "properties", props);

        cJSON* rootReq = cJSON_CreateArray();
        cJSON_AddItemToArray(rootReq, cJSON_CreateString("detections"));
        cJSON_AddItemToObject(schema, "required", rootReq);

        cJSON_AddItemToObject(js, "schema", schema);
        cJSON_AddItemToObject(respFmt, "json_schema", js);
        cJSON_AddItemToObject(root, "response_format", respFmt);
    }

    char* printed = cJSON_PrintUnformatted(root);
    std::string out(printed ? printed : "");
    if (printed) cJSON_free(printed);
    cJSON_Delete(root);
    return out;
}

std::vector<Detection> parseResponseDetections(
    const std::string& responseBody,
    const std::map<std::string, int>& nameToId,
    int numClasses,
    const std::string& coordMode,
    int inW,
    int inH,
    bool debugLog) {
    std::vector<Detection> dets;

    cJSON* root = cJSON_Parse(responseBody.c_str());
    if (!root) {
        if (debugLog) {
            std::cerr << "[VllmBackend] Failed to parse HTTP response JSON."
                      << std::endl;
        }
        return dets;
    }
    if (debugLog) {
        std::cerr << "[VllmBackend] Raw HTTP response (first 600 chars): "
                  << responseBody.substr(0, 600) << std::endl;
    }

    // Extract choices[0].message.content (OpenAI / vLLM chat completions format)
    // or fall back to treating root itself as the detections object.
    cJSON* payloadRoot = nullptr;
    bool ownsPayloadRoot = false;

    cJSON* choices = cJSON_GetObjectItemCaseSensitive(root, "choices");
    if (cJSON_IsArray(choices) && cJSON_GetArraySize(choices) > 0) {
        cJSON* first = cJSON_GetArrayItem(choices, 0);
        cJSON* msg = cJSON_GetObjectItemCaseSensitive(first, "message");
        cJSON* content = cJSON_GetObjectItemCaseSensitive(msg, "content");
        if (cJSON_IsString(content) && content->valuestring != nullptr) {
            const std::string cleaned = stripCodeFences(content->valuestring);
            if (debugLog) {
                std::cerr << "[VllmBackend] Model output: "
                          << cleaned.substr(0, 512) << std::endl;
            }
            payloadRoot = cJSON_Parse(cleaned.c_str());
            if (!payloadRoot) {
                // Recover partial detections if the LLM hit max_tokens mid-array.
                size_t lastObjEnd = cleaned.rfind('}');
                if (lastObjEnd != std::string::npos) {
                    std::string repaired = cleaned.substr(0, lastObjEnd + 1) + "]}";
                    payloadRoot = cJSON_Parse(repaired.c_str());
                }
            }
            ownsPayloadRoot = true;
        }
    } else if (cJSON_GetObjectItemCaseSensitive(root, "detections") != nullptr) {
        payloadRoot = root;
    }

    if (!payloadRoot) {
        cJSON_Delete(root);
        return dets;
    }

    cJSON* arr = cJSON_GetObjectItemCaseSensitive(payloadRoot, "detections");
    if (cJSON_IsArray(arr)) {
        const float sx =
            (coordMode == "pixel") ? 1.0f : (static_cast<float>(inW) / 1000.0f);
        const float sy =
            (coordMode == "pixel") ? 1.0f : (static_cast<float>(inH) / 1000.0f);

        const int count = cJSON_GetArraySize(arr);
        dets.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            cJSON* item = cJSON_GetArrayItem(arr, i);
            if (!cJSON_IsObject(item)) continue;

            int labelId = -1;
            cJSON* lbl = cJSON_GetObjectItemCaseSensitive(item, "label");
            if (cJSON_IsString(lbl) && lbl->valuestring != nullptr) {
                auto it = nameToId.find(lbl->valuestring);
                if (it != nameToId.end()) {
                    labelId = it->second;
                }
            } else if (cJSON_IsNumber(lbl)) {
                labelId = lbl->valueint;
            }
            if (labelId < 0 || labelId >= numClasses) continue;

            float cx = 0.0f, cy = 0.0f, bw = 0.0f, bh = 0.0f;
            cJSON* jcx = cJSON_GetObjectItemCaseSensitive(item, "cx");
            cJSON* jcy = cJSON_GetObjectItemCaseSensitive(item, "cy");
            cJSON* jw = cJSON_GetObjectItemCaseSensitive(item, "w");
            cJSON* jh = cJSON_GetObjectItemCaseSensitive(item, "h");

            if (cJSON_IsNumber(jcx) && cJSON_IsNumber(jcy) &&
                cJSON_IsNumber(jw) && cJSON_IsNumber(jh)) {
                cx = static_cast<float>(jcx->valuedouble) * sx;
                cy = static_cast<float>(jcy->valuedouble) * sy;
                bw = static_cast<float>(jw->valuedouble) * sx;
                bh = static_cast<float>(jh->valuedouble) * sy;
            } else {
                // Graceful fallback for [x1, y1, x2, y2] bbox format.
                cJSON* jbbox = cJSON_GetObjectItemCaseSensitive(item, "bbox");
                if (cJSON_IsArray(jbbox) && cJSON_GetArraySize(jbbox) == 4) {
                    const float x1 = static_cast<float>(cJSON_GetArrayItem(jbbox, 0)->valuedouble) * sx;
                    const float y1 = static_cast<float>(cJSON_GetArrayItem(jbbox, 1)->valuedouble) * sy;
                    const float x2 = static_cast<float>(cJSON_GetArrayItem(jbbox, 2)->valuedouble) * sx;
                    const float y2 = static_cast<float>(cJSON_GetArrayItem(jbbox, 3)->valuedouble) * sy;
                    cx = 0.5f * (x1 + x2);
                    cy = 0.5f * (y1 + y2);
                    bw = std::abs(x2 - x1);
                    bh = std::abs(y2 - y1);
                } else {
                    continue;
                }
            }

            if (bw < 1.0f || bh < 1.0f) continue;

            float angle = 0.0f;
            cJSON* jang = cJSON_GetObjectItemCaseSensitive(item, "angle");
            if (cJSON_IsNumber(jang)) {
                angle = normalizeAngleDeg(static_cast<float>(jang->valuedouble));
            }

            float conf = 0.95f;
            cJSON* jconf = cJSON_GetObjectItemCaseSensitive(item, "conf");
            if (cJSON_IsNumber(jconf)) {
                conf = std::clamp(static_cast<float>(jconf->valuedouble), 0.01f, 0.999f);
            }

            Detection d;
            d.label = labelId;
            d.cx = std::clamp(cx, 0.0f, static_cast<float>(inW));
            d.cy = std::clamp(cy, 0.0f, static_cast<float>(inH));
            d.w = bw;
            d.h = bh;
            d.angle = angle;
            d.conf = conf;
            dets.push_back(d);
        }
    }

    if (ownsPayloadRoot) cJSON_Delete(payloadRoot);
    cJSON_Delete(root);
    return dets;
}

// Synthesize pseudo-YOLO feature maps (3 heads: stride 8, 16, 32) such that
// yolo::get_boxes() decodes them back into the exact LLM detections.
void encodeDetectionsToPseudoYolo(const std::vector<Detection>& dets,
                                  int inW,
                                  int inH,
                                  int numClasses,
                                  std::vector<std::vector<float>>& hostOutputs) {
    static constexpr std::array<int, 3> kSteps = {8, 16, 32};
    hostOutputs.resize(kSteps.size() * 2);

    std::array<std::vector<uint8_t>, 3> occupied;
    std::array<int, 3> headW{};
    std::array<int, 3> headH{};

    for (size_t hIdx = 0; hIdx < kSteps.size(); ++hIdx) {
        const int pw = std::max(1, inW / kSteps[hIdx]);
        const int ph = std::max(1, inH / kSteps[hIdx]);
        headW[hIdx] = pw;
        headH[hIdx] = ph;
        const size_t area = static_cast<size_t>(pw) * static_cast<size_t>(ph);

        auto& loc = hostOutputs[hIdx * 2];
        auto& cls = hostOutputs[hIdx * 2 + 1];

        loc.assign(area * 7, 0.0f);
        // Set objectness logit channel 0 to -20.0f so empty cells are suppressed.
        std::fill(loc.begin(), loc.begin() + static_cast<std::ptrdiff_t>(area), -20.0f);
        cls.assign(area * static_cast<size_t>(numClasses), -20.0f);
        occupied[hIdx].assign(area, 0);
    }

    static constexpr float kObjLogit = 10.0f;
    const float kObjSigmoid = 1.0f / (1.0f + std::exp(-kObjLogit));

    for (const auto& d : dets) {
        if (d.label < 0 || d.label >= numClasses) continue;

        bool placed = false;
        for (size_t hIdx = 0; hIdx < kSteps.size() && !placed; ++hIdx) {
            const int step = kSteps[hIdx];
            const int pw = headW[hIdx];
            const int ph = headH[hIdx];
            const size_t area = static_cast<size_t>(pw) * static_cast<size_t>(ph);

            const float cxGrid = d.cx / static_cast<float>(step);
            const float cyGrid = d.cy / static_cast<float>(step);
            const float bwGrid = std::max(d.w / static_cast<float>(step), 0.25f);
            const float bhGrid = std::max(d.h / static_cast<float>(step), 0.25f);

            const int gx0 = std::clamp(static_cast<int>(std::lround(cxGrid)), 0, pw - 1);
            const int gy0 = std::clamp(static_cast<int>(std::lround(cyGrid)), 0, ph - 1);

            // Try the nearest grid cell first, then immediate 3x3 neighbors on collision.
            static constexpr std::array<std::pair<int, int>, 9> kOffsets = {{
                {0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1},
                {1, 1}, {-1, -1}, {1, -1}, {-1, 1}
            }};

            for (const auto& [ox, oy] : kOffsets) {
                const int gx = gx0 + ox;
                const int gy = gy0 + oy;
                if (gx < 0 || gx >= pw || gy < 0 || gy >= ph) continue;
                const size_t j =
                    static_cast<size_t>(gy) * static_cast<size_t>(pw) +
                    static_cast<size_t>(gx);
                if (occupied[hIdx][j]) continue;

                const float theta =
                    d.angle * std::numbers::pi_v<float> / 180.0f;
                const float c = std::cos(theta);
                const float s = std::sin(theta);

                // Inverse of decode.cpp:
                //   cx = x - du * cos(theta) + dv * sin(theta)
                //   cy = y - du * sin(theta) - dv * cos(theta)
                const float dx = static_cast<float>(gx) - cxGrid;
                const float dy = static_cast<float>(gy) - cyGrid;
                const float du = dx * c + dy * s;
                const float dv = -dx * s + dy * c;

                const float l = 0.5f * bwGrid + du;
                const float r = 0.5f * bwGrid - du;
                const float t = 0.5f * bhGrid + dv;
                const float b = 0.5f * bhGrid - dv;

                // If neighbor offset pushes l/r/t/b non-positive, skip to next candidate/head.
                if (l <= 0.02f || r <= 0.02f || t <= 0.02f || b <= 0.02f) {
                    if (ox != 0 || oy != 0) continue;
                }

                auto& loc = hostOutputs[hIdx * 2];
                auto& cls = hostOutputs[hIdx * 2 + 1];

                loc[j] = kObjLogit;
                loc[j + area] = invSoftplus(std::max(l, 0.02f));
                loc[j + 2 * area] = invSoftplus(std::max(r, 0.02f));
                loc[j + 3 * area] = invSoftplus(std::max(t, 0.02f));
                loc[j + 4 * area] = invSoftplus(std::max(b, 0.02f));
                loc[j + 5 * area] = std::sin(2.0f * theta);
                loc[j + 6 * area] = std::cos(2.0f * theta);

                const float clsProb = std::clamp(d.conf / kObjSigmoid, 0.01f, 0.999f);
                cls[static_cast<size_t>(d.label) * area + j] = logit(clsProb);

                occupied[hIdx][j] = 1;
                placed = true;
                break;
            }
        }
    }
}

}  // namespace

struct InferBackend::Impl {
    bool initialized = false;

    std::string baseUrl = "http://127.0.0.1:8000/v1/chat/completions";
    std::string modelName = "Qwen/Qwen2.5-VL-7B-Instruct";
    std::string apiKey;
    std::string coordMode = "norm1000";

    int inW = 640;
    int inH = 640;
    int inC = 6;
    int numClasses = 38;
    int jpegQuality = 85;
    int timeoutSec = 60;
    int maxTokens = 2048;
    double temperature = 0.0;
    bool useJsonSchema = true;
    bool disableThinking = false;
    bool debugLog = false;

    size_t hostInBytes = 0;
    std::vector<std::vector<int64_t>> outShapes;

    void init(const std::string& configPath, int /*deviceId*/) {
        initialized = false;

        if (!configPath.empty()) {
            const YAML::Node cfg = YAML::LoadFile(configPath);
            if (cfg["base_url"]) baseUrl = cfg["base_url"].as<std::string>();
            if (cfg["model"]) modelName = cfg["model"].as<std::string>();
            if (cfg["api_key"]) apiKey = cfg["api_key"].as<std::string>();
            if (cfg["coord_mode"]) coordMode = cfg["coord_mode"].as<std::string>();
            if (cfg["input_width"]) inW = cfg["input_width"].as<int>();
            if (cfg["input_height"]) inH = cfg["input_height"].as<int>();
            if (cfg["num_classes"]) numClasses = cfg["num_classes"].as<int>();
            if (cfg["jpeg_quality"]) jpegQuality = cfg["jpeg_quality"].as<int>();
            if (cfg["timeout_sec"]) timeoutSec = cfg["timeout_sec"].as<int>();
            if (cfg["max_tokens"]) maxTokens = cfg["max_tokens"].as<int>();
            if (cfg["temperature"]) temperature = cfg["temperature"].as<double>();
            if (cfg["use_json_schema"]) useJsonSchema = cfg["use_json_schema"].as<bool>();
            if (cfg["disable_thinking"]) disableThinking = cfg["disable_thinking"].as<bool>();
            if (cfg["debug_log"]) debugLog = cfg["debug_log"].as<bool>();
        }

        // Environment variable overrides (keeps API keys out of committed files).
        if (const char* envUrl = std::getenv("VLLM_BASE_URL"); envUrl && *envUrl) {
            baseUrl = envUrl;
        }
        if (const char* envModel = std::getenv("VLLM_MODEL"); envModel && *envModel) {
            modelName = envModel;
        }
        if (const char* envKey = std::getenv("VLLM_API_KEY"); envKey && *envKey) {
            apiKey = envKey;
        } else if (apiKey.empty()) {
            if (const char* oaiKey = std::getenv("OPENAI_API_KEY"); oaiKey && *oaiKey) {
                apiKey = oaiKey;
            }
        }

        // Normalize base_url: accept https://host, https://host/v1, or full .../chat/completions.
        while (!baseUrl.empty() && baseUrl.back() == '/') {
            baseUrl.pop_back();
        }
        const std::string kChatSuffix = "/chat/completions";
        if (baseUrl.size() < kChatSuffix.size() ||
            baseUrl.compare(baseUrl.size() - kChatSuffix.size(), kChatSuffix.size(), kChatSuffix) != 0) {
            const std::string kV1Suffix = "/v1";
            if (baseUrl.size() >= kV1Suffix.size() &&
                baseUrl.compare(baseUrl.size() - kV1Suffix.size(), kV1Suffix.size(), kV1Suffix) == 0) {
                baseUrl += kChatSuffix;
            } else {
                baseUrl += "/v1/chat/completions";
            }
        }

        if (inW < 32 || inH < 32 || (inW % 32) != 0 || (inH % 32) != 0) {
            throw std::runtime_error(
                "VllmBackend: input_width and input_height must be positive multiples of 32");
        }
        if (numClasses <= 0) {
            throw std::runtime_error("VllmBackend: num_classes must be > 0");
        }

        inC = 6;
        hostInBytes = static_cast<size_t>(inW) * static_cast<size_t>(inH) *
                      static_cast<size_t>(inC) * sizeof(float);

        outShapes.clear();
        for (int step : {8, 16, 32}) {
            const int64_t ph = static_cast<int64_t>(inH / step);
            const int64_t pw = static_cast<int64_t>(inW / step);
            outShapes.push_back({1, 7, ph, pw});
            outShapes.push_back({1, static_cast<int64_t>(numClasses), ph, pw});
        }

        initialized = true;
    }

    void infer(const float* inputHost,
               size_t inputByteCount,
               std::vector<std::vector<float>>& hostOutputs) {
        if (!initialized) {
            throw std::runtime_error("VllmBackend::infer called before init()");
        }
        if (!inputHost || inputByteCount != hostInBytes) {
            throw std::runtime_error("VllmBackend::infer input buffer size mismatch");
        }

        std::vector<std::string> idToName;
        std::map<std::string, int> nameToId;
        buildActiveLabelMaps(numClasses, idToName, nameToId);

        const cv::Mat bgr = reconstructBgrFromInput(inputHost, inW, inH, inC);
        std::vector<uint8_t> jpegBuf;
        const std::vector<int> encParams = {
            cv::IMWRITE_JPEG_QUALITY, std::clamp(jpegQuality, 10, 100)
        };
        if (!cv::imencode(".jpg", bgr, jpegBuf, encParams)) {
            throw std::runtime_error("VllmBackend: failed to JPEG-encode input frame");
        }
        const std::string b64 = base64Encode(jpegBuf);

        const std::string reqJson = buildRequestJson(
            modelName, b64, idToName, coordMode, inW, inH,
            temperature, maxTokens, useJsonSchema, disableThinking);

        std::vector<Detection> dets;
        try {
            const std::string respJson =
                httpPostJson(baseUrl, apiKey, reqJson, timeoutSec);
            dets = parseResponseDetections(
                respJson, nameToId, numClasses, coordMode, inW, inH, debugLog);
        } catch (const std::exception& e) {
            std::cerr << "[VllmBackend] Inference error (returning empty frame): "
                      << e.what() << std::endl;
        }

        encodeDetectionsToPseudoYolo(dets, inW, inH, numClasses, hostOutputs);
    }
};

InferBackend::InferBackend() : Impl_(std::make_unique<Impl>()) {}
InferBackend::~InferBackend() = default;

void InferBackend::init(const std::string& modelPath, int deviceId) {
    Impl_->init(modelPath, deviceId);
}

int InferBackend::inputWidth() const { return Impl_->inW; }
int InferBackend::inputHeight() const { return Impl_->inH; }
int InferBackend::inputChannels() const { return Impl_->inC; }
size_t InferBackend::inputBytes() const { return Impl_->hostInBytes; }

const std::vector<std::vector<int64_t>>& InferBackend::outputShapes() const {
    return Impl_->outShapes;
}

void InferBackend::infer(const float* inputHost,
                         size_t inputByteCount,
                         std::vector<std::vector<float>>& hostOutputs) {
    Impl_->infer(inputHost, inputByteCount, hostOutputs);
}

}  // namespace infer
