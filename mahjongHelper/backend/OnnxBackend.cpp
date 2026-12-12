#include "InferBackend.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace infer {
namespace {

// 用 weak_ptr + shared_ptr 共享同一个 Ort::Env，确保随最后一个 InferBackend
// 在 main() 返回前确定性析构，避免 static Ort::Env 拖到 exit() 阶段与 CUDA/OpenCV 析构冲突。
std::shared_ptr<Ort::Env> acquireOrtEnv() {
    static std::mutex mtx;
    static std::weak_ptr<Ort::Env> weakEnv;

    std::lock_guard<std::mutex> lock(mtx);
    std::shared_ptr<Ort::Env> env = weakEnv.lock();
    if (!env) {
        env = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING,
                                         "mahjongHelper");
        weakEnv = env;
    }
    return env;
}

void validateSupportedDtype(ONNXTensorElementDataType type,
                            const char* tensorDesc) {
    if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        throw std::runtime_error(
            std::string(tensorDesc) + " has unsupported ONNX dtype: " +
            std::to_string(static_cast<int>(type)));
    }
}

uint16_t floatToHalf(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    }

    const int unbiased = static_cast<int>(exp) - 127 + 15;
    if (unbiased >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased <= 0) {
        if (unbiased < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t fullMant = mant | 0x800000u;
        const int shift = 14 - unbiased;
        const uint32_t halfMant = fullMant >> shift;
        const uint32_t rem = fullMant & ((1u << shift) - 1u);
        const uint32_t halfBit = 1u << (shift - 1);
        const uint32_t rounded =
            halfMant +
            ((rem > halfBit || (rem == halfBit && (halfMant & 1u))) ? 1u : 0u);
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t halfMant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t result = (static_cast<uint32_t>(unbiased) << 10) | halfMant;
    if (rem > 0x1000u || (rem == 0x1000u && (halfMant & 1u))) {
        ++result;
    }
    return static_cast<uint16_t>(sign | result);
}

float halfToFloat(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int exp32 = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp32;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(exp32) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

size_t calcElementCount(const std::vector<int64_t>& shape,
                        const char* tensorDesc) {
    if (shape.empty()) {
        throw std::runtime_error(std::string(tensorDesc) + " has empty shape");
    }
    size_t total = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            throw std::runtime_error(
                std::string(tensorDesc) + " has non-positive dim[" +
                std::to_string(i) + "]=" + std::to_string(shape[i]) +
                " (dynamic non-batch shapes are not supported)");
        }
        const size_t dim = static_cast<size_t>(shape[i]);
        if (total > std::numeric_limits<size_t>::max() / dim) {
            throw std::runtime_error(std::string(tensorDesc) +
                                     " element count overflow");
        }
        total *= dim;
    }
    return total;
}

}  // namespace

struct InferBackend::Impl {
    bool initialized = false;

    std::shared_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memoryInfo{nullptr};

    std::string inName;
    const char* inNamePtr = nullptr;
    std::vector<int64_t> inShape;
    ONNXTensorElementDataType inType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    size_t inElements = 0;
    size_t hostInBytes = 0;
    int inW = 0;
    int inH = 0;
    int inC = 0;
    std::vector<uint16_t> inFp16Buf;

    std::vector<std::string> outNames;
    std::vector<const char*> outNamePtrs;
    std::vector<std::vector<int64_t>> outShapes;
    std::vector<ONNXTensorElementDataType> outTypes;

    void init(const std::string& onnxPath, int deviceId) {
        // 先持有 env 再 releaseModelState()，确保重复调用 init() 时复用同一份 Ort::Env。
        std::shared_ptr<Ort::Env> nextEnv = env ? env : acquireOrtEnv();
        if (initialized || session || env) {
            releaseModelState();
        }
        env = std::move(nextEnv);

        try {

            Ort::SessionOptions sessionOptions;
            sessionOptions.SetGraphOptimizationLevel(
                GraphOptimizationLevel::ORT_ENABLE_ALL);

            // deviceId >= 0 时若当前 ORT 编译包含 CUDA EP 则优先启用，否则回退 CPU；
            // deviceId < 0 时强制使用 CPU。
            if (deviceId >= 0) {
                const std::vector<std::string> providers =
                    Ort::GetAvailableProviders();
                const bool hasCuda =
                    std::find(providers.begin(),
                              providers.end(),
                              "CUDAExecutionProvider") != providers.end();
                if (hasCuda) {
                    try {
                        OrtCUDAProviderOptions cudaOpts{};
                        cudaOpts.device_id = deviceId;
                        sessionOptions.AppendExecutionProvider_CUDA(cudaOpts);
                    } catch (const Ort::Exception& e) {
                        std::cerr
                            << "[OnnxBackend] CUDAExecutionProvider init "
                               "failed ("
                            << e.what()
                            << "), falling back to CPUExecutionProvider."
                            << std::endl;
                    }
                }
            }

            session = std::make_unique<Ort::Session>(
                *env, onnxPath.c_str(), sessionOptions);
            memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                                    OrtMemTypeDefault);

            Ort::AllocatorWithDefaultOptions allocator;

            // 1. 校验并缓存单输入元数据（NCHW）
            const size_t numIn = session->GetInputCount();
            if (numIn != 1) {
                throw std::runtime_error(
                    "Expected exactly 1 model input, got " +
                    std::to_string(numIn));
            }

            {
                Ort::AllocatedStringPtr namePtr =
                    session->GetInputNameAllocated(0, allocator);
                if (!namePtr) {
                    throw std::runtime_error(
                        "GetInputNameAllocated(0) returned nullptr");
                }
                inName = namePtr.get();
                inNamePtr = inName.c_str();
            }

            Ort::TypeInfo inTypeInfo = session->GetInputTypeInfo(0);
            if (inTypeInfo.GetONNXType() != ONNX_TYPE_TENSOR) {
                throw std::runtime_error("model input[0] is not a tensor");
            }
            auto inTensorInfo = inTypeInfo.GetTensorTypeAndShapeInfo();
            inType = inTensorInfo.GetElementType();
            validateSupportedDtype(inType, "model input[0]");

            inShape = inTensorInfo.GetShape();
            if (inShape.size() != 4) {
                throw std::runtime_error(
                    "Expected 4D NCHW input tensor, got rank=" +
                    std::to_string(inShape.size()));
            }
            // 允许动态 batch（dim[0] <= 0）按单帧 batch=1 处理
            if (inShape[0] <= 0) {
                inShape[0] = 1;
            }

            inElements = calcElementCount(inShape, "model input[0]");
            if (inShape[1] > std::numeric_limits<int>::max() ||
                inShape[2] > std::numeric_limits<int>::max() ||
                inShape[3] > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Model input C/H/W exceeds int range");
            }
            inC = static_cast<int>(inShape[1]);
            inH = static_cast<int>(inShape[2]);
            inW = static_cast<int>(inShape[3]);

            if (inElements >
                std::numeric_limits<size_t>::max() / sizeof(float)) {
                throw std::runtime_error("Host input byte size overflow");
            }
            hostInBytes = inElements * sizeof(float);

            if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                inFp16Buf.resize(inElements);
            }

            // 2. 校验并缓存多输出元数据
            const size_t numOut = session->GetOutputCount();
            if (numOut == 0) {
                throw std::runtime_error("Model has 0 outputs");
            }

            outNames.resize(numOut);
            outNamePtrs.resize(numOut, nullptr);
            outShapes.resize(numOut);
            outTypes.resize(numOut, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);

            for (size_t i = 0; i < numOut; ++i) {
                const std::string tag =
                    "model output[" + std::to_string(i) + "]";

                Ort::AllocatedStringPtr namePtr =
                    session->GetOutputNameAllocated(i, allocator);
                if (!namePtr) {
                    throw std::runtime_error(tag + " name is nullptr");
                }
                outNames[i] = namePtr.get();

                Ort::TypeInfo outTypeInfo = session->GetOutputTypeInfo(i);
                if (outTypeInfo.GetONNXType() != ONNX_TYPE_TENSOR) {
                    throw std::runtime_error(tag + " is not a tensor");
                }
                auto outTensorInfo = outTypeInfo.GetTensorTypeAndShapeInfo();
                outTypes[i] = outTensorInfo.GetElementType();
                validateSupportedDtype(outTypes[i], tag.c_str());

                outShapes[i] = outTensorInfo.GetShape();
                if (!outShapes[i].empty() && outShapes[i][0] <= 0) {
                    outShapes[i][0] = 1;
                }
                (void)calcElementCount(outShapes[i], tag.c_str());
            }

            for (size_t i = 0; i < numOut; ++i) {
                outNamePtrs[i] = outNames[i].c_str();
            }

            initialized = true;
        } catch (...) {
            release();
            throw;
        }
    }

    // 执行单帧推理：上层统一收发 float32，内部按模型实际 dtype 适配 FP32/FP16
    void infer(const float* inputHost,
               size_t inputByteCount,
               std::vector<std::vector<float>>& hostOutputs) {
        if (!initialized) {
            throw std::runtime_error("InferBackend is not initialized");
        }
        if (!inputHost) {
            throw std::invalid_argument("inputHost is nullptr");
        }
        if (inputByteCount != hostInBytes) {
            throw std::runtime_error(
                "Input byte size mismatch: got " +
                std::to_string(inputByteCount) + ", expected " +
                std::to_string(hostInBytes));
        }

        Ort::Value inputTensor{nullptr};
        if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            inputTensor = Ort::Value::CreateTensor<float>(
                memoryInfo,
                const_cast<float*>(inputHost),
                inElements,
                inShape.data(),
                inShape.size());
        } else {
            for (size_t k = 0; k < inElements; ++k) {
                inFp16Buf[k] = floatToHalf(inputHost[k]);
            }
            inputTensor = Ort::Value::CreateTensor(
                memoryInfo,
                inFp16Buf.data(),
                inFp16Buf.size() * sizeof(uint16_t),
                inShape.data(),
                inShape.size(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        }

        std::vector<Ort::Value> outTensors = session->Run(Ort::RunOptions{nullptr},
                                                          &inNamePtr,
                                                          &inputTensor,
                                                          1,
                                                          outNamePtrs.data(),
                                                          outNamePtrs.size());

        const size_t numOut = outNamePtrs.size();
        if (outTensors.size() != numOut) {
            throw std::runtime_error("Unexpected ONNX output tensor count: got " +
                                     std::to_string(outTensors.size()) +
                                     ", expected " + std::to_string(numOut));
        }

        hostOutputs.resize(numOut);
        for (size_t i = 0; i < numOut; ++i) {
            if (!outTensors[i].IsTensor()) {
                throw std::runtime_error("Runtime output[" + std::to_string(i) +
                                         "] is not a tensor");
            }
            auto info = outTensors[i].GetTensorTypeAndShapeInfo();
            const size_t count = info.GetElementCount();
            const ONNXTensorElementDataType elemType = info.GetElementType();

            hostOutputs[i].resize(count);
            if (count == 0) {
                continue;
            }

            if (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                const float* src = outTensors[i].GetTensorData<float>();
                std::memcpy(hostOutputs[i].data(), src, count * sizeof(float));
            } else if (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                const auto* src = static_cast<const uint16_t*>(
                    outTensors[i].GetTensorMutableRawData());
                for (size_t k = 0; k < count; ++k) {
                    hostOutputs[i][k] = halfToFloat(src[k]);
                }
            } else {
                throw std::runtime_error(
                    "Runtime output[" + std::to_string(i) +
                    "] has unsupported ONNX dtype: " +
                    std::to_string(static_cast<int>(elemType)));
            }
        }
    }

    void releaseModelState() noexcept {
        session.reset();
        memoryInfo = Ort::MemoryInfo{nullptr};

        inName.clear();
        inNamePtr = nullptr;
        inShape.clear();
        inType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        inElements = 0;
        hostInBytes = 0;
        inW = 0;
        inH = 0;
        inC = 0;
        inFp16Buf.clear();

        outNames.clear();
        outNamePtrs.clear();
        outShapes.clear();
        outTypes.clear();

        initialized = false;
    }

    void release() noexcept {
        releaseModelState();
        env.reset();
    }

    ~Impl() { release(); }
};

InferBackend::InferBackend() : Impl_(std::make_unique<Impl>()) {}
InferBackend::~InferBackend() = default;

void InferBackend::init(const std::string& modelPath, int deviceId) {
    Impl_->init(modelPath, deviceId);
}

int InferBackend::inputWidth() const {
    return Impl_->inW;
}

int InferBackend::inputHeight() const {
    return Impl_->inH;
}

int InferBackend::inputChannels() const {
    return Impl_->inC;
}

size_t InferBackend::inputBytes() const {
    return Impl_->hostInBytes;
}

const std::vector<std::vector<int64_t>>& InferBackend::outputShapes() const {
    return Impl_->outShapes;
}

void InferBackend::infer(const float* inputHost,
                         size_t inputByteCount,
                         std::vector<std::vector<float>>& hostOutputs) {
    Impl_->infer(inputHost, inputByteCount, hostOutputs);
}

}  // namespace infer
