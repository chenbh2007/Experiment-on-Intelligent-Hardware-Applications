#include "InferBackend.hpp"

#include <acl/acl.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace infer {
namespace {

#define ACL_CHECK(call)                                                     \
    do {                                                                    \
        aclError _acl_err = (call);                                         \
        if (_acl_err != ACL_SUCCESS) {                                      \
            throw std::runtime_error(std::string(#call) + " failed, code=" +\
                                     std::to_string(_acl_err));             \
        }                                                                   \
    } while (0)

struct AclGlobalState {
    std::mutex mtx;
    int aclRefCount = 0;
    std::map<int32_t, int> deviceRefCounts;
};

AclGlobalState& aclGlobalState() {
    static AclGlobalState state;
    return state;
}

void acquireAcl() {
    auto& s = aclGlobalState();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (s.aclRefCount == 0) {
        ACL_CHECK(aclInit(nullptr));
    }
    ++s.aclRefCount;
}

void releaseAcl() noexcept {
    auto& s = aclGlobalState();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (s.aclRefCount <= 0) {
        return;
    }
    --s.aclRefCount;
    if (s.aclRefCount == 0) {
        (void)aclFinalize();
    }
}

void acquireDevice(int32_t deviceId) {
    auto& s = aclGlobalState();
    std::lock_guard<std::mutex> lock(s.mtx);
    ACL_CHECK(aclrtSetDevice(deviceId));
    ++s.deviceRefCounts[deviceId];
}

void releaseDevice(int32_t deviceId) noexcept {
    auto& s = aclGlobalState();
    std::lock_guard<std::mutex> lock(s.mtx);
    auto it = s.deviceRefCounts.find(deviceId);
    if (it == s.deviceRefCounts.end()) {
        return;
    }
    if (it->second > 0) {
        --(it->second);
    }
    if (it->second == 0) {
        (void)aclrtResetDevice(deviceId);
        s.deviceRefCounts.erase(it);
    }
}

size_t dtypeByteSize(aclDataType type, const char* tensorDesc) {
    switch (type) {
        case ACL_FLOAT:
            return sizeof(float);
        case ACL_FLOAT16:
            return sizeof(aclFloat16);
        default:
            throw std::runtime_error(
                std::string(tensorDesc) + " has unsupported AscendCL dtype: " +
                std::to_string(static_cast<int>(type)));
    }
}

size_t calcElementCount(const aclmdlIODims& dims, const char* tensorDesc) {
    if (dims.dimCount == 0 || dims.dimCount > ACL_MAX_DIM_CNT) {
        throw std::runtime_error(std::string(tensorDesc) +
                                 " has invalid dimCount: " +
                                 std::to_string(dims.dimCount));
    }
    size_t total = 1;
    for (size_t i = 0; i < dims.dimCount; ++i) {
        if (dims.dims[i] <= 0) {
            throw std::runtime_error(
                std::string(tensorDesc) + " has non-positive dim[" +
                std::to_string(i) + "]=" + std::to_string(dims.dims[i]) +
                " (dynamic shapes are not supported)");
        }
        const size_t dim = static_cast<size_t>(dims.dims[i]);
        if (total > std::numeric_limits<size_t>::max() / dim) {
            throw std::runtime_error(std::string(tensorDesc) +
                                     " element count overflow");
        }
        total *= dim;
    }
    return total;
}

void* allocAndAddBuffer(aclmdlDataset* ds, size_t bytes) {
    void* devPtr = nullptr;
    ACL_CHECK(aclrtMalloc(&devPtr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    aclDataBuffer* buf = aclCreateDataBuffer(devPtr, bytes);
    if (!buf) {
        (void)aclrtFree(devPtr);
        throw std::runtime_error("aclCreateDataBuffer returned nullptr");
    }

    aclError err = aclmdlAddDatasetBuffer(ds, buf);
    if (err != ACL_SUCCESS) {
        (void)aclDestroyDataBuffer(buf);
        (void)aclrtFree(devPtr);
        throw std::runtime_error("aclmdlAddDatasetBuffer failed, code=" +
                                 std::to_string(err));
    }
    return devPtr;
}

}  // namespace

struct InferBackend::Impl {
    int32_t deviceId = 0;
    aclrtContext ctx = nullptr;
    aclrtRunMode runMode = ACL_DEVICE;

    bool aclInited = false;
    bool deviceSet = false;
    bool modelLoaded = false;
    bool initialized = false;

    uint32_t modelId = 0;
    aclmdlDesc* desc = nullptr;
    aclmdlDataset* inDs = nullptr;
    aclmdlDataset* outDs = nullptr;

    void* inDevPtr = nullptr;
    size_t inDevBytes = 0;
    size_t inRawBytes = 0;
    size_t inElements = 0;
    size_t hostInBytes = 0;
    aclDataType inType = ACL_FLOAT;
    int inW = 0;
    int inH = 0;
    int inC = 0;
    std::vector<aclFloat16> inFp16Buf;

    std::vector<void*> outDevPtrs;
    std::vector<size_t> outDevBytes;
    std::vector<size_t> outRawBytes;
    std::vector<size_t> outElements;
    std::vector<aclDataType> outTypes;
    std::vector<std::vector<int64_t>> outShapes;
    std::vector<std::vector<aclFloat16>> outFp16Bufs;

    void init(const std::string& omPath, int32_t devId) {
        // 先释放旧模型与旧上下文，但尽量保留 aclInited/同设备句柄，避免重初始化提前触发 aclFinalize()。
        if (initialized || modelLoaded || ctx || desc || inDs || outDs) {
            releaseModelAndCtx();
        }
        if (deviceSet && deviceId != devId) {
            releaseDevice(deviceId);
            deviceSet = false;
        }

        try {
            // 1. 初始化运行时、设备与上下文
            if (!aclInited) {
                acquireAcl();
                aclInited = true;
            }

            if (!deviceSet) {
                acquireDevice(devId);
                deviceId = devId;
                deviceSet = true;
            }

            ACL_CHECK(aclrtCreateContext(&ctx, deviceId));
            ACL_CHECK(aclrtGetRunMode(&runMode));

            // 2. 加载 .om 模型并获取描述信息
            ACL_CHECK(aclmdlLoadFromFile(omPath.c_str(), &modelId));
            modelLoaded = true;

            desc = aclmdlCreateDesc();
            if (!desc) {
                throw std::runtime_error("aclmdlCreateDesc returned nullptr");
            }
            ACL_CHECK(aclmdlGetDesc(desc, modelId));

            // 3. 校验并预分配单输入缓冲（NCHW）
            const size_t numIn = aclmdlGetNumInputs(desc);
            if (numIn != 1) {
                throw std::runtime_error(
                    "Expected exactly 1 model input, got " +
                    std::to_string(numIn));
            }

            aclmdlIODims inDims{};
            ACL_CHECK(aclmdlGetInputDims(desc, 0, &inDims));
            if (inDims.dimCount != 4) {
                throw std::runtime_error(
                    "Expected 4D NCHW input tensor, got dimCount=" +
                    std::to_string(inDims.dimCount));
            }

            inElements = calcElementCount(inDims, "model input[0]");
            if (inDims.dims[1] > std::numeric_limits<int>::max() ||
                inDims.dims[2] > std::numeric_limits<int>::max() ||
                inDims.dims[3] > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Model input C/H/W exceeds int range");
            }
            inC = static_cast<int>(inDims.dims[1]);
            inH = static_cast<int>(inDims.dims[2]);
            inW = static_cast<int>(inDims.dims[3]);

            if (inElements >
                std::numeric_limits<size_t>::max() / sizeof(float)) {
                throw std::runtime_error("Host input byte size overflow");
            }
            hostInBytes = inElements * sizeof(float);

            inType = aclmdlGetInputDataType(desc, 0);
            const size_t inElemBytes = dtypeByteSize(inType, "model input[0]");
            inRawBytes = inElements * inElemBytes;
            inDevBytes = aclmdlGetInputSizeByIndex(desc, 0);
            if (inDevBytes < inRawBytes) {
                throw std::runtime_error(
                    "Model input device buffer size (" +
                    std::to_string(inDevBytes) +
                    ") is smaller than required tensor size (" +
                    std::to_string(inRawBytes) + ")");
            }

            inDs = aclmdlCreateDataset();
            if (!inDs) {
                throw std::runtime_error(
                    "aclmdlCreateDataset(inDs) returned nullptr");
            }
            inDevPtr = allocAndAddBuffer(inDs, inDevBytes);
            if (inDevBytes > inRawBytes) {
                ACL_CHECK(aclrtMemset(inDevPtr, inDevBytes, 0, inDevBytes));
            }
            if (inType == ACL_FLOAT16) {
                inFp16Buf.resize(inElements);
            }

            // 4. 校验并预分配多输出缓冲
            const size_t numOut = aclmdlGetNumOutputs(desc);
            if (numOut == 0) {
                throw std::runtime_error("Model has 0 outputs");
            }

            outDs = aclmdlCreateDataset();
            if (!outDs) {
                throw std::runtime_error(
                    "aclmdlCreateDataset(outDs) returned nullptr");
            }

            outDevPtrs.resize(numOut, nullptr);
            outDevBytes.resize(numOut, 0);
            outRawBytes.resize(numOut, 0);
            outElements.resize(numOut, 0);
            outTypes.resize(numOut, ACL_FLOAT);
            outShapes.resize(numOut);
            outFp16Bufs.resize(numOut);

            for (size_t i = 0; i < numOut; ++i) {
                const std::string tag =
                    "model output[" + std::to_string(i) + "]";

                aclmdlIODims outDims{};
                ACL_CHECK(aclmdlGetOutputDims(desc, i, &outDims));
                outElements[i] = calcElementCount(outDims, tag.c_str());
                outShapes[i].assign(outDims.dims,
                                    outDims.dims + outDims.dimCount);

                outTypes[i] = aclmdlGetOutputDataType(desc, i);
                const size_t outElemBytes =
                    dtypeByteSize(outTypes[i], tag.c_str());
                outRawBytes[i] = outElements[i] * outElemBytes;
                outDevBytes[i] = aclmdlGetOutputSizeByIndex(desc, i);
                if (outDevBytes[i] < outRawBytes[i]) {
                    throw std::runtime_error(
                        tag + " device buffer size (" +
                        std::to_string(outDevBytes[i]) +
                        ") is smaller than required tensor size (" +
                        std::to_string(outRawBytes[i]) + ")");
                }

                outDevPtrs[i] = allocAndAddBuffer(outDs, outDevBytes[i]);
                if (outTypes[i] == ACL_FLOAT16) {
                    outFp16Bufs[i].resize(outElements[i]);
                }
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

        ACL_CHECK(aclrtSetCurrentContext(ctx));

        const auto h2d = (runMode == ACL_HOST) ? ACL_MEMCPY_HOST_TO_DEVICE
                                               : ACL_MEMCPY_DEVICE_TO_DEVICE;
        const auto d2h = (runMode == ACL_HOST) ? ACL_MEMCPY_DEVICE_TO_HOST
                                               : ACL_MEMCPY_DEVICE_TO_DEVICE;

        // 1) 拷入输入（按输入 dtype 自动处理 FP32 / FP16）
        if (inType == ACL_FLOAT) {
            ACL_CHECK(
                aclrtMemcpy(inDevPtr, inDevBytes, inputHost, inRawBytes, h2d));
        } else {
            for (size_t k = 0; k < inElements; ++k) {
                inFp16Buf[k] = aclFloatToFloat16(inputHost[k]);
            }
            ACL_CHECK(aclrtMemcpy(
                inDevPtr, inDevBytes, inFp16Buf.data(), inRawBytes, h2d));
        }

        // 2) 同步执行 NPU 前向推理
        ACL_CHECK(aclmdlExecute(modelId, inDs, outDs));

        // 3) 拷出各输出特征图（按各输出 dtype 自动转回 FP32）
        const size_t numOut = outDevPtrs.size();
        hostOutputs.resize(numOut);
        for (size_t i = 0; i < numOut; ++i) {
            hostOutputs[i].resize(outElements[i]);
            if (outTypes[i] == ACL_FLOAT) {
                ACL_CHECK(aclrtMemcpy(hostOutputs[i].data(),
                                      outRawBytes[i],
                                      outDevPtrs[i],
                                      outRawBytes[i],
                                      d2h));
            } else {
                ACL_CHECK(aclrtMemcpy(outFp16Bufs[i].data(),
                                      outRawBytes[i],
                                      outDevPtrs[i],
                                      outRawBytes[i],
                                      d2h));
                for (size_t k = 0; k < outElements[i]; ++k) {
                    hostOutputs[i][k] = aclFloat16ToFloat(outFp16Bufs[i][k]);
                }
            }
        }
    }

    void releaseModelAndCtx() noexcept {
        if (ctx) {
            (void)aclrtSetCurrentContext(ctx);
        }

        auto destroyDs = [](aclmdlDataset*& ds) noexcept {
            if (!ds) {
                return;
            }
            const size_t n = aclmdlGetDatasetNumBuffers(ds);
            for (size_t i = 0; i < n; ++i) {
                aclDataBuffer* buf = aclmdlGetDatasetBuffer(ds, i);
                if (!buf) {
                    continue;
                }
                void* ptr = aclGetDataBufferAddr(buf);
                if (ptr) {
                    (void)aclrtFree(ptr);
                }
                (void)aclDestroyDataBuffer(buf);
            }
            (void)aclmdlDestroyDataset(ds);
            ds = nullptr;
        };

        destroyDs(inDs);
        destroyDs(outDs);

        if (modelLoaded) {
            (void)aclmdlUnload(modelId);
            modelLoaded = false;
            modelId = 0;
        }
        if (desc) {
            (void)aclmdlDestroyDesc(desc);
            desc = nullptr;
        }
        if (ctx) {
            (void)aclrtDestroyContext(ctx);
            ctx = nullptr;
        }

        inDevPtr = nullptr;
        inDevBytes = 0;
        inRawBytes = 0;
        inElements = 0;
        hostInBytes = 0;
        inType = ACL_FLOAT;
        inW = 0;
        inH = 0;
        inC = 0;
        inFp16Buf.clear();

        outDevPtrs.clear();
        outDevBytes.clear();
        outRawBytes.clear();
        outElements.clear();
        outTypes.clear();
        outShapes.clear();
        outFp16Bufs.clear();

        initialized = false;
    }

    void release() noexcept {
        releaseModelAndCtx();

        if (deviceSet) {
            releaseDevice(deviceId);
            deviceSet = false;
        }
        if (aclInited) {
            releaseAcl();
            aclInited = false;
        }
    }

    ~Impl() { release(); }
};

InferBackend::InferBackend() : Impl_(std::make_unique<Impl>()) {}
InferBackend::~InferBackend() = default;

void InferBackend::init(const std::string& modelPath, int deviceId) {
    Impl_->init(modelPath, static_cast<int32_t>(deviceId));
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
