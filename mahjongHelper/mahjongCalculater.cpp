#include "YOLO/preprocess.hpp"
#include "YOLO/decode.hpp"
#include <acl/acl.h>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdlib>
#include <csignal>
#include <string>
#include <cmath>

#define ACL_CHECK(call) do {                                              \
    aclError _e = (call);                                                 \
    if (_e != ACL_SUCCESS)                                                \
        throw std::runtime_error(std::string(#call) + " failed, code="    \
                                 + std::to_string(_e));                   \
} while (0)

static volatile sig_atomic_t is_running=1;

void handler(int sig){
    (void)sig;
    is_running=0;
}

struct OmRunner {
    int32_t deviceId = 0;
    aclrtContext ctx = nullptr;
    aclrtRunMode runMode = ACL_DEVICE;

    uint32_t modelId = 0;
    aclmdlDesc* desc = nullptr;
    aclmdlDataset* inDs = nullptr;
    aclmdlDataset* outDs = nullptr;

    void* inDevPtr = nullptr;
    size_t inBytes = 0;

    std::vector<void*> outDevPtrs;
    std::vector<size_t> outBytes;
    std::vector<aclmdlIODims> outDims;
    std::vector<aclDataType> outTypes;

    void init(const std::string& omPath, int32_t devId = 0) {
        deviceId = devId;
        // 1. 初始化运行时
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(deviceId));
        ACL_CHECK(aclrtCreateContext(&ctx, deviceId));
        ACL_CHECK(aclrtGetRunMode(&runMode));

        // 2. 加载 .om 模型并获取描述信息
        ACL_CHECK(aclmdlLoadFromFile(omPath.c_str(), &modelId));
        desc = aclmdlCreateDesc();
        ACL_CHECK(aclmdlGetDesc(desc, modelId));

        // 3. 预分配输入缓冲（单输入 images）
        inDs = aclmdlCreateDataset();
        inBytes = aclmdlGetInputSizeByIndex(desc, 0);
        ACL_CHECK(aclrtMalloc(&inDevPtr, inBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        aclDataBuffer* inBuf = aclCreateDataBuffer(inDevPtr, inBytes);
        ACL_CHECK(aclmdlAddDatasetBuffer(inDs, inBuf));

        // 4. 预分配多输出缓冲（例如 YOLO 的 6 个输出）
        size_t numOut = aclmdlGetNumOutputs(desc);
        outDs = aclmdlCreateDataset();
        outDevPtrs.resize(numOut);
        outBytes.resize(numOut);
        outDims.resize(numOut);
        outTypes.resize(numOut);

        for (size_t i = 0; i < numOut; ++i) {
            outBytes[i] = aclmdlGetOutputSizeByIndex(desc, i);
            ACL_CHECK(aclmdlGetOutputDims(desc, i, &outDims[i]));
            outTypes[i] = aclmdlGetOutputDataType(desc, i); // ACL_FLOAT=0, ACL_FLOAT16=1

            ACL_CHECK(aclrtMalloc(&outDevPtrs[i], outBytes[i], ACL_MEM_MALLOC_HUGE_FIRST));
            aclDataBuffer* outBuf = aclCreateDataBuffer(outDevPtrs[i], outBytes[i]);
            ACL_CHECK(aclmdlAddDatasetBuffer(outDs, outBuf));
        }
    }

    // 执行单帧推理：inputHost 为预处理好的 NCHW float32 数据，结果写入 hostOutputs
    void infer(const float* inputHost, size_t inputByteCount,
               std::vector<std::vector<float>>& hostOutputs) {
        if (inputByteCount != inBytes) {
            throw std::runtime_error("Input byte size mismatch with .om!");
        }
        auto h2d = (runMode == ACL_HOST) ? ACL_MEMCPY_HOST_TO_DEVICE
                                         : ACL_MEMCPY_DEVICE_TO_DEVICE;
        auto d2h = (runMode == ACL_HOST) ? ACL_MEMCPY_DEVICE_TO_HOST
                                         : ACL_MEMCPY_DEVICE_TO_DEVICE;

        // 1) 拷入输入
        ACL_CHECK(aclrtMemcpy(inDevPtr, inBytes, inputHost, inBytes, h2d));
        // 2) 同步执行 NPU 前向传播
        ACL_CHECK(aclmdlExecute(modelId, inDs, outDs));
        // 3) 拷出各输出特征图（若为 ACL_DEVICE 且不做复用，甚至可直接读 outDevPtrs[i]）
        hostOutputs.resize(outDevPtrs.size());
        for (size_t i = 0; i < outDevPtrs.size(); ++i) {
            hostOutputs[i].resize(outBytes[i] / sizeof(float));
            ACL_CHECK(aclrtMemcpy(hostOutputs[i].data(), outBytes[i],
                                  outDevPtrs[i], outBytes[i], d2h));
        }
    }

    void release() {
        auto destroyDs = [](aclmdlDataset*& ds) {
            if (!ds) return;
            for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(ds); ++i) {
                aclDataBuffer* buf = aclmdlGetDatasetBuffer(ds, i);
                void* ptr = aclGetDataBufferAddr(buf);
                if (ptr) aclrtFree(ptr);
                aclDestroyDataBuffer(buf);
            }
            aclmdlDestroyDataset(ds);
            ds = nullptr;
        };
        destroyDs(inDs);
        destroyDs(outDs);
        if (modelId) { aclmdlUnload(modelId); modelId = 0; }
        if (desc)    { aclmdlDestroyDesc(desc); desc = nullptr; }
        if (ctx)     { aclrtDestroyContext(ctx); ctx = nullptr; }
        aclrtResetDevice(deviceId);
        aclFinalize();
    }
};
constexpr const char* camera="/dev/video0";
int main(int argc,char **argv){
    std::signal(SIGINT,handler);
    if (argc<3){
        std::cout<<"Too few argument."<<std::endl;
        return -1;
    }
    OmRunner om_handler;
    om_handler.init(argv[1]);
    if (yolo::initGestureMap(argv[2])<0){
        std::cout<<"Failed to parse data.yml."<<std::endl;
        return -1;
    }
    cv::VideoCapture vstream;
    if (argc==4) vstream.open(argv[3]);
    else vstream.open(camera);
    if (!vstream.isOpened()){
        std::cout<<"Cannot open the camera."<<std::endl;
        return -1;
    }
    aclmdlIODims inDims{};
    ACL_CHECK(aclmdlGetInputDims(om_handler.desc,0,&inDims));
    int w=static_cast<int>(inDims.dims[3]);
    int h=static_cast<int>(inDims.dims[2]);
    float *data=(float*)malloc(w*h*3*sizeof(float));
    std::vector<size_t> p_w,p_h;
    std::vector<int> step;
    int num_class=yolo::gesture_classes_dict.size();
    int numOut=om_handler.outDims.size();
    for (int i=0;i<numOut/2;i++){
        p_h.push_back(om_handler.outDims[2*i].dims[2]);
        p_w.push_back(om_handler.outDims[2*i].dims[3]);
        step.push_back(w/om_handler.outDims[2*i].dims[3]);
        if (om_handler.outDims[2*i+1].dims[1]!=num_class){
            std::cout<<"model struct mismatch the data.yml."<<std::endl;
            free(data);
            om_handler.release();
            vstream.release();
            return -1;
        }
    }
    cv::namedWindow("result",cv::WINDOW_AUTOSIZE);
    while (is_running){
        cv::Mat raw;
        vstream>>raw;
        if (raw.empty()) continue;
        double scale=yolo::preprocessFlow(raw,data,w,h);
        std::vector<std::vector<float> >outputs;
        int inbytes=w*h*3*sizeof(float);
        om_handler.infer(data,inbytes,outputs);
        std::vector<std::vector<float>> loc_pic,cls_pic;
        for (int i=0;i<numOut/2;++i){
            loc_pic.push_back(std::move(outputs[2*i]));
            cls_pic.push_back(std::move(outputs[2*i+1]));
        }
        std::vector<yolo::obb> boxes=yolo::get_boxes(loc_pic,cls_pic,step,0.5f,p_w,p_h,num_class);
        std::vector<size_t> idx=yolo::nms(boxes,0.5f);
        for (int i=0;i<idx.size();i++){
            size_t id=idx[i];
            cv::Rect bbox=boxes[id].box.boundingRect();
            float conf=std::sqrt(boxes[id].conf);
            int64_t label=boxes[id].label;
            bbox.x/=scale;
            bbox.y/=scale;
            bbox.width/=scale;
            bbox.height/=scale;
            cv::rectangle(raw,bbox,cv::Scalar(0,255*conf,255*(1-conf)));
            cv::Point2f center=boxes[id].box.center;
            cv::putText(raw,yolo::gesture_classes_dict.at(label),cv::Point(static_cast<int>(center.x/scale),static_cast<int>(center.y/scale)),cv::FONT_HERSHEY_PLAIN,0.8,cv::Scalar(255,0,0));
        }
        cv::imshow("result",raw);
        if (cv::waitKey(10)==27) break;
    }
    free(data);
    om_handler.release();
    cv::destroyAllWindows();
    vstream.release();
    return 0;
}
