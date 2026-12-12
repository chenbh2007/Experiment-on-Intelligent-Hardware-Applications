#ifndef MJ_INFERBACKEND
#define MJ_INFERBACKEND

#include<cstddef>
#include<cstdint>
#include<memory>
#include<string>
#include<vector>
namespace infer{
class InferBackend{
    public:
        InferBackend();
        ~InferBackend();
        InferBackend(const InferBackend&)=delete;
        InferBackend& operator=(const InferBackend&)=delete;
        void init(const std::string& modelPath,int deviceId=0);
        int inputWidth() const;
        int inputHeight() const;
        int inputChannels() const;
        size_t inputBytes() const;
        const std::vector<std::vector<int64_t> >& outputShapes() const;
        void infer(const float* inputHost,size_t inputByteCount,std::vector<std::vector<float>>& hostOutputs);
    private:
        struct Impl;
        std::unique_ptr<Impl> Impl_;
};

}
#endif
