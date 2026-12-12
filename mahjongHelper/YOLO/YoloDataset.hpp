#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace yolo{
using Sample=torch::data::Example<torch::Tensor,std::vector<torch::Tensor> >;

class YoloDataset:public torch::data::datasets::Dataset<YoloDataset,Sample>{
    private:
    std::vector<std::string> pic_paths;
    std::vector<std::vector<int64_t> > labels;
    std::vector<std::vector<std::vector<float> > > bboxes;
    int width,height,channel;
    public:
    YoloDataset()=default;
    explicit YoloDataset(std::string annotations_dir,std::string data_dir,int w=512,int h=512,bool pre_train=false,int in_channel=3);
    torch::data::Example<torch::Tensor,std::vector<torch::Tensor> > get(size_t index) override;
    torch::optional<size_t> size()const override;
};
}
