#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace yolo{
using Sample=torch::data::Example<torch::Tensor,std::vector<torch::Tensor> >;

extern std::map<std::string,int64_t> gesture_classes;
extern std::map<int64_t,std::string> gesture_classes_dict;

double resize(cv::Mat& src,cv::Mat& res,int target_w,int target_h);

int initGestureMap(const std::string &yamlpath);

class YoloDataset:public torch::data::datasets::Dataset<YoloDataset,Sample>{
    private:
    std::vector<std::string> pic_paths;
    std::vector<std::vector<int64_t> > labels;
    std::vector<std::vector<std::vector<float> > > bboxes;
    int width,height;
    public:
    YoloDataset()=default;
    explicit YoloDataset(std::string annotations_dir,std::string data_dir,int w=512,int h=512,bool pre_train=false);
    torch::data::Example<torch::Tensor,std::vector<torch::Tensor> > get(size_t index) override;
    torch::optional<size_t> size()const override;
};
}
