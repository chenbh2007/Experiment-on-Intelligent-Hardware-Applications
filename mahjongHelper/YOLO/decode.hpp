#ifndef YOLO_DECODE
#define YOLO_DECODE
#include<vector>
#include<opencv2/core.hpp>
#include<cstddef>

namespace yolo{
    struct obb{
        cv::RotatedRect box;
        float conf;
        int label;
    };
    std::vector<obb> get_boxes(const std::vector<std::vector<float> > &loc_pic,const std::vector<std::vector<float> > &cls_pic,const std::vector<int> &step,float conf_threshold,const std::vector<size_t> &p_w,const std::vector<size_t> &p_h,int num_class,bool enable_obb=false);
    std::vector<size_t> nms(const std::vector<obb> &boxes,float box_threshold);
}

#endif
