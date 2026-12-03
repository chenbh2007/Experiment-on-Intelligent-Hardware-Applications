#ifndef YOLO_PREPROCESS
#define YOLO_PREPROCESS
#include<opencv2/core.hpp>
#include<map>
#include<string>
#include<cstdint>
#include<vector>

namespace yolo{
    extern std::map<std::string,int64_t> gesture_classes;
    extern std::map<int64_t,std::string> gesture_classes_dict;

    int initGestureMap(const std::string &yamlpath);
 
    double resize(const cv::Mat &src,cv::Mat &dst,int target_width,int target_height);
    double preprocessFlow(const cv::Mat &raw,std::vector<cv::Mat> &res,int target_width,int target_height);
    double preprocessFlow(const cv::Mat &raw,float *res,int target_width,int target_height);
}
#endif
