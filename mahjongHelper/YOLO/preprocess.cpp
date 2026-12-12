#include"preprocess.hpp"
#include<opencv2/imgproc.hpp>
#include<yaml-cpp/yaml.h>
#include<algorithm>
#include<cmath>
#include<cassert>

namespace yolo{
std::map<std::string,int64_t> gesture_classes;
std::map<int64_t,std::string> gesture_classes_dict;
double resize(const cv::Mat &src,cv::Mat &res,int target_w,int target_h){
    cv::Mat resized;
    int w0=src.cols;
    int h0=src.rows;
    double scale = std::min(static_cast<double>(target_w) / w0,
                     static_cast<double>(target_h) / h0);
    int new_w=std::min(target_w,static_cast<int>(std::round(scale*w0)));
    int new_h=std::min(target_h,static_cast<int>(std::round(scale*h0)));
    int interp=(scale<1.0)? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::resize(src,resized,cv::Size(new_w,new_h),0,0,interp);
    int bottom=target_h-new_h;
    int right=target_w-new_w;
    cv::copyMakeBorder(resized,res,0,bottom,0,right,cv::BORDER_CONSTANT,cv::Scalar(0,0,0));
    return scale;
}

int initGestureMap(const std::string &yamlpath){
    auto config=YAML::LoadFile(yamlpath);
    auto names=config["names"];
    gesture_classes.clear();
    gesture_classes_dict.clear();
    if (names.IsSequence()){
        for (size_t i=0;i<names.size();++i){
            std::string name_=names[i].as<std::string>();
            gesture_classes.emplace(name_,i);
            gesture_classes_dict.emplace(i,name_);
        }
        return 0;
    }
    else if (names.IsMap()){
        for (const auto &name:names){
            int64_t idx=name.first.as<int64_t>();
            std::string name_=name.second.as<std::string>();
            gesture_classes.emplace(name_,idx);
            gesture_classes_dict.emplace(idx,name_);
        }
        return 0;
    }
    return -1;
}

double preprocessFlow(const cv::Mat &raw,std::vector<cv::Mat> &res,int target_w,int target_h){
    cv::Mat resized;
    double scale=resize(raw,resized,target_w,target_h);
    std::vector<cv::Mat> raw_channels;
    cv::split(resized,raw_channels);
    cv::cvtColor(resized,resized,cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> cvt_channels;
    cv::split(resized,cvt_channels);
    assert(res.size()==6&&"Tensor's shape mismatch the in channels.");
    const double scales[6]={1.0/180.0,1.0/255.0,1.0/255.0,1.0/255.0,1.0/255.0,1.0/255.0};
    for (int c=0;c<3;++c){
        cvt_channels[c].convertTo(res[c],CV_32F,scales[c]);
    }
    for (int c=3;c<6;++c){
        raw_channels[c-3].convertTo(res[c],CV_32F,scales[c]);
    }
    return scale;
}
double preprocessFlow(const cv::Mat &raw,float *res,int target_w,int target_h){
    std::vector<cv::Mat> dst;
    int planesize=target_w*target_h;
    for (int c=0;c<6;++c){
        dst.push_back(cv::Mat(target_h,target_w,CV_32FC1,res+c*planesize));
    }
    return preprocessFlow(raw,dst,target_w,target_h);
}
}
