#include "YoloDataset.hpp"

#include <opencv2/opencv.hpp>
#include <cjson/cJSON.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace yolo{
std::map<std::string,int64_t> gesture_classes={{"1m",0},
                                                {"1p",1},
                                                {"1s",2},
                                                {"2m",3},
                                                {"2p",4},
                                                {"2s",5},
                                                {"3m",6},
                                                {"3p",7},
                                                {"3s",8},
                                                {"4m",9},
                                                {"4p",10},
                                                {"4s",11},
                                                {"5m",12},
                                                {"5p",13},
                                                {"5s",14},
                                                {"6m",15},
                                                {"6p",16},
                                                {"6s",17},
                                                {"7m",18},
                                                {"7p",19},
                                                {"7s",20},
                                                {"8m",21},
                                                {"8p",22},
                                                {"8s",23},
                                                {"9m",24},
                                                {"9p",25},
                                                {"9s",26},
                                                {"chun",27},
                                                {"east",28},
                                                {"haku",29},
                                                {"hatsu",30},
                                                {"north",31},
                                                {"south",32},
                                                {"west",33},
                                                {"tile_back",34}
};
std::vector<std::string> gesture_classes_dict={"1m",
                                                "1p",
                                                "1s",
                                                "2m",
                                                "2p",
                                                "2s",
                                                "3m",
                                                "3p",
                                                "3s",
                                                "4m",
                                                "4p",
                                                "4s",
                                                "5m",
                                                "5p",
                                                "5s",
                                                "6m",
                                                "6p",
                                                "6s",
                                                "7m",
                                                "7p",
                                                "7s",
                                                "8m",
                                                "8p",
                                                "8s",
                                                "9m",
                                                "9p",
                                                "9s",
                                                "chun",
                                                "east",
                                                "haku",
                                                "hatsu",
                                                "north",
                                                "south",
                                                "west",
                                                "tile_back"};

double resize(cv::Mat &src,cv::Mat &res,int target_w,int target_h){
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
    cv::copyMakeBorder(resized,res,0,bottom,0,right,cv::BORDER_REPLICATE);
    return scale;
}


YoloDataset::YoloDataset(std::string annotations_dir,std::string data_dir,int w,int h):width(w),height(h){
    for (const auto &annotations:std::filesystem::directory_iterator(annotations_dir)){
        if (annotations.path().extension()==".txt"){
            std::string uuid=annotations.path().filename().stem().string();
            auto pic_path=std::filesystem::path(data_dir)/(uuid+".jpg");
            if (!std::filesystem::exists(pic_path)) continue;
            pic_paths.push_back(pic_path.string());
            std::ifstream ifs(annotations.path());
            std::vector<std::vector<float> > boxes;
            std::vector<int64_t> clss;
            float cx,cy,w,h,s,c;
            int cls;
            while (ifs>>cls>>cx>>cy>>w>>h>>s>>c){
                boxes.push_back({cx,cy,w,h,s,c});
                clss.push_back(cls);
            }
            labels.push_back(clss);
            bboxes.push_back(boxes);
        }
    }
}

torch::data::Example<torch::Tensor,std::vector<torch::Tensor> > YoloDataset::get(size_t index){
    const int64_t w=width,h=height;
    cv::Mat raw=cv::imread(pic_paths[index],cv::IMREAD_COLOR);
    TORCH_CHECK(!raw.empty(), "Failed to read image: ", pic_paths[index]);
    cv::Mat resized;
    int w0=raw.cols;
    int h0=raw.rows;
    double scale=resize(raw,resized,w,h);
    cv::cvtColor(resized,resized,cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> raw_channels;
    torch::Tensor input=torch::empty({3,h,w},torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
    float *data=input.data_ptr<float>();
    int64_t planesize=w*h;
    cv::split(resized,raw_channels);
    const double scales[]={1.0/180.0,1.0/255.0,1.0/255.0};
    for (int c=0;c<3;++c){
        cv::Mat dst(static_cast<int>(h),static_cast<int>(w),CV_32FC1,data+c*planesize);
        raw_channels[c].convertTo(dst,CV_32F,scales[c]);
    }
    std::vector<torch::Tensor> target;        
    int64_t num_class=gesture_classes.size();
    int64_t *mask=(int64_t *)malloc(h/8*w/8*sizeof(int64_t));
    std::memset(mask,0,h/8*w/8*sizeof(int64_t));
    for (int s=8;s<=32;s*=2){
        torch::Tensor locatepic=torch::zeros({7,h/s,w/s},torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU)),
            predictpic=torch::zeros({num_class,h/s,w/s},torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
        auto locate=locatepic.accessor<float,3>();
        auto predict=predictpic.accessor<float,3>();
        for (int j=0;j<bboxes[index].size();j++){
            double xc=((double)w0*bboxes[index][j][0]*scale/(double)s);
            double yc=((double)h0*bboxes[index][j][1]*scale/(double)s);
            double n_w=std::max((double)w0*bboxes[index][j][2]*scale/(double)s,1e-5);
            double n_h=std::max((double)h0*bboxes[index][j][3]*scale/(double)s,1e-5);
            double s_2=bboxes[index][j][4];
            double c_2=bboxes[index][j][5];
            double theta=0.5*std::atan2(s_2,c_2);
            float ct=std::cos(theta),st=std::sin(theta);
            for (int y=(int)(yc-1.5);y<yc+1.5;y++){
                for (int x=(int)(xc-1.5);x<xc+1.5;x++){
                    if (x>=0&&x<w/s&&y>=0&&y<h/s){
                        float dx=x-xc,dy=y-yc;
                        float l=dx*ct+dy*st+n_w/2,r=n_w-l;
                        float t=-dx*st+dy*ct+n_h/2,b=n_h-t;
                        if (l<0||r<0||t<0||b<0) continue;
                        float ctr=std::sqrt((float)MIN(l,r)/(float)MAX(l,r)*(float)MIN(t,b)/(float)MAX(t,b));
                        if (ctr<locate[0][y][x]){
                            continue;
                        }
                        locate[0][y][x]=ctr;
                        locate[1][y][x]=l;
                        locate[2][y][x]=r;
                        locate[3][y][x]=t;
                        locate[4][y][x]=b;
                        locate[5][y][x]=s_2;
                        locate[6][y][x]=c_2;
                        predict[mask[w/s*y+x]][y][x]=0;
                        predict[labels[index][j]][y][x]=1;
                        mask[w/s*y+x]=labels[index][j];
                    }
                }
            }
        }  
        target.push_back(locatepic);
        target.push_back(predictpic);
    }
    free(mask);
    return {input,target};
}

torch::optional<size_t> YoloDataset::size()const{
    return pic_paths.size();
}
}
