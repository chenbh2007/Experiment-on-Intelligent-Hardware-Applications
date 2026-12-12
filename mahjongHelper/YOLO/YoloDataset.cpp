#include "YoloDataset.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <opencv2/imgcodecs.hpp>
#include "preprocess.hpp"

namespace yolo{

YoloDataset::YoloDataset(std::string annotations_dir,std::string data_dir,int w,int h,bool pre_train,int in_channel):width(w),height(h),channel(in_channel){
    for (const auto &annotations:std::filesystem::directory_iterator(annotations_dir)){
        if (annotations.path().extension()==".txt"){
            std::string uuid=annotations.path().filename().stem().string();
            auto pic_path=std::filesystem::path(data_dir)/(uuid+".jpg");
            if (!std::filesystem::exists(pic_path)) continue;
            pic_paths.push_back(pic_path.string());
            std::ifstream ifs(annotations.path());
            std::vector<std::vector<float> > boxes;
            std::vector<int64_t> clss;
            float cx,cy,w,h,s=0.0f,c=1.0f;
            int cls;
            if (!pre_train){
                while (ifs>>cls>>cx>>cy>>w>>h>>s>>c){
                    boxes.push_back({cx,cy,w,h,s,c});
                    clss.push_back(cls);
                }
            }
            else{
                while (ifs>>cls>>cx>>cy>>w>>h){
                    boxes.push_back({cx,cy,w,h,s,c});
                    clss.push_back(cls);
                }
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
    int w0=raw.cols;
    int h0=raw.rows;
    TORCH_CHECK(channel > 0, "Invalid input channels: ", channel);
    torch::Tensor input=torch::empty({channel,h,w},torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
    float *data=input.data_ptr<float>();
    int64_t planesize=w*h;
    std::vector<cv::Mat> dst;
    dst.reserve(static_cast<size_t>(channel));
    for (int c=0;c<channel;++c){
        dst.emplace_back(static_cast<int>(h),static_cast<int>(w),CV_32FC1,data+c*planesize);
    }
    double scale=preprocessFlow(raw,dst,w,h);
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
