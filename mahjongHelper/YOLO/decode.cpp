#include "decode.hpp"
#include <cassert>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <numbers>
#include <algorithm>

namespace yolo{
    float sigmoid(float x){
        return 1/(1+std::exp(-x));
    }
    float softplus(float x){
        return x>20.0f? x:std::log1p(std::exp(x));
    }
    std::vector<obb> get_boxes(const std::vector<std::vector<float>> &loc_pic,const std::vector<std::vector<float>> &cls_pic,const std::vector<int> &step,float conf_threshold,const std::vector<size_t> &p_w,const std::vector<size_t> &p_h,int num_class,bool enable_obb){
        std::vector<obb> result;
        float thresh=conf_threshold*conf_threshold;
        for (size_t i=0;i<loc_pic.size();++i){
            size_t w=p_w[i],h=p_h[i];
            size_t area=w*h;
            assert(loc_pic[i].size()==w*h*7&&"location pictures' size must be width*height*5.");
            assert(cls_pic[i].size()==w*h*num_class&&"class pictures' size must be width*height*classes.");
            float conf;
            int label;
            for (size_t j=0;j<w*h;j++){
                size_t offset=j*num_class;
                conf=cls_pic[i][offset];
                label=0;
                for (int cls=1;cls<num_class;++cls){
                    if (cls_pic[i][offset+cls]>conf){
                        conf=cls_pic[i][offset+cls];
                        label=cls;
                    }
                }
                conf=sigmoid(conf);
                conf*=sigmoid(loc_pic[i][j]);
                if (conf<thresh) continue;
                float l=softplus(loc_pic[i][j+area]),
                      r=softplus(loc_pic[i][j+2*area]),
                      t=softplus(loc_pic[i][j+3*area]),
                      b=softplus(loc_pic[i][j+4*area]);
                float cx,cy,bw,bh,du,dv;
                bw=l+r;
                bh=t+b;
                du=(l-r)/2;
                dv=(t-b)/2;
                size_t x=j%w,y=j/w;
                float theta;
                if (enable_obb){
                    theta=std::atan2(loc_pic[i][j+5*area],loc_pic[i][j+6*area])/2;
                    cx=x-du*std::cos(theta)+dv*std::sin(theta);
                    cy=y-du*std::sin(theta)-dv*std::cos(theta);
                }
                else{
                    cx=x-du;
                    cy=y-dv;
                }
                obb tmp;
                tmp.box=cv::RotatedRect(cv::Point2f(cx*step[i],cy*step[i]),cv::Size2f(bw*step[i],bh*step[i]),theta/std::numbers::pi*180);
                tmp.conf=conf;
                tmp.label=label;
                result.push_back(tmp);
            }
        }
        return result;
    }
    std::vector<size_t> nms(const std::vector<obb> &boxes,float box_threshold){
        int n=boxes.size();
        std::vector<float> radius(n);
        std::vector<float> area(n);
        std::vector<size_t> idx(n);
        for (size_t i=0;i<n;i++){
            idx[i]=i;
            area[i]=boxes[i].box.size.area();
            radius[i]=std::sqrt(boxes[i].box.size.width*boxes[i].box.size.width+boxes[i].box.size.height*boxes[i].box.size.height)/2;
        }
        std::vector<bool> suppressed(n);
        std::sort(idx.begin(),idx.end(),[&](size_t a,size_t b){
                    return boxes[a].conf>boxes[b].conf;
                });
        std::vector<size_t> kept_idx;
        for (size_t i=0;i<n;i++){
            size_t id1=idx[i];
            if (suppressed[id1]) continue;
            kept_idx.push_back(id1);
            for (size_t j=i+1;j<n;j++){
                size_t id2=idx[j];
                if (suppressed[id2]) continue;
                float dx=boxes[id1].box.center.x-boxes[id2].box.center.x;
                float dy=boxes[id1].box.center.y-boxes[id2].box.center.y;
                if (std::sqrt(dx*dx+dy*dy)>radius[id1]+radius[id2]) continue;
                std::vector<cv::Point2f> inter;
                int type=cv::rotatedRectangleIntersection(boxes[id1].box,boxes[id2].box,inter);
                if (type==cv::INTERSECT_NONE) continue;
                float I_area=cv::contourArea(inter);
                float IoU=I_area/(area[id1]+area[id2]-I_area);
                if (IoU>box_threshold) suppressed[id2]=true;
            }
        }
        return kept_idx;
    }
}
