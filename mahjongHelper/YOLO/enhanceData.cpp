#include"toml.hpp"
#include<opencv2/core.hpp>
#include<opencv2/imgproc.hpp>
#include<opencv2/imgcodecs.hpp>
#include<iostream>
#include<iomanip>
#include<string>
#include<utility>
#include<fstream>
#include<filesystem>
#include<algorithm>
#include<vector>
#include<csignal>
#include<cmath>
#include<numbers>
#include<random>

static volatile sig_atomic_t is_running=1;

void handler(int sig){
    (void)sig;
    is_running=0;
}

struct option{
    double rotate_range;
    bool ori;
    int n;
    int target_w,target_h;
    double resize_range;
};

void enhance(const toml::array* src,std::string tar,option opt){
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> resize(opt.resize_range,1.0f);
    std::uniform_real_distribution<double> rotate(-opt.rotate_range,opt.rotate_range);
    auto tar_path=std::filesystem::path(tar);
    if (!std::filesystem::exists(tar_path)){
        std::filesystem::create_directories(tar_path);
    }
    auto tar_pic_path=tar_path/"images";
    if (!std::filesystem::exists(tar_pic_path)){
        std::filesystem::create_directories(tar_pic_path);
    }
    auto tar_a_path=tar_path/"annotations";
    if (!std::filesystem::exists(tar_a_path)){
        std::filesystem::create_directories(tar_a_path);
    }
    for (const auto &item:*src){
        if (!is_running) break;
        const auto *path_pair=item.as_array();
        const auto image_dir=(*path_pair)[0].value<std::string>();
        const auto annotation_dir=(*path_pair)[1].value<std::string>();
        const auto image_path=std::filesystem::path(*image_dir);
        const auto annotation_path=std::filesystem::path(*annotation_dir);
        for (const auto &txt:std::filesystem::directory_iterator(annotation_path)){
            if (txt.path().filename().extension()==".txt"&&is_running){
                const std::string uuid=txt.path().filename().stem().string();
                const auto pic_path=std::filesystem::path(image_path/(uuid+".jpg"));
                if (std::filesystem::exists(pic_path)){
                    cv::Mat raw=cv::imread(pic_path.string());
                    if (raw.empty()) continue;
                    int w0=raw.cols,h0=raw.rows;
                    std::vector<cv::Point2f> center;
                    std::vector<std::pair<double,double> > l;
                    std::vector<int> cls;
                    std::vector<double> _s,_c;
                    double x1,y1,x2,y2,x3,y3,x4,y4;
                    int cls_;
                    std::ifstream ifs(txt.path());
                    while (ifs>>cls_>>x1>>y1>>x2>>y2>>x3>>y3>>x4>>y4){
                        center.push_back(cv::Point2f((x1+x2+x3+x4)/4,(y1+y2+y3+y4)/4));
                        double l1=std::max(std::sqrt(std::pow(x1-x2,2)*w0*w0+std::pow(y1-y2,2)*h0*h0),1e-5);
                        double l2=std::max(std::sqrt(std::pow(x2-x3,2)*w0*w0+std::pow(y2-y3,2)*h0*h0),1e-5);
                        if (l1>l2){
                            l.push_back(std::pair(l2,l1));
                            _s.push_back((y2-y3)*h0/l2);
                            _c.push_back((x2-x3)*w0/l2);
                        }
                        else{
                            l.push_back(std::pair(l1,l2));
                            _s.push_back((y1-y2)*h0/l1);
                            _c.push_back((x1-x2)*w0/l1);
                        }
                        cls.push_back(cls_);
                    }
                    ifs.close();
                    if (opt.ori){
                        double scale=std::min(opt.target_w/static_cast<double>(w0),opt.target_h/static_cast<double>(h0));
                        int n_w=std::min(static_cast<int>(std::round(w0*scale)),opt.target_w);
                        int n_h=std::min(static_cast<int>(std::round(h0*scale)),opt.target_h);
                        int interp=(n_w<w0&&n_h<h0)?cv::INTER_AREA:cv::INTER_LINEAR;
                        cv::Mat resized;
                        cv::resize(raw,resized,cv::Size(n_w,n_h),0,0,interp);
                        cv::Mat res;
                        cv::copyMakeBorder(resized,res,0,opt.target_h-n_h,0,opt.target_w-n_w,cv::BORDER_CONSTANT,cv::Scalar(0,0,0));
                        cv::imwrite((tar_pic_path/(uuid+".jpg")).string(),res);
                        std::ofstream ofs(tar_a_path/(uuid+".txt"),std::ios::trunc);
                        for (int k=0;k<l.size();k++){
                            ofs<<cls[k]<<" "<<std::fixed<<std::setprecision(8)<<center[k].x*n_w/opt.target_w<<" "<<center[k].y*n_h/opt.target_h<<" "<<l[k].first*scale/opt.target_w<<" "<<l[k].second*scale/opt.target_h<<" "<<2*_s[k]*_c[k]<<" "<<2*_c[k]*_c[k]-1<<std::endl;
                        }
                    }
                    for (int j=0;j<opt.n;j++){
                        double scale_s=resize(gen),angle=rotate(gen);
                        double s=std::sin(angle),c=std::cos(angle);
                        double scale=std::min(opt.target_w/static_cast<double>(w0),opt.target_h/static_cast<double>(h0));
                        int n_w=std::min(static_cast<int>(std::round(w0*scale_s*scale)),opt.target_w);
                        int n_h=std::min(static_cast<int>(std::round(h0*scale_s*scale)),opt.target_h);
                        int interp=(n_w<w0&&n_h<h0)?cv::INTER_AREA:cv::INTER_LINEAR;
                        cv::Mat resized;
                        cv::resize(raw,resized,cv::Size(n_w,n_h),0,0,interp);
                        cv::Mat rotated;
                        double r_w=n_w*std::abs(c)+n_h*std::abs(s);
                        double r_h=n_w*std::abs(s)+n_h*std::abs(c);
                        double scale_r=std::min(n_w/r_w,n_h/r_h);
                        cv::Mat M=cv::getRotationMatrix2D(cv::Point2f(n_w/2.0,n_h/2.0),angle/std::numbers::pi*180,scale_r);
                        cv::warpAffine(resized,rotated,M,cv::Size(n_w,n_h),cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar(0,0,0));
                        std::vector<cv::Point2f> center_n(center.size()),center_r;
                        if (!center_n.empty()){
                            std::transform(center.begin(),center.end(),center_n.begin(),[n_w,n_h](cv::Point2f p){
                                        return cv::Point2f(p.x*n_w,p.y*n_h);
                                    });
                            cv::transform(center_n,center_r,M);
                        }
                        std::string id=uuid+std::to_string(j);
                        cv::Mat res;
                        cv::copyMakeBorder(rotated,res,0,opt.target_h-n_h,0,opt.target_w-n_w,cv::BORDER_CONSTANT,cv::Scalar(0,0,0));
                        std::vector<std::pair<double,double> > l_(l.size());
                        double scale_w=scale_s*scale*scale_r/opt.target_w;
                        double scale_h=scale_s*scale*scale_r/opt.target_h;
                        std::vector<double> s_(l.size()),c_(l.size());
                        for (int k=0;k<l.size();k++){
                            l_[k]=std::pair(l[k].first*scale_w,l[k].second*scale_h);
                            s_[k]=_s[k]*c-s*_c[k];
                            c_[k]=_c[k]*c+s*_s[k];
                            center_r[k].x/=opt.target_w;
                            center_r[k].y/=opt.target_h;
                        }
                        std::ofstream ofs(tar_a_path/(id+".txt"),std::ios::trunc);
                        for (int k=0;k<l.size();k++){
                            ofs<<cls[k]<<std::fixed<<std::setprecision(8)<<" "<<center_r[k].x<<" "<<center_r[k].y<<" "<<l_[k].first<<" "<<l_[k].second<<" "<<2*s_[k]*c_[k]<<" "<<2*c_[k]*c_[k]-1<<std::endl;
                        }
                        cv::imwrite((tar_pic_path/(id+".jpg")).string(),res);
                    }
                }
            }
        }
    }
}
int main(int argc,char **argv){
    std::signal(SIGINT,handler);
    if (argc<2){
        std::cout<<"Too few argument."<<std::endl;
        return -1;
    }
    auto config=toml::parse_file(argv[1]);
    
    const auto* ori_path=config["enhance_data"]["source_path"].as_array();
    const std::string tar_path=config["enhance_data"]["target_path"].value_or("/path/to/target/");
    option opt;
    opt.rotate_range=config["enhance_data"]["angle_range"].value_or(std::numbers::pi);
    opt.target_w=config["enhance_data"]["target_width"].value_or(1024);
    opt.target_h=config["enhance_data"]["target_height"].value_or(1024);
    opt.resize_range=config["enhance_data"]["resize_min"].value_or(0.0f);
    opt.n=config["enhance_data"]["enhance_times"].value_or(0);
    opt.ori=config["enhance_data"]["keep_origin"].value_or(true);

    enhance(ori_path,tar_path,opt);
    return 0;
}
