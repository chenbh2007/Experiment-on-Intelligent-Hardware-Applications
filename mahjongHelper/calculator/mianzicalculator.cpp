#include "calculator.hpp"
#include <cstring>
#include <cstdlib>
namespace agariCalculator{
    bool hais2mianzi(const std::vector<hai> &hais,const std::vector<fuuro> &fuuros,std::vector<decodedhais> &result){
        if (fuuros.size()>4||hais.size()+fuuros.size()*3!=14) return false;
        uint8_t mask[34];
        std::memset(mask,0,sizeof(mask));
        for (size_t i=0;i<hais.size();++i){
            if (!is_valid_hai(hais[i])) return false;
            const int idx=hai_to_index(hais[i]);
            if (mask[idx]==4) return false;
            mask[idx]++;
        }
        // 副露牌面与合计张数校验；独立于驱动搜索的 mask，避免副露牌被拿去拼面子
        uint8_t total[34];
        std::memcpy(total,mask,sizeof(mask));
        for (const auto& f:fuuros){
            if (!is_valid_fuuro_sig(f.sig)||!is_valid_hai(f.start_hai)) return false;
            if (f.sig==fuuro_sig::chi){
                if (f.start_hai.haiClass>=3||f.start_hai.num>6) return false;
                for (uint8_t d=0;d<3;++d){
                    const int idx=hai_to_index(hai{static_cast<uint8_t>(f.start_hai.num+d),f.start_hai.haiClass});
                    if (total[idx]==4) return false;
                    total[idx]++;
                }
            }else{
                const int idx=hai_to_index(f.start_hai);
                const uint8_t cnt=(f.sig==fuuro_sig::pon)?3:4;
                if (total[idx]+cnt>4) return false;
                total[idx]+=cnt;
            }
        }
        // 失败时不修改调用方的 result，只有搜到拆解才整体替换
        std::vector<decodedhais> local;
        local.reserve(4);
        decodedhais tmp={.mianzis={},.fuuros=fuuros,.quetou={}};
        tmp.mianzis.reserve(4-fuuros.size());
        auto mianzi_finder=[&](auto &&self,int depth,uint8_t cls,uint8_t num,bool ban_kezi){
            if (depth==4){
                local.push_back(tmp);
                return true;
            }
            int index=cls*9+num;
            bool is_agari=false;
            if (cls==3){
                if (mask[index]==3){
                    tmp.mianzis.push_back(mianzi{.start_hai=hai{.num=num,.haiClass=cls},.is_kezi=true});
                    mask[index]=0;
                    uint8_t n=index+1;
                    for (;n<34&&mask[n]==0;n++);
                    if (n<34||depth==3) is_agari=self(self,depth+1,cls,n%9,false)||is_agari;
                    mask[index]=3;
                    tmp.mianzis.pop_back();
                }
                return is_agari;
            }
            if (mask[index]==3&&!ban_kezi){
                tmp.mianzis.push_back(mianzi{.start_hai=hai{.num=num,.haiClass=cls},.is_kezi=true});
                mask[index]=0;
                uint8_t n=index+1;
                for (;n<34&&mask[n]==0;n++);
                if (n<34||depth==3) is_agari=self(self,depth+1,n/9,n%9,false)||is_agari;
                mask[index]=3;
                tmp.mianzis.pop_back();
            }
            if (mask[index]==4){
                tmp.mianzis.push_back(mianzi{.start_hai=hai{.num=num,.haiClass=cls},.is_kezi=true});
                mask[index]=1;
                is_agari=self(self,depth+1,cls,num,false)||is_agari;
                mask[index]=4;
                tmp.mianzis.pop_back();
            }
            if (num<7&&mask[index+1]!=0&&mask[index+2]!=0){
                // mask==4 时「先顺后同下标刻」与 ==4 分支的「先刻后同下标顺」等价，只保留后者
                const bool next_ban_kezi=(mask[index]==4);
                mask[index]--;
                mask[index+1]--;
                mask[index+2]--;
                tmp.mianzis.push_back(mianzi{.start_hai=hai{.num=num,.haiClass=cls},.is_kezi=false});
                int n=index;
                for (;n<34&&mask[n]==0;n++);
                if (n<34||depth==3) is_agari=self(self,depth+1,n/9,n%9,next_ban_kezi)||is_agari;
                mask[index]++;
                mask[index+1]++;
                mask[index+2]++;
                tmp.mianzis.pop_back();
            }
            return is_agari;
        };
        int d0=fuuros.size();
        uint8_t n0=0;
        for (;n0<34&&mask[n0]==0;n0++);
        bool signal=false;
        if (mask[n0]>=2){
            tmp.quetou=hai{.num=static_cast<uint8_t>(n0%9),.haiClass=static_cast<uint8_t>(n0/9)};
            mask[n0]-=2;
            uint8_t n=n0;
            for (;n<34&&mask[n]==0;n++);
            if (n<34||d0==4) signal=mianzi_finder(mianzi_finder,d0,n/9,n%9,false)||signal;
            tmp.quetou=hai{};
            mask[n0]+=2;
        }
        uint8_t n=n0+1;
        uint8_t cls0=n0/9,num0=n0%9;
        for (;n<34;n++){
            if (mask[n]>=2){
                tmp.quetou=hai{.num=static_cast<uint8_t>(n%9),.haiClass=static_cast<uint8_t>(n/9)};
                mask[n]-=2;
                signal=mianzi_finder(mianzi_finder,d0,cls0,num0,false)||signal;
                mask[n]+=2;
                tmp.quetou=hai{};
            }
        }
        if (signal) result=std::move(local);
        return signal;
    }
    bool validateqidui(const std::vector<hai> &hais){
        uint8_t cnt=0;
        if (hais.size()!=14) return false;
        uint8_t mask[34];
        std::memset(mask,0,sizeof(mask));
        for (size_t i=0;i<hais.size();i++){
            if (!is_valid_hai(hais[i])) return false;
            mask[hais[i].haiClass*9+hais[i].num]++;
        }
        for (size_t n=0;n<34;n++){
            if (mask[n]==2) cnt++;
        }
        if (cnt==7) return true;
        return false;
    }
    bool validatekokushi(const std::vector<hai> &hais){
        if (hais.size()!=14) return false;
        uint8_t mask[34];
        std::memset(mask,0,sizeof(mask));
        for (size_t i=0;i<hais.size();i++){
            if (!is_valid_hai(hais[i])) return false;
            mask[hais[i].haiClass*9+hais[i].num]++;
        }
        bool find_duizi=false;
        for (int cls=0;cls<3;cls++){
            if (mask[cls*9]==0||mask[cls*9+8]==0) return false;
            if (mask[cls*9]==2){
                if (find_duizi) return false;
                    else find_duizi=true;
            }
            if (mask[cls*9+8]==2){
                if (find_duizi) return false;
                    else find_duizi=true;
            }
        }
        for (int n=0;n<7;n++){
            if (mask[27+n]==0) return false;
            if (mask[27+n]==2){
                if (find_duizi) return false;
                    else find_duizi=true;
            }
        }
        return find_duizi;
    }
}
