# Lab1：猜拳对战客户端与手写 C 版 SMO SVM

本实验实现了在线猜拳对战客户端、历史对局数据处理、基于马尔可夫链的预测策略、手写 C 语言 SMO SVM 分类器，以及马尔可夫与 SVM 的融合策略。

## 目录结构

| 文件 | 说明 |
| --- | --- |
| `SVM.h` / `SVM.c` | 手写 C 版 SMO SVM（支持训练、预测与模型保存/加载） |
| `HandleData.c` | 离线整理历史对局数据为训练/测试样本 |
| `train.c` / `test.c` | 离线训练与评测 SVM 模型 |
| `RPS.c` | 基础猜拳对战客户端 |
| `MarkovClient.c` | 基于马尔可夫转移概率的对战客户端 |
| `SVM_Client.c` / `RPSSVM.c` | 基于 SVM 预测的对战客户端 |
| `Markov_SVM_Client.c` | 马尔可夫 + SVM 融合策略对战客户端 |

## 依赖

- GCC
- `cJSON`（`-lcjson`）
- 在线对战默认连接课程服务器 `eelab.madeinpku.club:8888`

## 编译与运行示例

编译融合策略客户端：

```bash
gcc Markov_SVM_Client.c SVM.c -o markov_svm_client -lcjson -lm
./markov_svm_client
```

编译离线 SVM 训练与测试程序：

```bash
gcc train.c SVM.c -o train -lm
gcc test.c SVM.c -o test -lm
```
