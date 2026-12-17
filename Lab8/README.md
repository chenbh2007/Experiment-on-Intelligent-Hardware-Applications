# Lab8：基于 MFCC + GMM-HMM 的孤立数字语音识别

本实验使用 Python 实现 0–9 孤立数字语音识别流水线，支持样本录制、MFCC 特征提取、GMM-HMM 训练与交叉验证评估，以及单条 WAV 文件或实时麦克风语音预测。

## 目录结构

| 文件 | 说明 |
| --- | --- |
| `digit_recognition.py` | 主程序，提供 `record`、`train`、`predict` 三个子命令 |
| `requirements.txt` | Python 依赖列表 |

## 环境配置

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

> 使用 `record` 录音或在 `predict` 中省略 WAV 路径走麦克风输入时，需额外安装 `PyAudio` 及系统 `PortAudio` 库。

## 使用方法

### 1. 录制样本

```bash
python digit_recognition.py record
```

### 2. 训练与评估

支持从目录（含 `groups.csv`、`meta.json` 或 `序号_数字.wav`）或 ZIP 压缩包（含 `groups.csv`）加载数据，默认输出模型 `digit_hmm.pkl`：

```bash
python digit_recognition.py train --data-dir /path/to/dataset
# 或
python digit_recognition.py train --data-zip /path/to/dataset.zip
```

### 3. 预测

```bash
# 识别单个 WAV 文件
python digit_recognition.py predict /path/to/sample.wav

# 省略文件路径，直接通过麦克风录音识别
python digit_recognition.py predict
```
