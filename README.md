# Weather Classifier — 天气现象分类器

基于 EfficientNet 的天气图像分类模型，支持 11 类天气现象识别，并提供模型导出与推理部署工具。

## 支持的天气类别

| dew (露) | fogsmog (雾/霾) | frost (霜) | glaze (雨凇) | hail (冰雹) | lightning (闪电) |
| rain (雨) | rainbow (彩虹) | rime (雾凇) | sandstorm (沙尘暴) | snow (雪) | |

## 项目结构

```
weather_classifier/
├── datasets/          # 训练数据（按类别分子文件夹）
├── goodmodels/        # 训练产出模型存档
├── basic.py           # 基础训练脚本（EfficientNet-B0）
├── basic2.py          # 改进训练（Focal Loss + 类别平衡采样）
├── learning.py        # 多 backbone 训练（EfficientNet/MobileNet/ShuffleNet/GhostNet）
├── export.py          # 模型导出工具（ONNX / FP16 / BF16 / INT8 / TensorRT）
├── eval.py            # 测试集评估脚本（对比所有导出格式）
├── requirements.txt   # 依赖包
└── weather-env/       # Python 虚拟环境
```

## 安装

```bash
# 激活虚拟环境
source weather-env/bin/activate

# 安装依赖
pip install -r requirements.txt
```

## 训练

```bash
# 基础训练（EfficientNet-B0, 10 epochs）
python basic.py

# 进阶训练（Focal Loss + 类别平衡采样, 30 epochs）
python basic2.py

# 多 backbone 可选训练
python learning.py
```

训练输出：
- `weather_model.pth` — 当前模型
- `best_weather_model.pth` — 验证集最佳模型

## 模型导出

将训练好的 PyTorch 模型转换为推理部署格式：

```bash
# 单格式导出
python export.py --to onnx        # ONNX 跨平台推理
python export.py --to fp16        # FP16 半精度（体积减半，GPU 推理）
python export.py --to bf16        # BF16 半精度
python export.py --to int8        # INT8 动态量化（CPU 推理加速）
python export.py --to tensorrt    # TensorRT（NVIDIA GPU 加速）

# 一键导出所有格式
python export.py --to all

# 指定模型文件和 backbone
python export.py --to onnx --input best_weather_model.pth --backbone efficientnet_b0
```

## 测试集评估

对比原始模型与各导出格式的精度：

```bash
python eval.py --base best_weather_model
```

评估结果（1372 张测试图片）：

| 格式 | Accuracy | F1-Macro | 文件大小 |
|------|----------|----------|----------|
| PyTorch FP32 | 98.40% | 0.9849 | 15.63 MB |
| ONNX | 98.40% | 0.9849 | 15.33 MB |
| FP16 | 98.40% | 0.9849 | 7.86 MB |
| BF16 | 98.32% | 0.9843 | 7.86 MB |
| INT8 | 98.40% | 0.9849 | 15.59 MB |

## 依赖

- torch >= 2.0.0
- torchvision >= 0.15.0
- onnx >= 1.14.0
- onnxruntime >= 1.15.0
- scikit-learn, matplotlib, tqdm, Pillow, numpy
