"""
找出 cloudy ↔ rainy 误分类的样本，保存到 debug_misclass/ 目录
用法: python debug_misclass.py
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---- 与 learning.py 一致的分类头 ----
def make_classifier_head(in_features, num_classes, dropout=0.3):
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes)
    )

out_dir = 'debug_misclass'
os.makedirs(out_dir, exist_ok=True)

# 加载模型
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = make_classifier_head(num_ftrs, 4)
model.load_state_dict(torch.load('best_weather_model.pth', map_location=DEVICE, weights_only=True))
model.to(DEVICE)
model.eval()

# 不带数据增强的验证 transform
val_transform = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

full_dataset = datasets.ImageFolder(root='datasets', transform=val_transform)
class_names = full_dataset.classes
print(f"Classes: {class_names}")

# 用 val split（复现训练时的划分）
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
_, val_dataset = random_split(full_dataset, [train_size, val_size])
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# 逐张推断，找出 cloudy ↔ rainy 误分类
misclass = []
all_preds, all_labels = [], []

with torch.no_grad():
    for i, (image, label) in enumerate(val_loader):
        image_gpu = image.to(DEVICE)
        output = model(image_gpu)
        prob = F.softmax(output, dim=1)
        pred = output.argmax(dim=1).item()
        confidence = prob[0, pred].item()

        all_preds.append(pred)
        all_labels.append(label.item())

        # 只关心 cloudy(0)/rainy(1) 的混淆
        if label.item() in [0, 1] and pred in [0, 1] and label.item() != pred:
            # 获取原始图片路径
            orig_idx = val_dataset.indices[i]
            orig_path = full_dataset.samples[orig_idx][0]
            misclass.append({
                'path': orig_path,
                'true': class_names[label.item()],
                'pred': class_names[pred],
                'confidence': confidence,
                'prob_dist': prob[0].cpu().numpy(),
            })

print(f"\n=== cloudy ↔ rainy 误分类: {len(misclass)} 张 ===")

# 按置信度排序，最高置信度的误分类最值得关注
misclass.sort(key=lambda x: x['confidence'], reverse=True)

# 保存前 30 张最高置信度的误分类图片
for i, m in enumerate(misclass[:30]):
    img = Image.open(m['path'])
    name = f"{i+1:02d}_true-{m['true']}_pred-{m['pred']}_conf-{m['confidence']:.2f}.jpg"
    img.save(os.path.join(out_dir, name))

print(f"最高置信度的 30 张误分类图片已保存到 {out_dir}/")

# 打印分析
print(f"\n=== 按类别统计 ===")
cloudy_as_rainy = [m for m in misclass if m['true'] == 'cloudy']
rainy_as_cloudy = [m for m in misclass if m['true'] == 'rainy']
print(f"cloudy → rainy: {len(cloudy_as_rainy)} 张")
print(f"rainy → cloudy: {len(rainy_as_cloudy)} 张")

if cloudy_as_rainy:
    avg_conf = np.mean([m['confidence'] for m in cloudy_as_rainy])
    print(f"cloudy→rainy 平均置信度: {avg_conf:.3f}")
if rainy_as_cloudy:
    avg_conf = np.mean([m['confidence'] for m in rainy_as_cloudy])
    print(f"rainy→cloudy 平均置信度: {avg_conf:.3f}")

print(f"\n=== 最高置信度 Top 10 误分类 ===")
for i, m in enumerate(misclass[:10]):
    probs = m['prob_dist']
    prob_str = ' | '.join(f'{class_names[j]}: {probs[j]:.3f}' for j in range(4))
    print(f"  {i+1}. [{m['path']}]")
    print(f"     真实: {m['true']}  预测: {m['pred']}  置信度: {m['confidence']:.3f}")
    print(f"     概率: {prob_str}")
