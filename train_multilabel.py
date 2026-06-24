"""
train_multilabel.py
多标签天气属性分类训练脚本

与 learning.py 的关键区别:
  1. 输出层: sigmoid 替代 softmax → 每类独立概率，不再互斥
  2. 损失函数: BCEWithLogitsLoss 替代 FocalLoss/CrossEntropy → 多标签
  3. 数据加载: 从 weather_attribute 读取多标签 txt 标注
  4. 评估指标: Hamming Loss, 逐类 F1, 完全匹配率 等多标签指标
  5. 推理: 阈值 > 0.5 判定为正类

使用方法:
  python train_multilabel.py                # 从头训练
  python train_multilabel.py --resume       # 继续训练
"""

import os
import re
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score
from collections import Counter, defaultdict
from datetime import datetime


# ============================================================
# 0. 配置
# ============================================================
IMAGES_DIR = 'weather_attribute/images'
ATTRS_DIR  = 'weather_attribute/attributes'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 类别定义
CLASSES = ['cloudy', 'haze', 'rainy', 'snow', 'sunny', 'thunder']
NUM_CLASSES = len(CLASSES)

# 标签映射: txt中的原始文本 → 标准类别名
LABEL_MAP = {
    'cloudy': 'cloudy',   'haze': 'haze',
    'rainy': 'rainy',     'rainny': 'rainy',     # 修正拼写错误
    'snow': 'snow',       'snowy': 'snow',
    'sunny': 'sunny',     'thunder': 'thunder',
}


# ============================================================
# 1. 多标签 Dataset
# ============================================================
class MultiLabelWeatherDataset(Dataset):
    """每个样本返回 (image, multi_hot_vector)"""

    def __init__(self, images_dir, attrs_dir, transform=None, file_list=None):
        self.images_dir = images_dir
        self.attrs_dir = attrs_dir
        self.transform = transform

        if file_list is not None:
            self.img_names = file_list
        else:
            self.img_names = sorted([
                f for f in os.listdir(images_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])

        self.samples = []
        for img_name in self.img_names:
            base = os.path.splitext(img_name)[0]
            attr_path = os.path.join(attrs_dir, base + '.txt')
            if not os.path.exists(attr_path):
                continue

            with open(attr_path, 'r', encoding='utf-8-sig') as f:
                raw = f.read().strip()

            raw_labels = [l.strip().lower() for l in raw.split('+') if l.strip()]
            mapped = set()
            for lbl in raw_labels:
                if lbl in LABEL_MAP:
                    mapped.add(LABEL_MAP[lbl])

            if not mapped:
                continue

            multi_hot = np.zeros(NUM_CLASSES, dtype=np.float32)
            for lbl in mapped:
                multi_hot[CLASSES.index(lbl)] = 1.0

            self.samples.append((img_name, multi_hot))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, multi_hot = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, torch.from_numpy(multi_hot)


# ============================================================
# 2. 数据增强 (同 learning.py)
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.12), ratio=(0.3, 3.3)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ============================================================
# 3. 模型 (分类头 → sigmoid 用于多标签)
# ============================================================
def make_classifier_head(in_features, num_classes, dropout=0.3):
    """MLP 分类头，不加 sigmoid (由 BCEWithLogitsLoss 内部处理)"""
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes)       # 输出 logits (不做 sigmoid)
    )


def build_model(num_classes, backbone='efficientnet_b0'):
    if backbone == 'efficientnet_b0':
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = make_classifier_head(num_ftrs, num_classes)
    elif backbone == 'efficientnet_b2':
        from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
        model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = make_classifier_head(num_ftrs, num_classes)
    elif backbone == 'mobilenet_v3_large':
        from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
        model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        num_ftrs = model.classifier[3].in_features
        model.classifier[3] = make_classifier_head(num_ftrs, num_classes)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    return model


# ============================================================
# 4. 多标签评估
# ============================================================
@torch.no_grad()
def evaluate_multilabel(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_labels = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    # 合并
    logits = torch.cat(all_logits, dim=0)          # (N, 6)
    labels = torch.cat(all_labels, dim=0).numpy()   # (N, 6)
    probs = torch.sigmoid(logits).numpy()           # sigmoid → 概率
    preds = (probs >= 0.5).astype(np.float32)

    # 确保每张图至少预测一个类别
    for i in range(len(preds)):
        if preds[i].sum() == 0:
            preds[i][probs[i].argmax()] = 1.0

    metrics = {}

    # 基础指标
    metrics['loss'] = total_loss / len(loader)
    metrics['hamming_loss'] = hamming_loss(labels, preds)

    # F1
    metrics['f1_macro'] = f1_score(labels, preds, average='macro', zero_division=0)
    metrics['f1_micro'] = f1_score(labels, preds, average='micro', zero_division=0)
    metrics['f1_samples'] = f1_score(labels, preds, average='samples', zero_division=0)

    # Precision / Recall
    metrics['precision_macro'] = precision_score(labels, preds, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(labels, preds, average='macro', zero_division=0)

    # Exact match (完全匹配所有标签)
    metrics['exact_match'] = (preds == labels).all(axis=1).mean()

    # 逐类 F1
    f1_per = f1_score(labels, preds, average=None, zero_division=0)
    for i, cls in enumerate(CLASSES):
        metrics[f'f1_{cls}'] = f1_per[i]

    return metrics, probs, preds, labels


# ============================================================
# 5. 训练主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='从已有checkpoint继续训练')
    parser.add_argument('--backbone', type=str, default='efficientnet_b0')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--freeze-epochs', type=int, default=3,
                        help='冻结 backbone 前 N 轮')
    args = parser.parse_args()

    print("=" * 60)
    print("  多标签天气属性分类 训练")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    print(f"  类别: {CLASSES} ({NUM_CLASSES})")
    print(f"  Backbone: {args.backbone}")
    print(f"  损失函数: BCEWithLogitsLoss (多标签)")
    print(f"  输出激活: Sigmoid (独立概率)")

    torch.backends.cudnn.benchmark = True
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda') if use_amp else None

    # ---- 加载全部数据 ----
    print("\n[1] 加载数据集...")
    all_img_names = sorted([
        f for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    print(f"  总图片数: {len(all_img_names)}")

    # 80/20 划分 (保持每张图片对应 txt)
    np.random.seed(42)
    indices = np.random.permutation(len(all_img_names))
    split = int(0.8 * len(all_img_names))
    train_files = [all_img_names[i] for i in indices[:split]]
    val_files   = [all_img_names[i] for i in indices[split:]]

    print(f"  训练: {len(train_files)}, 验证: {len(val_files)}")

    train_dataset = MultiLabelWeatherDataset(IMAGES_DIR, ATTRS_DIR,
                                              transform=train_transform,
                                              file_list=train_files)
    val_dataset = MultiLabelWeatherDataset(IMAGES_DIR, ATTRS_DIR,
                                            transform=val_transform,
                                            file_list=val_files)

    # ---- 计算 pos_weight (处理类别不平衡) ----
    all_labels_sum = np.zeros(NUM_CLASSES)
    for _, multi_hot in train_dataset.samples:
        all_labels_sum += multi_hot
    # BCEWithLogitsLoss 的 pos_weight = neg_count / pos_count
    pos_counts = all_labels_sum
    neg_counts = len(train_dataset) - pos_counts
    pos_weight = torch.tensor(neg_counts / (pos_counts + 1e-8), dtype=torch.float32).to(DEVICE)

    print("\n  训练集标签分布:")
    for i, cls in enumerate(CLASSES):
        print(f"    {cls}: {int(pos_counts[i])} ({100*pos_counts[i]/len(train_dataset):.1f}%)  "
              f"pos_weight={pos_weight[i]:.2f}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                               shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)

    # ---- 构建模型 ----
    print(f"\n[2] 构建模型: {args.backbone}")
    model = build_model(NUM_CLASSES, args.backbone).to(DEVICE)

    start_epoch = 0
    best_f1 = 0.0
    checkpoint_path = 'multilabel_weather.pth'

    if args.resume and os.path.exists(checkpoint_path):
        print(f"  从 {checkpoint_path} 恢复...")
        ckpt = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(ckpt['model'])
        start_epoch = ckpt['epoch']
        best_f1 = ckpt.get('best_f1', 0.0)
        print(f"  恢复到 epoch {start_epoch}, best F1={best_f1:.4f}")

    # ---- 损失函数 ----
    # pos_weight 给正类更高权重 (因为大部分类别都是负类居多)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ---- 冻结 backbone 前几轮 ----
    for n, p in model.named_parameters():
        if 'classifier' not in n:
            p.requires_grad = False

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                             lr=args.lr, weight_decay=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2)

    # ---- 训练 ----
    print(f"\n[3] 开始训练 ({args.epochs} epochs)")
    print(f"  前 {args.freeze_epochs} 轮冻结 backbone，之后解冻微调")

    for epoch in range(start_epoch, args.epochs):
        # --- 解冻 backbone ---
        if epoch == args.freeze_epochs:
            print(f"\n  >>> Epoch {epoch+1}: 解冻 backbone，全模型微调 <<<")
            for p in model.parameters():
                p.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=args.lr * 0.1, weight_decay=0.001)
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=10, T_mult=2)

        # --- 训练 ---
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs} Train')
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast('cuda'):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        scheduler.step()
        train_loss = running_loss / len(train_loader)

        # --- 验证 ---
        val_metrics, _, _, _ = evaluate_multilabel(model, val_loader, criterion, DEVICE)

        # --- 打印 ----
        f1_macro = val_metrics['f1_macro']
        print(f"  Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} | "
              f"F1-Macro: {f1_macro:.4f} | "
              f"F1-Micro: {val_metrics['f1_micro']:.4f} | "
              f"F1-Samples: {val_metrics['f1_samples']:.4f} | "
              f"ExactMatch: {val_metrics['exact_match']:.4f}")

        per_class = ' | '.join(
            f'{c}: {val_metrics[f"f1_{c}"]:.4f}' for c in CLASSES)
        print(f"  Per-class F1: {per_class}")

        # --- 保存最佳模型 ---
        if f1_macro > best_f1:
            best_f1 = f1_macro
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch + 1,
                'best_f1': best_f1,
                'classes': CLASSES,
            }, 'best_multilabel_weather.pth')
            print(f"  ★ 新最佳模型! F1-Macro={best_f1:.4f}")

        # --- 定期保存 checkpoint ---
        torch.save({
            'model': model.state_dict(),
            'epoch': epoch + 1,
            'best_f1': best_f1,
            'classes': CLASSES,
        }, checkpoint_path)

    # ---- 最终评估 ----
    print("\n" + "=" * 60)
    print("  最终验证集评估")
    print("=" * 60)
    # 加载最佳模型
    best = torch.load('best_multilabel_weather.pth', map_location=DEVICE)
    model.load_state_dict(best['model'])
    val_metrics, probs, preds, labels = evaluate_multilabel(model, val_loader, criterion, DEVICE)

    print(f"  Hamming Loss:    {val_metrics['hamming_loss']:.4f}")
    print(f"  Exact Match:     {val_metrics['exact_match']:.4f}")
    print(f"  F1-Macro:        {val_metrics['f1_macro']:.4f}")
    print(f"  F1-Micro:        {val_metrics['f1_micro']:.4f}")
    print(f"  F1-Samples:      {val_metrics['f1_samples']:.4f}")
    print(f"  Precision-Macro: {val_metrics['precision_macro']:.4f}")
    print(f"  Recall-Macro:    {val_metrics['recall_macro']:.4f}")

    print("\n  逐类 F1:")
    for cls in CLASSES:
        print(f"    {cls}: {val_metrics[f'f1_{cls}']:.4f}")

    # ---- 预测分析 ----
    print("\n  预测标签数分布:")
    pred_counts = preds.sum(axis=1)
    for k in range(int(pred_counts.max()) + 1):
        cnt = (pred_counts == k).sum()
        if cnt > 0:
            print(f"    预测 {k} 个标签: {cnt} ({100*cnt/len(preds):.1f}%)")

    print("\n  真实标签数分布:")
    true_counts = labels.sum(axis=1)
    for k in range(int(true_counts.max()) + 1):
        cnt = (true_counts == k).sum()
        if cnt > 0:
            print(f"    真实 {k} 个标签: {cnt} ({100*cnt/len(labels):.1f}%)")

    print(f"\n  模型已保存: best_multilabel_weather.pth")
    print("=" * 60)


if __name__ == '__main__':
    main()
