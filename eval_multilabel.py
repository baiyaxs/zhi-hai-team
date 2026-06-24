"""
eval_multilabel.py
使用已有的单标签模型对 weather_attribute 多标签测试集进行评估。

核心思路:
  1. 你的模型输出 softmax 概率 (6类，和=1)
  2. 测试集每张图有多个标签 (如 Thunder+Cloudy)
  3. 我们用两种策略来适配:

  策略A - Top-K 匹配: 取 softmax 最高的 K 个类别，看是否覆盖了真实标签
  策略B - 阈值法: 对 softmax 概率设阈值，超过阈值的都算预测

  同时映射命名差异: Snowy->snow, Rainy->rainy 等
"""

import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    f1_score, hamming_loss, accuracy_score,
    precision_score, recall_score, classification_report
)
from collections import defaultdict


# ============================================================
# 0. 配置
# ============================================================
IMAGES_DIR = 'weather_attribute/images'
ATTRS_DIR = 'weather_attribute/attributes'
MODEL_PATH = 'best_weather_model.pth'  # 或 'weather_model.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 64

# 模型训练时的类别名 (小写)
TRAIN_CLASSES = ['cloudy', 'haze', 'rainy', 'snow', 'sunny', 'thunder']

# 测试集 txt 中出现的原始标签 → 训练集类别名的映射
LABEL_MAP = {
    'cloudy': 'cloudy',
    'haze': 'haze',
    'rainy': 'rainy',
    'rainny': 'rainy',     # 拼写错误修正
    'snow': 'snow',
    'snowy': 'snow',
    'sunny': 'sunny',
    'thunder': 'thunder',
}

NUM_CLASSES = len(TRAIN_CLASSES)


# ============================================================
# 1. 自定义多标签 Dataset
# ============================================================
class MultiLabelWeatherDataset(Dataset):
    """读取 weather_attribute 数据: 图片 + 多标签txt"""

    def __init__(self, images_dir, attrs_dir, transform=None):
        self.images_dir = images_dir
        self.attrs_dir = attrs_dir
        self.transform = transform

        # 收集所有图片文件名
        self.img_names = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

        self.samples = []
        skipped = 0
        for img_name in self.img_names:
            base = os.path.splitext(img_name)[0]
            attr_path = os.path.join(attrs_dir, base + '.txt')

            if not os.path.exists(attr_path):
                skipped += 1
                continue

            # 读取多标签，去除 BOM
            with open(attr_path, 'r', encoding='utf-8-sig') as f:
                raw = f.read().strip()

            # 解析: "Thunder+Cloudy" → ["thunder", "cloudy"]
            raw_labels = [lbl.strip().lower() for lbl in raw.split('+') if lbl.strip()]

            # 映射到标准类别名
            mapped = []
            for lbl in raw_labels:
                if lbl in LABEL_MAP:
                    mapped.append(LABEL_MAP[lbl])

            if not mapped:
                skipped += 1
                continue

            # 生成多热编码 (multi-hot vector)
            multi_hot = np.zeros(NUM_CLASSES, dtype=np.float32)
            for lbl in mapped:
                if lbl in TRAIN_CLASSES:
                    multi_hot[TRAIN_CLASSES.index(lbl)] = 1.0

            self.samples.append((img_name, multi_hot, mapped))

        if skipped:
            print(f"  跳过 {skipped} 个无效/缺失标注的样本")
        print(f"  加载 {len(self.samples)} 个有效样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, multi_hot, raw_labels = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, multi_hot, img_name


# ============================================================
# 2. 构建与 learning.py 相同的模型结构
# ============================================================
def make_classifier_head(in_features, num_classes, dropout=0.3):
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes)
    )


def build_model(num_classes):
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = make_classifier_head(num_ftrs, num_classes)
    return model


# ============================================================
# 3. 多标签评估指标
# ============================================================
def compute_multilabel_metrics(y_true, y_pred_probs, threshold=0.3):
    """
    y_true: (N, 6) multi-hot 真实标签
    y_pred_probs: (N, 6) softmax 概率
    threshold: 超过此值视为正类
    """
    y_pred = (y_pred_probs >= threshold).astype(np.float32)

    # 确保至少预测一个类别 (取最高概率的)
    for i in range(len(y_pred)):
        if y_pred[i].sum() == 0:
            y_pred[i][y_pred_probs[i].argmax()] = 1.0

    results = {}

    # Hamming Loss (越低越好)
    results['hamming_loss'] = hamming_loss(y_true, y_pred)

    # Subset Accuracy (完全匹配才算对，很严格)
    results['exact_match'] = accuracy_score(y_true, y_pred)

    # 逐类 F1
    f1_per_class = f1_score(y_true, y_pred, average=None)
    for i, cls in enumerate(TRAIN_CLASSES):
        results[f'f1_{cls}'] = f1_per_class[i]

    # 宏平均 / 微平均 / 样本平均 F1
    results['f1_macro'] = f1_score(y_true, y_pred, average='macro')
    results['f1_micro'] = f1_score(y_true, y_pred, average='micro')
    results['f1_samples'] = f1_score(y_true, y_pred, average='samples')

    # Precision / Recall
    results['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    results['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)

    # 覆盖率: 真实标签中至少有一个被预测到的样本比例
    coverage = 0
    for i in range(len(y_true)):
        if (y_true[i] * y_pred[i]).sum() > 0:
            coverage += 1
    results['coverage'] = coverage / len(y_true)

    return results, y_pred


def compute_topk_match(y_true, y_pred_probs, k_values=[1, 2, 3]):
    """
    取 softmax 概率最高的 K 个类别，看是否命中真实标签。
    这是对单标签模型更合理的评估方式。
    """
    results = {}
    for k in k_values:
        topk_indices = np.argsort(-y_pred_probs, axis=1)[:, :k]  # (N, k)

        # Top-K 准确率: 真实标签中是否至少有一个在 top-K 预测中
        hits = 0
        for i in range(len(y_true)):
            true_indices = set(np.where(y_true[i] > 0)[0])
            pred_indices = set(topk_indices[i])
            if true_indices & pred_indices:  # 交集非空
                hits += 1
        results[f'top{k}_hit_rate'] = hits / len(y_true)

        # Top-K 精确率: top-K 预测中有多少是真实标签
        precisions = []
        for i in range(len(y_true)):
            true_set = set(np.where(y_true[i] > 0)[0])
            pred_set = set(topk_indices[i])
            if pred_set:
                precisions.append(len(true_set & pred_set) / len(pred_set))
        results[f'top{k}_precision'] = np.mean(precisions)

        # Top-K 召回率: 真实标签中有多少被 top-K 覆盖
        recalls = []
        for i in range(len(y_true)):
            true_set = set(np.where(y_true[i] > 0)[0])
            pred_set = set(topk_indices[i])
            if true_set:
                recalls.append(len(true_set & pred_set) / len(true_set))
        results[f'top{k}_recall'] = np.mean(recalls)

    return results


# ============================================================
# 4. 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  多标签评估: weather_attribute 测试集")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    print(f"  模型: {MODEL_PATH}")

    # ---- 加载模型 ----
    print("\n[1] 加载模型...")
    model = build_model(NUM_CLASSES)
    state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    print("  模型加载完成")

    # ---- 加载数据 ----
    print("\n[2] 加载多标签测试集...")
    transform = transforms.Compose([
        transforms.Resize((320, 320)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    ])

    dataset = MultiLabelWeatherDataset(IMAGES_DIR, ATTRS_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 统计标签分布
    label_counts = np.zeros(NUM_CLASSES)
    combo_counts = defaultdict(int)
    for _, multi_hot, raw_labels in dataset.samples:
        label_counts += multi_hot
        combo_key = '+'.join(sorted(raw_labels))
        combo_counts[combo_key] += 1

    print("\n  单属性出现次数:")
    for i, cls in enumerate(TRAIN_CLASSES):
        print(f"    {cls}: {int(label_counts[i])}")

    print(f"\n  组合种类数: {len(combo_counts)}")
    print(f"  样本总数:   {len(dataset)}")

    # ---- 推理 ----
    print("\n[3] 推理中...")
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, multi_hot, _ in tqdm(loader, desc='Inference'):
            images = images.to(DEVICE)
            outputs = model(images)                     # logits
            probs = F.softmax(outputs, dim=1)           # softmax 概率
            all_probs.append(probs.cpu().numpy())
            all_labels.append(multi_hot.numpy())

    all_probs = np.concatenate(all_probs, axis=0)       # (N, 6)
    all_labels = np.concatenate(all_labels, axis=0)      # (N, 6)

    # ---- 单标签预测 vs 多标签真实 (信息用) ----
    single_preds = all_probs.argmax(axis=1)
    print("\n  单标签预测分布:")
    for i, cls in enumerate(TRAIN_CLASSES):
        count = (single_preds == i).sum()
        print(f"    {cls}: {count} ({100*count/len(single_preds):.1f}%)")

    # ---- 评估 ----
    print("\n" + "=" * 60)
    print("  [评估A] Top-K 命中率 (更适合单标签模型)")
    print("=" * 60)
    topk = compute_topk_match(all_labels, all_probs, k_values=[1, 2, 3])
    for k in [1, 2, 3]:
        print(f"  Top-{k} 命中率:   {topk[f'top{k}_hit_rate']:.4f} "
              f"({topk[f'top{k}_hit_rate']*100:.1f}% 的样本至少命中一个真实标签)")
        print(f"  Top-{k} 精确率:   {topk[f'top{k}_precision']:.4f}")
        print(f"  Top-{k} 召回率:   {topk[f'top{k}_recall']:.4f}")
        print()

    print("=" * 60)
    print("  [评估B] 阈值法多标签指标")
    print("=" * 60)
    # 尝试不同阈值
    for threshold in [0.2, 0.25, 0.3, 0.35, 0.4]:
        print(f"\n  --- 阈值 = {threshold} ---")
        metrics, y_pred = compute_multilabel_metrics(all_labels, all_probs, threshold=threshold)
        print(f"    Hamming Loss:  {metrics['hamming_loss']:.4f}")
        print(f"    Exact Match:   {metrics['exact_match']:.4f} (完全匹配)")
        print(f"    Coverage:      {metrics['coverage']:.4f} (至少命中一个)")
        print(f"    F1-Macro:      {metrics['f1_macro']:.4f}")
        print(f"    F1-Micro:      {metrics['f1_micro']:.4f}")
        print(f"    F1-Samples:    {metrics['f1_samples']:.4f}")
        print(f"    Precision-Macro: {metrics['precision_macro']:.4f}")
        print(f"    Recall-Macro:    {metrics['recall_macro']:.4f}")

    # ---- 逐类详细分析 ----
    print("\n" + "=" * 60)
    print("  [评估C] 逐类分析 (阈值=0.3)")
    print("=" * 60)
    metrics, y_pred = compute_multilabel_metrics(all_labels, all_probs, threshold=0.3)
    for cls in TRAIN_CLASSES:
        f1 = metrics[f'f1_{cls}']
        true_count = int(all_labels[:, TRAIN_CLASSES.index(cls)].sum())
        pred_count = int(y_pred[:, TRAIN_CLASSES.index(cls)].sum())
        print(f"  {cls:<10}  真实:{true_count:>5}  预测:{pred_count:>5}  F1:{f1:.4f}")

    # ---- 错误分析: 哪些组合最容易出错 ----
    print("\n" + "=" * 60)
    print("  [评估D] 组合级别分析 (Top-1 预测)")
    print("=" * 60)

    # 按组合统计准确率
    combo_stats = defaultdict(lambda: {'total': 0, 'hit': 0})
    for i, (_, multi_hot, raw_labels) in enumerate(dataset.samples):
        combo_key = '+'.join(sorted(raw_labels))
        combo_stats[combo_key]['total'] += 1
        true_indices = set(np.where(multi_hot > 0)[0])
        if single_preds[i] in true_indices:
            combo_stats[combo_key]['hit'] += 1

    print(f"  {'组合':<35} {'样本数':>6} {'命中率':>8}")
    print(f"  {'-'*35} {'-'*6} {'-'*8}")
    for combo in sorted(combo_stats.keys(), key=lambda x: combo_stats[x]['total'], reverse=True):
        stats = combo_stats[combo]
        rate = stats['hit'] / stats['total'] if stats['total'] > 0 else 0
        print(f"  {combo:<35} {stats['total']:>6} {rate:>7.1%}")

    print("\n" + "=" * 60)
    print("  评估完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
