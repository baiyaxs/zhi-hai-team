import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import f1_score, confusion_matrix
from collections import Counter
from datetime import datetime
import numpy as np


# ============================================================
# 1. MixUp 增强 — 在阴天/雨天之间创造插值样本，平滑决策边界
# ============================================================
def mixup_data(x, y, alpha=0.2, device='cuda'):
    """返回 MixUp 混合后的 (images, labels_a, labels_b, lam)"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


# ============================================================
# 2. Focal Loss（硬标签 + Label Smoothing）
# 兼容 CrossEntropy + label_smoothing 逻辑，用在非 MixUp 的 batch
# ============================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        """
        targets:
          - hard labels (batch,) 用于普通 batch
          - soft labels (batch, num_classes) 用于 MixUp batch
        """
        log_prob = F.log_softmax(inputs, dim=1)

        if targets.dim() == 1:
            # ---- 硬标签 + Focal Loss + Label Smoothing ----
            num_classes = inputs.size(1)
            with torch.no_grad():
                smooth_targets = torch.zeros_like(inputs)
                smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            prob = F.softmax(inputs, dim=1)
            pt = (prob * smooth_targets).sum(dim=1)

            if self.alpha is not None:
                at = self.alpha.gather(0, targets)
                loss = -at * (1 - pt) ** self.gamma * (smooth_targets * log_prob).sum(dim=1)
            else:
                loss = -(1 - pt) ** self.gamma * (smooth_targets * log_prob).sum(dim=1)
        else:
            # ---- 软标签（MixUp 产生的）— 直接用 CrossEntropy + Focal 加权 ----
            prob = F.softmax(inputs, dim=1)
            pt = (prob * targets).sum(dim=1)
            ce_loss = -(targets * log_prob).sum(dim=1)
            loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

torch.backends.cudnn.benchmark = True

use_amp = torch.cuda.is_available()
scaler = torch.amp.GradScaler('cuda') if use_amp else None
print(f"Mixed precision (AMP): {'enabled' if use_amp else 'disabled'}")

goodmodels_dir = 'goodmodels'
if not os.path.exists(goodmodels_dir):
    os.makedirs(goodmodels_dir)
    print(f"创建模型保存目录: {goodmodels_dir}/")

train_transform = transforms.Compose([
    transforms.Resize((320, 320)),          # 提高分辨率：224→320，看清雨丝等细节
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(30),           # 增强旋转：10°→30°
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),  # 平移+缩放
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.12), ratio=(0.3, 3.3)),       # 随机遮挡
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((320, 320)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

data_dir = 'datasets'

train_full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
val_full_dataset = datasets.ImageFolder(root=data_dir, transform=val_transform)

num_classes = len(train_full_dataset.classes)
print(f"Number of classes: {num_classes}")
print(f"Classes: {train_full_dataset.classes}")

train_size = int(0.8 * len(train_full_dataset))
val_size = len(train_full_dataset) - train_size
train_dataset, _ = random_split(train_full_dataset, [train_size, val_size])
_, val_dataset = random_split(val_full_dataset, [train_size, val_size])

train_labels = []
for idx in train_dataset.indices:
    train_labels.append(train_full_dataset.targets[idx])

label_counts = Counter(train_labels)
print("\n类别分布统计:")
for cls, count in label_counts.items():
    print(f"  {train_full_dataset.classes[cls]}: {count} 样本")

class_weights = {cls: 1.0 / count for cls, count in label_counts.items()}
sample_weights = [class_weights[label] for label in train_labels]
train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

num_workers = 4
train_loader = DataLoader(train_dataset, batch_size=64, sampler=train_sampler, num_workers=num_workers, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=num_workers, pin_memory=True)

print("\n" + "="*50)
print("请选择使用的骨架网络：")
print("="*50)
print("  [1] EfficientNet-B0  (5.3M参数) - 精度高，兼容性最好")
print("  [2] EfficientNet-B2  (9.2M参数) - 精度更高，速度较慢")
print("  [3] MobileNetV3-Large (5.4M参数) - 速度极快，适合移动端")
print("  [4] ShuffleNetV2     (2.3M参数) - 极其轻量，速度最快")
print("  [5] GhostNet         (5.2M参数) - 内存效率高")
print("="*50)

# ============================================================
# 3. 更好的分类头: Dropout + 中间层 + BatchNorm，防止过拟合
# ============================================================
def make_classifier_head(in_features, num_classes, dropout=0.3):
    """两层 MLP 分类头，带 Dropout 和 BatchNorm"""
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes)
    )


backbone_name = "EfficientNet-B0"

model_choice = input("请输入选项 (1-5，默认1): ").strip()

if model_choice == '2':
    print("\n使用 EfficientNet-B2...")
    from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
    model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = make_classifier_head(num_ftrs, num_classes)
    backbone_name = "EfficientNet-B2"
elif model_choice == '3':
    print("\n使用 MobileNetV3-Large...")
    from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = make_classifier_head(num_ftrs, num_classes)
    backbone_name = "MobileNetV3-Large"
elif model_choice == '4':
    print("\n使用 ShuffleNetV2...")
    from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
    model = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = make_classifier_head(num_ftrs, num_classes)
    backbone_name = "ShuffleNetV2"
elif model_choice == '5':
    print("\n使用 GhostNet...")
    from torchvision.models import ghostnet_100, GhostNet_Weights
    model = ghostnet_100(weights=GhostNet_Weights.IMAGENET1K_V1)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = make_classifier_head(num_ftrs, num_classes)
    backbone_name = "GhostNet"
else:
    print("\n使用 EfficientNet-B0 (默认)...")
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = make_classifier_head(num_ftrs, num_classes)
    backbone_name = "EfficientNet-B0"

model = model.to(device)

checkpoint_path = 'weather_model.pth'
start_epoch = 0
best_f1 = 0.0

if os.path.exists(checkpoint_path):
    print(f"\n找到已有模型: {checkpoint_path}")
    choice = input("是否加载已有模型继续训练？(y/n): ").strip().lower()
    if choice == 'y':
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint)
        print("模型加载成功！")

        try:
            saved_epoch = int(input("请输入继续训练的起始epoch (例如: 5): ").strip())
            start_epoch = saved_epoch
            print(f"将从 epoch {start_epoch + 1} 继续训练...")
        except ValueError:
            print("输入无效，将从 epoch 1 开始")
            start_epoch = 0
    else:
        print("从头开始训练...")
else:
    print("\n未找到已有模型，将从头开始训练...")

# ============================================================
# 5. 冻结 backbone 前几轮（只训练新的分类头）
# ============================================================
# 兼容不同 backbone 的参数组织结构
if hasattr(model, 'features'):
    backbone_params = model.features.parameters()
else:
    backbone_params = [p for n, p in model.named_parameters() if 'classifier' not in n and 'fc' not in n]

for p in backbone_params:
    p.requires_grad = False
freeze_epochs = 3

# ============================================================
# 6. 损失函数: Focal Loss + Label Smoothing
# ============================================================
total_samples = sum(label_counts.values())
alpha = torch.tensor([total_samples / (num_classes * label_counts.get(i, 1)) for i in range(num_classes)]).to(device)
print("\nFocal Loss 类别权重:")
for i, class_name in enumerate(train_full_dataset.classes):
    print(f"  {class_name}: {alpha[i]:.4f}")

label_smoothing = 0.08
criterion = FocalLoss(alpha=alpha, gamma=2.0, label_smoothing=label_smoothing)
print(f"\n使用 Focal Loss (gamma=2.0, label_smoothing={label_smoothing})")

# ============================================================
# 7. MixUp 配置
# ============================================================
mixup_alpha = 0.2      # Beta 分布参数：越大混合越强
mixup_prob = 0.5        # 每个 batch 应用 MixUp 的概率
print(f"MixUp 增强: alpha={mixup_alpha}, prob={mixup_prob}")
print("  → 在阴天/雨天之间创造插值样本，平滑分类边界")

# ============================================================
# 8. 优化器 + 调度器 (更多 epoch + OneCycleLR)
# ============================================================
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4, weight_decay=0.001)

num_epochs = 50
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
print(f"\n训练 {num_epochs} epoch，使用 CosineAnnealingWarmRestarts")

if start_epoch > 0:
    print("解冻所有层，使用更低学习率继续训练...")
    for param in model.parameters():
        param.requires_grad = True
    optimizer = optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    freeze_epochs = num_epochs

train_losses = []
val_losses = []
val_accuracies = []
val_f1_scores = []

for epoch in range(start_epoch, num_epochs):
    model.train()
    running_loss = 0.0

    if epoch == freeze_epochs:
        print(f"Epoch {epoch+1}: 解冻backbone，使用更低学习率微调")
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.001)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} Train'):
        images, labels = images.to(device), labels.to(device)

        # ---- MixUp: 以 mixup_prob 概率随机混合 batch 内的图像 ----
        if np.random.random() < mixup_prob:
            images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=mixup_alpha, device=device)
            # 混合标签 → 软标签 (batch, num_classes)
            targets = F.one_hot(labels_a, num_classes).float() * lam + \
                      F.one_hot(labels_b, num_classes).float() * (1 - lam)
        else:
            targets = labels  # 硬标签

        optimizer.zero_grad()
        if use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        running_loss += loss.item()

    scheduler.step()
    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} Val'):
            images, labels = images.to(device), labels.to(device)
            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    accuracy = 100 * correct / total
    val_accuracies.append(accuracy)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    val_f1_scores.append(f1_macro)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')

    if f1_macro > best_f1:
        best_f1 = f1_macro
        torch.save(model.state_dict(), 'best_weather_model.pth')
        print(f"★ 新的最佳模型！F1-Macro: {best_f1:.4f}")

    # 每个 epoch 打印 per-class F1
    f1_per = f1_score(all_labels, all_preds, average=None)
    per_class_str = ' | '.join(f'{train_full_dataset.classes[i]}: {f1_per[i]:.4f}' for i in range(num_classes))
    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, '
          f'Val Accuracy: {accuracy:.2f}%, F1-Macro: {f1_macro:.4f}, F1-Weighted: {f1_weighted:.4f}')
    print(f'  Per-class: {per_class_str}')

torch.save(model.state_dict(), 'weather_model.pth')
print("\n当前模型已保存为 weather_model.pth")

print("\n" + "="*50)
print("训练完成！")
print(f"最佳 F1-Macro: {best_f1:.4f}")
print("="*50)

save_choice = input("是否将此模型保存到 goodmodels 目录？(y/n): ").strip().lower()

if save_choice == 'y':
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_f1 = f1_score(all_labels, all_preds, average='macro')
    save_name = f"weather_{backbone_name}_{timestamp}_epoch{num_epochs}_f1_{final_f1:.4f}.pth"
    save_path = os.path.join(goodmodels_dir, save_name)
    torch.save(model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")

    print(f"\n当前 goodmodels 目录中的模型：")
    models_list = sorted(os.listdir(goodmodels_dir))
    for i, model_file in enumerate(models_list, 1):
        print(f"  {i}. {model_file}")
else:
    print("模型未保存到 goodmodels 目录。")

print("\n=== Final Evaluation on Validation Set ===")
model.eval()
all_preds = []
all_labels = []
all_probs = []
with torch.no_grad():
    for images, labels in tqdm(val_loader, desc='Final Evaluation'):
        images, labels = images.to(device), labels.to(device)
        if use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
        else:
            outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

accuracy = 100 * sum(1 for p, l in zip(all_preds, all_labels) if p == l) / len(all_labels)
f1_macro = f1_score(all_labels, all_preds, average='macro')
f1_weighted = f1_score(all_labels, all_preds, average='weighted')

print(f'Final Accuracy: {accuracy:.2f}%')
print(f'Final F1-Macro: {f1_macro:.4f}')
print(f'Final F1-Weighted: {f1_weighted:.4f}')

print("\n=== Per-class F1-score ===")
f1_per_class = f1_score(all_labels, all_preds, average=None)
for i, class_name in enumerate(train_full_dataset.classes):
    print(f'{class_name}: {f1_per_class[i]:.4f}')

# ---- 混淆矩阵 ----
print("\n=== 混淆矩阵 (行=真实, 列=预测) ===")
cm = confusion_matrix(all_labels, all_preds)
header = f"{'':>10}" + ''.join(f'{name:>10}' for name in train_full_dataset.classes)
print(header)
for i, name in enumerate(train_full_dataset.classes):
    row = f"{name:>10}" + ''.join(f'{cm[i][j]:>10}' for j in range(num_classes))
    print(row)
print(f"\n总计 {sum(sum(cm))} 个验证样本")

# ---- 找出最容易混淆的样本 ----
print("\n=== 混淆分析 ===")
for i in range(num_classes):
    for j in range(num_classes):
        if i != j and cm[i][j] > 0:
            print(f"  {train_full_dataset.classes[i]} → {train_full_dataset.classes[j]}: {cm[i][j]} 个误分类 "
                  f"({100*cm[i][j]/cm[i].sum():.1f}% of {train_full_dataset.classes[i]})")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(val_accuracies, label='Val Accuracy')
plt.plot(val_f1_scores, label='Val F1-Macro')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.legend()

plt.tight_layout()
plt.show()
