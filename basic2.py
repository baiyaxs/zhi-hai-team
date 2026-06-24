import os  # 文件/路径检查
import torch  # 核心PyTorch
import torch.nn as nn  # 神经网络模块
import torch.nn.functional as F  # 函数式接口
import torch.optim as optim  # 优化器
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler  # 数据加载/划分
from torchvision import datasets, transforms, models  # 视觉数据/模型
import matplotlib.pyplot as plt  # 可视化
from tqdm import tqdm  # 进度条
from sklearn.metrics import f1_score  # F1-score 计算
from collections import Counter  # 样本权重计算
from datetime import datetime  # 时间戳


# ========== Focal Loss 实现 ==========
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma  # 聚焦参数，调节易分类样本的权重衰减
        self.reduction = reduction
        self.alpha = alpha  # 类别权重，如果为None则不使用
        
    def forward(self, inputs, targets):
        # inputs: [batch_size, num_classes] 模型输出的logits
        # targets: [batch_size] 真实标签
        
        # 计算 softmax 概率
        prob = F.softmax(inputs, dim=1)
        log_prob = F.log_softmax(inputs, dim=1)
        
        # 获取真实标签对应的概率
        batch_size = inputs.size(0)
        one_hot = torch.zeros_like(inputs).scatter(1, targets.view(-1, 1), 1)
        pt = prob * one_hot
        pt = pt.sum(dim=1)  # [batch_size]
        
        # 计算 Focal Loss
        if self.alpha is not None:
            # 使用类别权重
            at = self.alpha.gather(0, targets)
            loss = -at * (1 - pt) ** self.gamma * log_prob.gather(1, targets.view(-1, 1)).view(-1)
        else:
            # 不使用类别权重
            loss = -(1 - pt) ** self.gamma * log_prob.gather(1, targets.view(-1, 1)).view(-1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

# 设备（优先CUDA，否则CPU）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 创建 goodmodels 文件夹（如果不存在）
goodmodels_dir = 'goodmodels'
if not os.path.exists(goodmodels_dir):
    os.makedirs(goodmodels_dir)
    print(f"创建模型保存目录: {goodmodels_dir}/")

# ========== 数据增强优化 ==========
# 训练集数据增强（适度增强）
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    transforms.RandomRotation(10),  # 减少旋转角度
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),  # 减少颜色抖动
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 验证集不使用数据增强
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据目录（按类别子文件夹）
data_dir = 'datasets'

# 读取数据（训练集和验证集使用不同transform）
train_full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
val_full_dataset = datasets.ImageFolder(root=data_dir, transform=val_transform)

# 类别统计
num_classes = len(train_full_dataset.classes)
print(f"Number of classes: {num_classes}")
print(f"Classes: {train_full_dataset.classes}")

# 训练/验证拆分（80%/20%）
train_size = int(0.8 * len(train_full_dataset))
val_size = len(train_full_dataset) - train_size
train_dataset, _ = random_split(train_full_dataset, [train_size, val_size])
_, val_dataset = random_split(val_full_dataset, [train_size, val_size])

# 平衡采样，减轻类别不均衡影响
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

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, sampler=train_sampler, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

# ========== 模型选择 ==========
# 使用较小的模型 EfficientNet-B0（更容易收敛）
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, num_classes)

# # 可选：更大的模型
# from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
# model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
# num_ftrs = model.classifier[1].in_features
# model.classifier[1] = nn.Linear(num_ftrs, num_classes)

model = model.to(device)

# ========== 加载已有模型继续训练 ==========
checkpoint_path = 'weather_model.pth'
start_epoch = 0
best_f1 = 0.0  # 记录最佳F1分数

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

# 冻结 backbone
for param in model.features.parameters():
    param.requires_grad = False

# ========== 优化器和损失函数调整 ==========
# 计算类别权重（针对类别不平衡）
total_samples = sum(label_counts.values())
alpha = torch.tensor([total_samples / (num_classes * label_counts.get(i, 1)) for i in range(num_classes)]).to(device)
print("\nFocal Loss 类别权重:")
for i, class_name in enumerate(train_full_dataset.classes):
    print(f"  {class_name}: {alpha[i]:.4f}")

# 使用 Focal Loss
criterion = FocalLoss(alpha=alpha, gamma=2.0)  # gamma=2 是常用值
print("\n使用 Focal Loss (gamma=2.0) 处理类别不平衡")

optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4, weight_decay=0.001)  # 降低学习率和正则化

# 学习率调度器
num_epochs = 30
freeze_epochs = 3  # 增加warm-up轮数
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

# 如果从已有模型继续
if start_epoch > 0:
    print("解冻所有层，使用更低学习率继续训练...")
    for param in model.features.parameters():
        param.requires_grad = True
    optimizer = optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs - start_epoch)
    freeze_epochs = num_epochs

# 记录训练过程
train_losses = []
val_losses = []
val_accuracies = []
val_f1_scores = []

for epoch in range(start_epoch, num_epochs):
    model.train()
    running_loss = 0.0
    
    # 解冻backbone
    if epoch == freeze_epochs:
        print(f"Epoch {epoch+1}: 解冻backbone，使用更低学习率微调")
        for param in model.features.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.001)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs - epoch)

    for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} Train'):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    scheduler.step()
    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # 验证
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} Val'):
            images, labels = images.to(device), labels.to(device)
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

    # 保存最佳模型
    if f1_macro > best_f1:
        best_f1 = f1_macro
        torch.save(model.state_dict(), 'best_weather_model.pth')
        print(f"★ 新的最佳模型！F1-Macro: {best_f1:.4f}")

    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, '
          f'Val Accuracy: {accuracy:.2f}%, F1-Macro: {f1_macro:.4f}, F1-Weighted: {f1_weighted:.4f}')

# 保存当前工作模型
torch.save(model.state_dict(), 'weather_model.pth')
print("\n当前模型已保存为 weather_model.pth")

# ========== 保存到 goodmodels ==========
print("\n" + "="*50)
print("训练完成！")
print(f"最佳 F1-Macro: {best_f1:.4f}")
print("="*50)

save_choice = input("是否将此模型保存到 goodmodels 目录？(y/n): ").strip().lower()

if save_choice == 'y':
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_f1 = f1_score(all_labels, all_preds, average='macro')
    save_name = f"weather_model_{timestamp}_epoch{num_epochs}_f1_{final_f1:.4f}.pth"
    save_path = os.path.join(goodmodels_dir, save_name)
    torch.save(model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")
    
    print(f"\n当前 goodmodels 目录中的模型：")
    models_list = sorted(os.listdir(goodmodels_dir))
    for i, model_file in enumerate(models_list, 1):
        print(f"  {i}. {model_file}")
else:
    print("模型未保存到 goodmodels 目录。")

# 最终评估
print("\n=== Final Evaluation on Validation Set ===")
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in tqdm(val_loader, desc='Final Evaluation'):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = 100 * sum(1 for p, l in zip(all_preds, all_labels) if p == l) / len(all_labels)
f1_macro = f1_score(all_labels, all_preds, average='macro')
f1_weighted = f1_score(all_labels, all_preds, average='weighted')

print(f'Final Accuracy: {accuracy:.2f}%')
print(f'Final F1-Macro: {f1_macro:.4f}')
print(f'Final F1-Weighted: {f1_weighted:.4f}')

# 每个类别F1-score
print("\n=== Per-class F1-score ===")
f1_per_class = f1_score(all_labels, all_preds, average=None)
for i, class_name in enumerate(train_full_dataset.classes):
    print(f'{class_name}: {f1_per_class[i]:.4f}')

# 绘制训练曲线（可选）
'''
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
'''
