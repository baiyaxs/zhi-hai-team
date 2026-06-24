import os  # 文件/路径检查
import torch  # 核心PyTorch
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器
from torch.utils.data import DataLoader, random_split  # 数据加载/划分
from torchvision import datasets, transforms, models  # 视觉数据/模型
import matplotlib.pyplot as plt  # 可视化
from tqdm import tqdm  # 进度条
from sklearn.metrics import f1_score  # F1-score 计算

# 设备（优先CUDA，否则CPU）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 预处理：统一大小、Tensor、归一化 + 数据增强
# transform = transforms.Compose([
#     transforms.Resize((224, 224)),  # ResNet标准输入
#     transforms.ToTensor(),  # [0,255] -> [0,1], HWC->CHW
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet预训练标准
# ])

# 改进版：数据增强
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    transforms.RandomRotation(15),  # 随机旋转±15度
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # 颜色抖动
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据目录（按类别子文件夹）
data_dir = 'datasets'

# 读取数据，自动分类标签
dataset = datasets.ImageFolder(root=data_dir, transform=transform)

# 类别统计
num_classes = len(dataset.classes)
print(f"Number of classes: {num_classes}")
print(f"Classes: {dataset.classes}")

# 训练/验证拆分（80%/20%）
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# DataLoader：批次+打乱，优化数据加载（减少num_workers避免shm错误）
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

# 模型：三层卷积（已注释）
# class WeatherCNN(nn.Module):
#     def __init__(self, num_classes=11):
#         super(WeatherCNN,self).__init__()
#         self.conv1 = nn.Conv2d(3,32,kernel_size=3,stride=1,padding=1)
#         self.bn1 = nn.BatchNorm2d(32)
#         self.relu1 = nn.ReLU()
#         self.pool1 = nn.MaxPool2d(kernel_size=2,stride=2)

#         self.conv2 = nn.Conv2d(32,64,kernel_size=3,stride=1,padding=1)
#         self.bn2 = nn.BatchNorm2d(64)
#         self.relu2 = nn.ReLU()
#         self.pool2 = nn.MaxPool2d(kernel_size=2,stride=2)

#         self.conv3 = nn.Conv2d(64,128,kernel_size=3,stride=1,padding=1)
#         self.bn3 = nn.BatchNorm2d(128)
#         self.relu3 = nn.ReLU()
#         self.pool3 = nn.MaxPool2d(kernel_size=2,stride=2)

#         self.fc1 = nn.Linear(128*28*28,512)
#         self.relu4 = nn.ReLU()
#         self.dropout = nn.Dropout(0.5)
#         self.fc2 = nn.Linear(512,num_classes)

#     def forward(self,x):
#         x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
#         x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
#         x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
#         x = x.view(-1,128*28*28)
#         x = self.relu4(self.fc1(x))
#         x = self.dropout(x)
#         x = self.fc2(x)
#         return x
# model=WeatherCNN(num_classes=num_classes).to(device)

# 改进版：使用EfficientNet-B0预训练模型
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

# 冻结前面的层，只训练分类头（可选）
# for param in model.features[:5].parameters():
#     param.requires_grad = False

# 修改最后的分类层
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, num_classes)
model = model.to(device)


# 损失函数与优化器（改进版：标签平滑 + 学习率调度）
# criterion = nn.CrossEntropyLoss()  # 多分类
# optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam优化

# 改进版：标签平滑 + AdamW
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 标签平滑
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)  # AdamW正则

# 学习率调度器：余弦退火
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

# 训练轮次和记录loss（改进版：更多epoch）
num_epochs = 10
# num_epochs = 20  # 增加训练轮次
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    model.train()  # 训练模式
    running_loss = 0.0
    # tqdm显示训练进度
    for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} Train'):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()  # 清零梯度
        outputs = model(images)  # 前向
        loss = criterion(outputs, labels)  # 计算损失
        loss.backward()  # 后向
        optimizer.step()  # 更新参数
        scheduler.step()  # 学习率调度
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # 验证阶段
    model.eval()  # 推理模式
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
            # 收集预测和真实标签用于F1计算
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    accuracy = 100 * correct / total
    
    # 计算F1-score（多分类问题使用macro平均）
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')

    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {accuracy:.2f}%, F1-Macro: {f1_macro:.4f}, F1-Weighted: {f1_weighted:.4f}%')

# 保存模型参数
torch.save(model.state_dict(), 'weather_model.pth')
print("Model saved as weather_model.pth")

# 最终评估：在验证集上计算F1-score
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

# 计算各类指标
accuracy = 100 * sum(1 for p, l in zip(all_preds, all_labels) if p == l) / len(all_labels)
f1_macro = f1_score(all_labels, all_preds, average='macro')
f1_weighted = f1_score(all_labels, all_preds, average='weighted')

print(f'Final Accuracy: {accuracy:.2f}%')
print(f'Final F1-Macro: {f1_macro:.4f}')
print(f'Final F1-Weighted: {f1_weighted:.4f}')

# 输出每个类别的F1-score
print("\n=== Per-class F1-score ===")
f1_per_class = f1_score(all_labels, all_preds, average=None)
for i, class_name in enumerate(dataset.classes):
    print(f'{class_name}: {f1_per_class[i]:.4f}')

'''
# 绘制loss曲线
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
'''
