"""
infer_multilabel.py
使用训练好的多标签模型对图片进行推理。

用法:
  # 对单张图片预测
  python infer_multilabel.py --image path/to/image.jpg

  # 对整个 weather_attribute 测试集批量推理
  python infer_multilabel.py --testset

  # 指定模型路径
  python infer_multilabel.py --model best_multilabel_weather.pth --image test.jpg
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, hamming_loss

from train_multilabel import (
    MultiLabelWeatherDataset, CLASSES, NUM_CLASSES,
    make_classifier_head, build_model, DEVICE,
    IMAGES_DIR, ATTRS_DIR
)


def load_model(model_path):
    """加载训练好的多标签模型"""
    model = build_model(NUM_CLASSES).to(DEVICE)
    ckpt = torch.load(model_path, map_location=DEVICE)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model


def predict_single_image(model, image_path, transform, threshold=0.5):
    """对单张图片进行多标签预测"""
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    # 阈值判定
    preds = (probs >= threshold).astype(np.float32)
    # 确保至少预测一个
    if preds.sum() == 0:
        preds[probs.argmax()] = 1.0

    results = []
    for i, cls in enumerate(CLASSES):
        results.append({
            'class': cls,
            'probability': float(probs[i]),
            'predicted': bool(preds[i])
        })

    # 按概率排序
    results.sort(key=lambda x: x['probability'], reverse=True)

    print(f"\n{'='*50}")
    print(f"  预测结果: {image_path}")
    print(f"{'='*50}")
    print(f"  {'类别':<12} {'概率':>8}  {'预测':>6}")
    print(f"  {'-'*12} {'-'*8}  {'-'*6}")
    for r in results:
        mark = '✓' if r['predicted'] else ''
        print(f"  {r['class']:<12} {r['probability']:>7.4f}  {mark:>6}")

    predicted_labels = [r['class'] for r in results if r['predicted']]
    print(f"\n  预测标签: {'+'.join(predicted_labels) if predicted_labels else '无'}")

    return results


def evaluate_testset(model, threshold=0.5):
    """在 weather_attribute 全部数据上评估"""
    transform = transforms.Compose([
        transforms.Resize((320, 320)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    ])

    dataset = MultiLabelWeatherDataset(IMAGES_DIR, ATTRS_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Inference'):
            images = images.to(DEVICE)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # 不同阈值
    for th in [0.3, 0.4, 0.5, 0.6]:
        preds = (all_probs >= th).astype(np.float32)
        for i in range(len(preds)):
            if preds[i].sum() == 0:
                preds[i][all_probs[i].argmax()] = 1.0

        f1_m = f1_score(all_labels, preds, average='macro', zero_division=0)
        f1_mi = f1_score(all_labels, preds, average='micro', zero_division=0)
        f1_s = f1_score(all_labels, preds, average='samples', zero_division=0)
        hl = hamming_loss(all_labels, preds)
        exact = (preds == all_labels).all(axis=1).mean()

        print(f"\n  阈值={th}: "
              f"F1-Macro={f1_m:.4f}  F1-Micro={f1_mi:.4f}  "
              f"F1-Samples={f1_s:.4f}  Hamming={hl:.4f}  Exact={exact:.4f}")

    return all_probs, all_labels


def main():
    parser = argparse.ArgumentParser(description='多标签天气属性推理')
    parser.add_argument('--model', type=str, default='best_multilabel_weather.pth',
                       help='模型路径')
    parser.add_argument('--image', type=str, default=None,
                       help='单张图片路径')
    parser.add_argument('--testset', action='store_true',
                       help='对整个 weather_attribute 测试集评估')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='判定阈值 (默认 0.5)')
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"错误: 模型文件不存在: {args.model}")
        print("请先运行 train_multilabel.py 训练模型")
        return

    print(f"加载模型: {args.model}")
    model = load_model(args.model)
    print(f"设备: {DEVICE}")

    if args.image:
        transform = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        predict_single_image(model, args.image, transform, args.threshold)

    elif args.testset:
        print("评估 weather_attribute 全部数据...")
        evaluate_testset(model, args.threshold)

    else:
        print("请指定 --image 或 --testset")
        print("示例: python infer_multilabel.py --image test.jpg")
        print("示例: python infer_multilabel.py --testset")


if __name__ == '__main__':
    main()
