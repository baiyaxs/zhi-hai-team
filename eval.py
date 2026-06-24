import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_classifier_head(in_features, num_classes, dropout=0.3):
    """匹配 learning.py 的 MLP 分类头"""
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(dropout),
        nn.Linear(512, num_classes)
    )


def build_model(backbone, num_classes):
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
    elif backbone == 'shufflenet_v2':
        from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
        model = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
        num_ftrs = model.fc.in_features
        model.fc = make_classifier_head(num_ftrs, num_classes)
    elif backbone == 'ghostnet':
        from torchvision.models import ghostnet_100, GhostNet_Weights
        model = ghostnet_100(weights=GhostNet_Weights.IMAGENET1K_V1)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = make_classifier_head(num_ftrs, num_classes)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return model


def get_test_loader(data_dir, test_ratio=0.2, batch_size=32, seed=42):
    """Create a fixed test split from the dataset."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)

    generator = torch.Generator().manual_seed(seed)
    test_size = int(test_ratio * len(full_dataset))
    train_size = len(full_dataset) - test_size
    _, test_dataset = random_split(full_dataset, [train_size, test_size], generator=generator)

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return test_loader, full_dataset.classes


def infer_pytorch(model, test_loader, device, desc="PyTorch FP32"):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=desc):
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return all_preds, all_labels


def infer_onnx(onnx_path, test_loader, desc="ONNX"):
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed, skipping ONNX eval.")
        return None, None

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    all_preds, all_labels = [], []
    for images, labels in tqdm(test_loader, desc=desc):
        ort_out = session.run(None, {'input': images.numpy()})[0]
        preds = ort_out.argmax(axis=1)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
    return all_preds, all_labels


def infer_half_precision(checkpoint_path, backbone, num_classes, dtype_str, test_loader, desc):
    torch_dtype = torch.float16 if dtype_str == 'fp16' else torch.bfloat16

    model = build_model(backbone, num_classes)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model = model.to(torch_dtype).to(DEVICE)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=desc):
            images = images.to(DEVICE).to(torch_dtype)
            outputs = model(images).float()
            _, preds = torch.max(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return all_preds, all_labels


def infer_int8(checkpoint_path, backbone, num_classes, test_loader, desc="INT8"):
    model = build_model(backbone, num_classes)
    model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=desc):
            outputs = model(images)
            _, preds = torch.max(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    return all_preds, all_labels


def compute_metrics(preds, labels, class_names=None):
    if preds is None or labels is None:
        return None
    acc = accuracy_score(labels, preds)
    f1_m = f1_score(labels, preds, average='macro')
    f1_w = f1_score(labels, preds, average='weighted')
    return {'accuracy': acc, 'f1_macro': f1_m, 'f1_weighted': f1_w}


def print_per_class(preds, labels, class_names, title="Per-class F1"):
    f1_per = f1_score(labels, preds, average=None)
    print(f"\n  {title}:")
    for i, name in enumerate(class_names):
        marker = " <<<" if f1_per[i] < 0.5 else ""
        print(f"    {name:<12} {f1_per[i]:.4f}{marker}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate exported models on test set')
    parser.add_argument('--data', type=str, default='datasets', help='Dataset directory')
    parser.add_argument('--test-ratio', type=float, default=0.2, help='Test split ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for split')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--backbone', type=str, default='efficientnet_b0',
                        choices=['efficientnet_b0', 'efficientnet_b2', 'mobilenet_v3_large',
                                 'shufflenet_v2', 'ghostnet'])
    parser.add_argument('--num-classes', type=int, default=None, help='Auto-detected if not set')
    parser.add_argument('--base', type=str, default='best_weather_model',
                        help='Base name for model files')
    parser.add_argument('--skip', nargs='*', default=[],
                        choices=['fp16', 'bf16', 'int8', 'onnx'],
                        help='Skip specific formats')
    args = parser.parse_args()

    # Dataset classes
    tmp_dataset = datasets.ImageFolder(root=args.data, transform=transforms.ToTensor())
    class_names = tmp_dataset.classes
    num_classes = args.num_classes or len(class_names)
    print(f"Dataset: {args.data}")
    print(f"Classes: {class_names} ({num_classes})")
    print(f"Test ratio: {args.test_ratio}, Seed: {args.seed}")
    print(f"Device: {DEVICE}")

    # Create test split once
    test_loader, _ = get_test_loader(args.data, args.test_ratio, args.batch_size, args.seed)
    print(f"Test samples: {len(test_loader.dataset)}")

    # Collect results
    results = {}

    # ---- PyTorch FP32 (baseline) ----
    print(f"\n{'='*60}")
    print("  [1/5] PyTorch FP32 (baseline)")
    print(f"{'='*60}")
    orig_path = f'{args.base}.pth'
    if os.path.exists(orig_path):
        model = build_model(args.backbone, num_classes)
        state = torch.load(orig_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
        model.to(DEVICE)
        preds, labels = infer_pytorch(model, test_loader, DEVICE, "PyTorch FP32")
        results['PyTorch FP32'] = compute_metrics(preds, labels)
        print(f"  Accuracy: {results['PyTorch FP32']['accuracy']*100:.2f}%")
        print(f"  F1-Macro: {results['PyTorch FP32']['f1_macro']:.4f}")
        print(f"  F1-Weighted: {results['PyTorch FP32']['f1_weighted']:.4f}")
        print_per_class(preds, labels, class_names)
    else:
        print(f"  SKIP: {orig_path} not found")

    # ---- ONNX ----
    print(f"\n{'='*60}")
    print("  [2/5] ONNX Runtime")
    print(f"{'='*60}")
    if 'onnx' not in args.skip:
        onnx_path = f'{args.base}.onnx'
        if os.path.exists(onnx_path):
            t0 = time.time()
            preds, labels = infer_onnx(onnx_path, test_loader, "ONNX")
            t_elapsed = time.time() - t0
            results['ONNX'] = compute_metrics(preds, labels)
            print(f"  Accuracy: {results['ONNX']['accuracy']*100:.2f}%")
            print(f"  F1-Macro: {results['ONNX']['f1_macro']:.4f}")
            print(f"  F1-Weighted: {results['ONNX']['f1_weighted']:.4f}")
            print(f"  Time: {t_elapsed:.2f}s")
            print_per_class(preds, labels, class_names)
        else:
            print(f"  SKIP: {onnx_path} not found. Run: python export.py --to onnx")
    else:
        print("  SKIP: --skip onnx")

    # ---- FP16 ----
    print(f"\n{'='*60}")
    print("  [3/5] FP16 Half Precision")
    print(f"{'='*60}")
    if 'fp16' not in args.skip:
        fp16_path = f'{args.base}_fp16.pth'
        if os.path.exists(fp16_path):
            preds, labels = infer_half_precision(
                fp16_path, args.backbone, num_classes, 'fp16', test_loader, "FP16")
            results['FP16'] = compute_metrics(preds, labels)
            print(f"  Accuracy: {results['FP16']['accuracy']*100:.2f}%")
            print(f"  F1-Macro: {results['FP16']['f1_macro']:.4f}")
            print(f"  F1-Weighted: {results['FP16']['f1_weighted']:.4f}")
            print_per_class(preds, labels, class_names)
        else:
            print(f"  SKIP: {fp16_path} not found. Run: python export.py --to fp16")
    else:
        print("  SKIP: --skip fp16")

    # ---- BF16 ----
    print(f"\n{'='*60}")
    print("  [4/5] BF16 Half Precision")
    print(f"{'='*60}")
    if 'bf16' not in args.skip:
        bf16_path = f'{args.base}_bf16.pth'
        if os.path.exists(bf16_path):
            preds, labels = infer_half_precision(
                bf16_path, args.backbone, num_classes, 'bf16', test_loader, "BF16")
            results['BF16'] = compute_metrics(preds, labels)
            print(f"  Accuracy: {results['BF16']['accuracy']*100:.2f}%")
            print(f"  F1-Macro: {results['BF16']['f1_macro']:.4f}")
            print(f"  F1-Weighted: {results['BF16']['f1_weighted']:.4f}")
            print_per_class(preds, labels, class_names)
        else:
            print(f"  SKIP: {bf16_path} not found. Run: python export.py --to bf16")
    else:
        print("  SKIP: --skip bf16")

    # ---- INT8 ----
    print(f"\n{'='*60}")
    print("  [5/5] INT8 Dynamic Quantization")
    print(f"{'='*60}")
    if 'int8' not in args.skip:
        int8_path = f'{args.base}_int8.pth'
        if os.path.exists(int8_path):
            preds, labels = infer_int8(int8_path, args.backbone, num_classes, test_loader, "INT8")
            results['INT8'] = compute_metrics(preds, labels)
            print(f"  Accuracy: {results['INT8']['accuracy']*100:.2f}%")
            print(f"  F1-Macro: {results['INT8']['f1_macro']:.4f}")
            print(f"  F1-Weighted: {results['INT8']['f1_weighted']:.4f}")
            print_per_class(preds, labels, class_names)
        else:
            print(f"  SKIP: {int8_path} not found. Run: python export.py --to int8")
    else:
        print("  SKIP: --skip int8")

    # ---- Summary Table ----
    print(f"\n{'='*70}")
    print("  TEST SET EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Format':<16} {'Accuracy':>10} {'F1-Macro':>10} {'F1-Weighted':>12}")
    print(f"  {'-'*16} {'-'*10} {'-'*10} {'-'*12}")
    for fmt, metrics in results.items():
        if metrics:
            print(f"  {fmt:<16} {metrics['accuracy']*100:>9.2f}% {metrics['f1_macro']:>9.4f}  {metrics['f1_weighted']:>9.4f}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
