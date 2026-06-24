import os
import sys
import argparse
import time
import torch
import torch.nn as nn
from torchvision import transforms

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ImageNet normalization used in training
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_classifier_key(state_dict):
    """Find the classification head weight key in state_dict.

    Handles both old `Linear` and new `Sequential(..., Linear)` heads.
    For Sequential heads, returns the LAST Linear's weight (which maps to num_classes).
    """
    candidates = []
    for key in state_dict.keys():
        if 'classifier' in key and 'weight' in key:
            candidates.append(key)
    if candidates:
        # For Sequential heads: sort by numeric index, pick last (output layer)
        # For plain Linear: only one key anyway
        candidates.sort(key=lambda k: [int(x) for x in k.replace('classifier.', '').split('.') if x.isdigit()])
        return candidates[-1]
    # Fallback: fc.weight for ShuffleNet
    if 'fc.weight' in state_dict:
        return 'fc.weight'
    return None


def infer_num_classes(state_dict):
    """Infer number of classes from the classifier/fc weight shape."""
    key = get_classifier_key(state_dict)
    if key is None:
        raise ValueError("Cannot find classifier weight in state_dict. Specify --num-classes manually.")
    return state_dict[key].shape[0]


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
    """Build a fresh model with the specified backbone and number of classes."""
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


def load_model(checkpoint_path, backbone, num_classes=None):
    """Load a trained model from checkpoint."""
    state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)

    if num_classes is None:
        num_classes = infer_num_classes(state_dict)

    print(f"Backbone: {backbone}, Num classes: {num_classes}")

    model = build_model(backbone, num_classes)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model, num_classes


def get_dummy_input(batch_size=1):
    """Create a dummy input tensor with the correct normalization."""
    return torch.randn(batch_size, 3, 224, 224).to(DEVICE)


# ---------------------------------------------------------------------------
#  ONNX export
# ---------------------------------------------------------------------------

def export_onnx(model, num_classes, output_path, opset=17, dynamic_batch=True):
    model.eval()
    dummy_input = get_dummy_input(1)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        }

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"ONNX model saved to: {output_path} ({size_mb:.2f} MB)")
    return output_path


# ---------------------------------------------------------------------------
#  FP16 / BF16 precision conversion
# ---------------------------------------------------------------------------

def export_half_precision(model, dtype, output_path):
    """Convert model to FP16 or BF16 and save state_dict.

    Preserves integer/bool buffers (e.g. num_batches_tracked) as-is,
    since converting them to half precision corrupts their values.
    """
    if dtype == 'fp16':
        torch_dtype = torch.float16
        label = 'FP16'
    elif dtype == 'bf16':
        torch_dtype = torch.bfloat16
        label = 'BF16'
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    half_state = {}
    for k, v in model.state_dict().items():
        if v.dtype in (torch.int64, torch.int32, torch.bool):
            half_state[k] = v.clone()
        else:
            half_state[k] = v.to(torch_dtype)

    torch.save(half_state, output_path)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"{label} model saved to: {output_path} ({size_mb:.2f} MB)")
    return output_path


# ---------------------------------------------------------------------------
#  INT8 dynamic quantization
# ---------------------------------------------------------------------------

def export_int8_dynamic(model, num_classes, backbone, output_path):
    """Apply dynamic quantization to Linear layers and save."""
    # Dynamic quantization only works on CPU
    model.eval()
    cpu_model = model.to('cpu')
    quantized = torch.quantization.quantize_dynamic(
        cpu_model,
        {nn.Linear},
        dtype=torch.qint8,
    )

    torch.save(quantized.state_dict(), output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"INT8 quantized model saved to: {output_path} ({size_mb:.2f} MB)")
    return output_path


# ---------------------------------------------------------------------------
#  TensorRT (via torch_tensorrt or ONNX → trtexec)
# ---------------------------------------------------------------------------

def export_tensorrt(model, num_classes, backbone, output_path, onnx_path=None):
    """Export to TensorRT. Tries torch_tensorrt first, falls back to ONNX path."""
    try:
        import torch_tensorrt
        _HAS_TORCH_TRT = True
    except ImportError:
        _HAS_TORCH_TRT = False

    if _HAS_TORCH_TRT and DEVICE.type == 'cuda':
        print("Using torch_tensorrt for direct compilation...")
        model.eval()
        dummy_input = get_dummy_input(1)

        trt_model = torch_tensorrt.compile(
            model,
            inputs=[torch_tensorrt.Input(
                min_shape=(1, 3, 224, 224),
                opt_shape=(8, 3, 224, 224),
                max_shape=(32, 3, 224, 224),
            )],
            enabled_precisions={torch.float, torch.half},
        )

        torch.jit.save(trt_model, output_path)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"TensorRT engine saved to: {output_path} ({size_mb:.2f} MB)")
        return output_path
    else:
        # Fallback: export ONNX and instruct user to use trtexec
        if onnx_path is None:
            onnx_path = output_path.replace('.trt', '.onnx')
            if not os.path.exists(onnx_path):
                onnx_path = 'weather_model.onnx'
            if not os.path.exists(onnx_path):
                print("No ONNX model found, exporting first...")
                export_onnx(model, num_classes, onnx_path)

        print(f"\nTensorRT direct API not available.")
        print(f"Convert ONNX to TensorRT using trtexec:")
        print(f"")
        print(f"  # FP16 engine (recommended):")
        print(f"  trtexec --onnx={onnx_path} --saveEngine=weather_model_fp16.trt --fp16")
        print(f"")
        print(f"  # INT8 engine (needs calibration):")
        print(f"  trtexec --onnx={onnx_path} --saveEngine=weather_model_int8.trt --int8")
        print(f"")
        print(f"  # FP32 engine:")
        print(f"  trtexec --onnx={onnx_path} --saveEngine=weather_model_fp32.trt")
        return onnx_path


# ---------------------------------------------------------------------------
#  Verification
# ---------------------------------------------------------------------------

def verify_onnx(onnx_path, torch_model):
    """Compare ONNX Runtime output with PyTorch model output."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed, skipping ONNX verification.")
        return

    # Use CPU and fixed seed for deterministic comparison
    torch.manual_seed(42)
    dummy = torch.randn(1, 3, 224, 224)

    # PyTorch forward on CPU
    torch_model.eval()
    cpu_model = torch_model.to('cpu')
    with torch.no_grad():
        torch_out = cpu_model(dummy).numpy()
    torch_model.to(DEVICE)

    # ONNX Runtime forward
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    ort_out = session.run(None, {'input': dummy.numpy()})[0]

    diff = float(abs(torch_out - ort_out).max())
    torch_cls = int(torch_out.argmax())
    ort_cls = int(ort_out.argmax())
    print(f"ONNX verification — max logit diff: {diff:.6f}, "
          f"PyTorch pred: {torch_cls}, ONNX pred: {ort_cls}, "
          f"match: {torch_cls == ort_cls}")
    if diff > 1.0:
        print("WARNING: large discrepancy between PyTorch and ONNX outputs!")

    return diff


def verify_precision(original_model, converted_path, dtype, num_classes, backbone):
    """Verify FP16/BF16 converted model vs original (both on CPU to isolate precision effects)."""
    torch_dtype = torch.float16 if dtype == 'fp16' else torch.bfloat16

    conv_model = build_model(backbone, num_classes)
    state = torch.load(converted_path, map_location='cpu', weights_only=True)
    conv_model.load_state_dict(state)
    conv_model = conv_model.to(torch_dtype)
    conv_model.eval()

    torch.manual_seed(42)
    dummy = torch.randn(1, 3, 224, 224)

    cpu_model = original_model.to('cpu')
    cpu_model.eval()
    with torch.no_grad():
        ref_out = cpu_model(dummy)
        conv_out = conv_model(dummy.to(torch_dtype)).float()

    diff = float(abs(ref_out - conv_out).max())
    ref_cls = int(ref_out.argmax())
    conv_cls = int(conv_out.argmax())
    print(f"{dtype.upper()} verification — max logit diff: {diff:.6f}, "
          f"FP32 pred: {ref_cls}, {dtype.upper()} pred: {conv_cls}, "
          f"match: {ref_cls == conv_cls}")
    if not (ref_cls == conv_cls):
        print(f"  Note: prediction mismatch — {dtype.upper()} may lose accuracy on this model.")

    original_model.to(DEVICE)
    return diff


def verify_int8(original_model, quantized_path, num_classes, backbone):
    """Verify INT8 quantized model output vs original."""
    # Dynamic quantization only works on CPU
    quantized = build_model(backbone, num_classes)
    quantized = torch.quantization.quantize_dynamic(
        quantized,
        {nn.Linear},
        dtype=torch.qint8,
    )
    state = torch.load(quantized_path, map_location='cpu', weights_only=True)
    quantized.load_state_dict(state)
    quantized.eval()

    torch.manual_seed(42)
    dummy = torch.randn(1, 3, 224, 224)

    cpu_model = original_model.to('cpu')
    cpu_model.eval()
    with torch.no_grad():
        ref_out = cpu_model(dummy)
        q_out = quantized(dummy)

    diff = float(abs(ref_out - q_out).max())
    ref_cls = int(ref_out.argmax())
    q_cls = int(q_out.argmax())
    print(f"INT8 verification — max logit diff: {diff:.6f}, "
          f"PyTorch pred: {ref_cls}, INT8 pred: {q_cls}, "
          f"match: {ref_cls == q_cls}")
    original_model.to(DEVICE)
    return diff


def verify_speed(original_model, converted_model, label, num_runs=100):
    """Benchmark inference speed."""
    original_model.eval()
    converted_model.eval()

    dummy = torch.randn(1, 3, 224, 224)

    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = original_model(dummy.to(DEVICE))
            _ = converted_model(dummy.to(DEVICE))

    # Timed runs
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            _ = original_model(dummy.to(DEVICE))
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    t_orig = (time.time() - t0) / num_runs * 1000

    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            _ = converted_model(dummy.to(DEVICE))
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    t_conv = (time.time() - t0) / num_runs * 1000

    print(f"Speed ({label}) — original: {t_orig:.3f}ms, {label}: {t_conv:.3f}ms, "
          f"speedup: {t_orig/t_conv:.2f}x" if t_conv < t_orig else
          f"slowdown: {t_conv/t_orig:.2f}x")
    return t_orig, t_conv


# ---------------------------------------------------------------------------
#  Main CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Weather Classifier Model Export Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python export.py --to onnx
  python export.py --to fp16
  python export.py --to bf16
  python export.py --to int8
  python export.py --to tensorrt
  python export.py --to all
  python export.py --to onnx --input best_weather_model.pth --backbone efficientnet_b0
        """,
    )

    parser.add_argument('--to', type=str, required=True,
                        choices=['onnx', 'fp16', 'bf16', 'int8', 'tensorrt', 'all'],
                        help='Export target format(s)')
    parser.add_argument('--input', type=str, default='best_weather_model.pth',
                        help='Input PyTorch checkpoint (default: best_weather_model.pth)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path (auto-generated if not set)')
    parser.add_argument('--backbone', type=str, default='efficientnet_b0',
                        choices=['efficientnet_b0', 'efficientnet_b2', 'mobilenet_v3_large',
                                 'shufflenet_v2', 'ghostnet'],
                        help='Model backbone (default: efficientnet_b0)')
    parser.add_argument('--num-classes', type=int, default=None,
                        help='Number of classes (auto-detected from checkpoint)')
    parser.add_argument('--opset', type=int, default=17,
                        help='ONNX opset version (default: 17)')
    parser.add_argument('--verify', action='store_true', default=True,
                        help='Verify exported model output (default: True)')
    parser.add_argument('--no-verify', action='store_false', dest='verify',
                        help='Skip verification')
    parser.add_argument('--benchmark', action='store_true', default=False,
                        help='Run inference speed benchmark')

    args = parser.parse_args()

    # Determine targets
    targets = ['onnx', 'fp16', 'bf16', 'int8', 'tensorrt'] if args.to == 'all' else [args.to]

    # Load model
    print(f"Loading model from: {args.input}")
    if not os.path.exists(args.input):
        print(f"ERROR: Checkpoint not found: {args.input}")
        sys.exit(1)

    model, num_classes = load_model(args.input, args.backbone, args.num_classes)

    original_size = os.path.getsize(args.input) / (1024 * 1024)
    print(f"Original model size: {original_size:.2f} MB")
    print(f"Device: {DEVICE}")
    print()

    summary = []

    for target in targets:
        print(f"{'='*60}")
        print(f"  Exporting: {target}")
        print(f"{'='*60}")

        base = os.path.splitext(args.input)[0]  # e.g. best_weather_model

        if target == 'onnx':
            out = args.output or f'{base}.onnx'
            export_onnx(model, num_classes, out, opset=args.opset)
            if args.verify:
                verify_onnx(out, model)
            summary.append(('ONNX', out, os.path.getsize(out) / (1024 * 1024)))

        elif target == 'fp16':
            out = args.output or f'{base}_fp16.pth'
            export_half_precision(model, 'fp16', out)
            if args.verify:
                verify_precision(model, out, 'fp16', num_classes, args.backbone)
            summary.append(('FP16', out, os.path.getsize(out) / (1024 * 1024)))

        elif target == 'bf16':
            out = args.output or f'{base}_bf16.pth'
            export_half_precision(model, 'bf16', out)
            if args.verify:
                verify_precision(model, out, 'bf16', num_classes, args.backbone)
            summary.append(('BF16', out, os.path.getsize(out) / (1024 * 1024)))

        elif target == 'int8':
            out = args.output or f'{base}_int8.pth'
            export_int8_dynamic(model, num_classes, args.backbone, out)
            if args.verify:
                verify_int8(model, out, num_classes, args.backbone)
            summary.append(('INT8', out, os.path.getsize(out) / (1024 * 1024)))

        elif target == 'tensorrt':
            out = args.output or f'{base}.trt'
            export_tensorrt(model, num_classes, args.backbone, out)
            summary.append(('TensorRT', out, 0))

        print()

    # Summary
    print(f"{'='*60}")
    print("  Export Summary")
    print(f"{'='*60}")
    print(f"  {'Format':<12} {'File':<45} {'Size (MB)'}")
    print(f"  {'-'*12} {'-'*45} {'-'*10}")
    print(f"  {'Original':<12} {args.input:<45} {original_size:.2f}")
    for fmt, path, size in summary:
        print(f"  {fmt:<12} {path:<45} {size:.2f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
