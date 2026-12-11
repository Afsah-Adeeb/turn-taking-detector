"""Speed test on CPU with 1 thread (= cost of one decision on one server core).

Measures each stage separately (profile first, then optimise):
  audio -> log-mel (numpy) | model in PyTorch | model in ONNX Runtime FP32 | ONNX Runtime INT8 (quantized)
Also checks the INT8 model is still accurate on the test set.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quant_pre_process, quantize_static)
from sklearn.metrics import roc_auc_score

from features import WIN, log_mel
from model import TurnDetector
from train import load

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
RUNS = 300


def median_ms(fn, *args):
    for _ in range(20):          # warm-up
        fn(*args)
    times = []
    for _ in range(RUNS):
        t = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 3)


def run_torch(model, x):
    with torch.inference_mode():
        return model(x)


def run_onnx(sess, x):
    return sess.run(None, {"logmel": x})[0]


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def probs(sess, X):
    out = []
    for i in range(0, len(X), 256):
        out.append(run_onnx(sess, X[i:i + 256]))
    return 1 / (1 + np.exp(-np.concatenate(out)))


class Calibration(CalibrationDataReader):
    """Feeds real training windows so INT8 learns the real value ranges."""

    def __init__(self, X):
        self.items = iter([{"logmel": X[i:i + 1]} for i in range(len(X))])

    def get_next(self):
        return next(self.items, None)


def main():
    torch.set_num_threads(1)
    model = TurnDetector()
    model.load_state_dict(torch.load(MODELS / "best.pt", map_location="cpu"))
    model.eval()

    Xte, yte = load("test")
    Xte, y = Xte.numpy(), yte.numpy()
    Xtr, _ = load("train")
    pick = np.sort(np.random.default_rng(0).choice(len(Xtr), 300, replace=False))
    calib = Xtr[pick].numpy()

    # Any audio of the right length works for timing (FFT and convolutions cost the same for any content)
    window = (0.05 * np.random.default_rng(0).standard_normal(WIN)).astype(np.float32)
    x1 = log_mel(window)[None]                      # (1, 64, frames)

    # 1) Export to ONNX (a portable graph that fast runtimes can execute)
    fp32_path = MODELS / "turn_detector.onnx"
    torch.onnx.export(model, torch.from_numpy(x1), str(fp32_path), input_names=["logmel"],
                      output_names=["logit"], opset_version=17, dynamo=False,
                      dynamic_axes={"logmel": {0: "batch"}, "logit": {0: "batch"}})

    # 2) INT8 static quantization: weights + activations stored as 8-bit integers
    prep_path = MODELS / "turn_detector_prep.onnx"
    int8_path = MODELS / "turn_detector_int8.onnx"
    quant_pre_process(str(fp32_path), str(prep_path))
    quantize_static(str(prep_path), str(int8_path), Calibration(calib), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)

    s32, s8 = session(fp32_path), session(int8_path)
    with torch.inference_mode():
        torch_logit = model(torch.from_numpy(Xte[:256].copy())).numpy()
    export_diff = float(np.abs(torch_logit - run_onnx(s32, Xte[:256])).max())

    p32, p8 = probs(s32, Xte), probs(s8, Xte)
    t_feat = median_ms(log_mel, window)
    t_torch = median_ms(run_torch, model, torch.from_numpy(x1))
    t_fp32 = median_ms(run_onnx, s32, x1)
    t_int8 = median_ms(run_onnx, s8, x1)

    result = {
        "setup": "CPU i5-10300H, 1 thread, batch 1, median of 300 runs",
        "params": sum(p.numel() for p in model.parameters()),
        "ms": {"log_mel_features": t_feat, "pytorch_fp32": t_torch, "onnx_fp32": t_fp32, "onnx_int8": t_int8},
        "size_kb": {"pytorch_fp32": round((MODELS / "best.pt").stat().st_size / 1024),
                    "onnx_fp32": round(fp32_path.stat().st_size / 1024),
                    "onnx_int8": round(int8_path.stat().st_size / 1024)},
        "test_auc": {"onnx_fp32": round(roc_auc_score(y, p32), 4), "onnx_int8": round(roc_auc_score(y, p8), 4)},
        "test_acc": {"onnx_fp32": round(float(np.mean((p32 >= 0.5) == (y == 1))), 4),
                     "onnx_int8": round(float(np.mean((p8 >= 0.5) == (y == 1))), 4)},
        "max_logit_diff_pytorch_vs_onnx": export_diff,
        "decisions_per_sec_per_core_fp32": round(1000 / (t_feat + t_fp32)),
        "decisions_per_sec_per_core_int8": round(1000 / (t_feat + t_int8)),
    }
    (ROOT / "results" / "bench.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
