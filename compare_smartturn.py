"""Compare with Pipecat's Smart Turn v3.2 (production model: Whisper-tiny encoder, ~8M params, int8 ONNX, BSD-2)
on the same test clips.

It is fed two ways:
  - "same cut":  exactly what our model hears (cut 100 ms after the speech stops) -> fair comparison
  - "full clip": the whole clip, the way Pipecat uses it (last 8 s, including all trailing silence)
Also measures its speed on 1 CPU thread.
Note: Smart Turn was trained on the full smart-turn train set (~271k clips); ours on 8.8k clips (3 shards).
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import onnxruntime as ort
from sklearn.metrics import roc_auc_score
from transformers import WhisperFeatureExtractor

from features import SR
from vad import speech_segments

ROOT = Path(__file__).parent
EIGHT_S = 8 * SR


def last_8s(audio):
    """Pipecat's rule: keep the last 8 s, or put zeros at the front if shorter."""
    audio = audio[-EIGHT_S:]
    return np.pad(audio, (EIGHT_S - len(audio), 0))


def scores(y, p):
    return {"n": int(len(y)), "accuracy": round(float(np.mean((p > 0.5) == (y == 1))), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4)}


def main():
    extractor = WhisperFeatureExtractor(chunk_length=8)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ROOT / "models" / "smartturn" / "smart-turn-v3.2-cpu.onnx"), opts,
                                providers=["CPUExecutionProvider"])
    meta = pd.read_csv(ROOT / "data" / "processed" / "meta_test.csv").set_index("id")

    ids, p_cut, p_full, model_ms, feat_ms = [], [], [], [], []
    for path in sorted((ROOT / "data" / "raw" / "smartturn").glob("test-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["id", "audio"]):
            for row in batch.to_pylist():
                if row["id"] not in meta.index:
                    continue
                audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if audio.ndim == 2:
                    audio = audio.mean(axis=1)
                cut = min(len(audio), int(round((speech_segments(audio)[-1][1] + 0.1) * SR)))
                for clip, out in [(audio[:cut], p_cut), (audio, p_full)]:
                    t0 = time.perf_counter()
                    x = extractor(last_8s(clip), sampling_rate=SR, return_tensors="np", padding="max_length",
                                  max_length=EIGHT_S, truncation=True, do_normalize=True).input_features
                    t1 = time.perf_counter()
                    out.append(float(sess.run(None, {"input_features": x.astype(np.float32)})[0][0].item()))
                    t2 = time.perf_counter()
                    feat_ms.append((t1 - t0) * 1000)
                    model_ms.append((t2 - t1) * 1000)
                ids.append(row["id"])

    y = meta.loc[ids, "label"].to_numpy()
    human = ~meta.loc[ids, "synthetic"].to_numpy()
    p_cut, p_full = np.array(p_cut), np.array(p_full)
    result = {
        "same_cut_as_ours": {"all": scores(y, p_cut), "human voices": scores(y[human], p_cut[human])},
        "full_clip_pipecat_way": {"all": scores(y, p_full), "human voices": scores(y[human], p_full[human])},
        "ms_1_thread_median": {"whisper_features": round(float(np.median(feat_ms)), 2),
                               "model_int8": round(float(np.median(model_ms)), 2)},
        "size_kb": round((ROOT / "models" / "smartturn" / "smart-turn-v3.2-cpu.onnx").stat().st_size / 1024),
    }
    (ROOT / "results" / "smartturn_compare.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame({"id": ids, "p_same_cut": p_cut, "p_full_clip": p_full}).to_csv(
        ROOT / "results" / "smartturn_test_probs.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
