"""Build the dataset from Pipecat's open turn-taking data (smart-turn v3.2, CC-BY-4.0, HuggingFace).

Each clip is a person talking, cut where they stopped. Label from the dataset (`endpoint_bool`):
  DONE  (1) = they had finished their turn
  STILL (0) = they were only pausing and would continue ("I want to order, umm...")
23 languages (incl. Hindi, Marathi, Bengali); human recordings + high-quality TTS voices.

Fairness fix: finished clips end with a bit more silence (silence length alone predicts the label at test AUC 0.60), which a model could
"measure" instead of listening. So every clip is cut 100 ms after the speech stops (found by our VAD).
The last 4 s are stored; models that use less just take the last frames.

Split: 3 shards of the official TRAIN set -> 90% train / 10% val (random); 1 shard of the official TEST set -> test.
Output: data/processed/X_{train,val,test}.npy, meta_{split}.csv, results/data_stats.json
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from features import SR, last_window, log_mel
from vad import speech_segments

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw" / "smartturn"
OUT = ROOT / "data" / "processed"
STORE_S = 4.0           # keep the last 4 s of each clip
LISTEN_AFTER_S = 0.1    # cut 100 ms after the speech stops


def read_shard(path):
    """Yield (row info, audio) for every clip in one parquet file."""
    cols = ["id", "language", "endpoint_bool", "synthetic", "dataset", "audio"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=cols):
        for row in batch.to_pylist():
            audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            yield row, audio, sr


def build(paths):
    feats, rows, skipped = [], [], 0
    for path in paths:
        for row, audio, sr in read_shard(path):
            segs = speech_segments(audio) if sr == SR else []
            if not segs:
                skipped += 1
                continue
            offset = segs[-1][1]
            end = min(len(audio), int(round((offset + LISTEN_AFTER_S) * SR)))
            feats.append(log_mel(last_window(audio, end, int(STORE_S * SR))).astype(np.float16))
            rows.append({"id": row["id"], "language": row["language"], "label": int(row["endpoint_bool"]),
                         "synthetic": bool(row["synthetic"]), "source": row["dataset"],
                         "dur_s": round(len(audio) / SR, 3), "trail_s": round(len(audio) / SR - offset, 3),
                         "short_clip": end < STORE_S * SR})
        print(path.name, "->", len(rows), "clips so far")
    return np.stack(feats), pd.DataFrame(rows), skipped


def main():
    X, meta, skip_train = build(sorted(RAW.glob("train-*.parquet")))
    order = np.random.default_rng(0).permutation(len(meta))
    n_val = len(meta) // 10
    is_val = np.zeros(len(meta), dtype=bool)
    is_val[order[:n_val]] = True

    Xte, meta_te, skip_test = build(sorted(RAW.glob("test-*.parquet")))
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "X_train.npy", X[~is_val])
    np.save(OUT / "X_val.npy", X[is_val])
    np.save(OUT / "X_test.npy", Xte)
    meta[~is_val].to_csv(OUT / "meta_train.csv", index=False)
    meta[is_val].to_csv(OUT / "meta_val.csv", index=False)
    meta_te.to_csv(OUT / "meta_test.csv", index=False)

    everything = pd.concat([meta.assign(split=np.where(is_val, "val", "train")), meta_te.assign(split="test")])
    stats = {
        "clips": {s: {"done": int(((everything.split == s) & (everything.label == 1)).sum()),
                      "still": int(((everything.split == s) & (everything.label == 0)).sum())}
                  for s in ["train", "val", "test"]},
        "skipped_no_speech_or_not_16k": skip_train + skip_test,
        "languages": everything["language"].value_counts().to_dict(),
        "human_share": round(float((~everything["synthetic"]).mean()), 3),
        "trailing_silence_p90_s (before the fix)": {
            "done": round(float(everything.loc[everything.label == 1, "trail_s"].quantile(0.9)), 3),
            "still": round(float(everything.loc[everything.label == 0, "trail_s"].quantile(0.9)), 3)},
        "clips_shorter_than_4s": {"done": round(float(everything.loc[everything.label == 1, "short_clip"].mean()), 3),
                                  "still": round(float(everything.loc[everything.label == 0, "short_clip"].mean()), 3)},
    }
    (ROOT / "results" / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
