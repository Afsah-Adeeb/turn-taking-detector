"""ATTEMPT 1 (did not work, kept for the story): build a dataset from LibriTTS audiobook sentences.
Result: no usable signal (validation AUC 0.56; pitch fall at commas = at full stops). Readers end commas and
full stops alike, so read speech can't teach "finished vs pausing". Its real pause lengths are still used
in evaluate.py for the silence-timer comparison.

Labels:
  DONE  (1) = the 2 s of speech right before the END of a sentence  -> speaker finished
  STILL (0) = the 2 s of speech right before a PAUSE inside a sentence -> speaker will continue
Both windows end exactly where the speech stops, so the model only hears speech (no silence).

Split by speaker (70/15/15), so test voices are never seen in training.
Output: data/processed_libritts/X_{train,val,test}.npy, meta_{split}.csv, results/libritts_data_stats.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from features import SR, load_audio, log_mel
from vad import speech_segments

WIN_S = 2.0              # attempt 1 used the last 2 s before each cut
WIN = int(SR * WIN_S)

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw" / "LibriTTS"
OUT = ROOT / "data" / "processed_libritts"
RES = ROOT / "results"
LISTEN_AFTER_S = 0.1    # the model also hears the first 100 ms after speech stops (how the voice fades out).
                        # Realistic: a live bot asks the model ~200 ms into the silence, so it has this audio.
MIN_TRAILING_S = 0.12   # a sentence end must have enough real silence after it in the file


def split_speakers(speakers):
    """Shuffle speakers once (fixed seed) -> 70% train, 15% val, 15% test."""
    speakers = sorted(speakers)
    order = np.random.default_rng(0).permutation(len(speakers))
    n_train = int(0.7 * len(speakers))
    n_val = int(0.15 * len(speakers))
    split = {}
    for rank, i in enumerate(order):
        if rank < n_train:
            split[speakers[i]] = "train"
        elif rank < n_train + n_val:
            split[speakers[i]] = "val"
        else:
            split[speakers[i]] = "test"
    return split


def main():
    files = sorted(RAW.glob("*/*/*/*.wav"))
    split_of = split_speakers({f.parts[-3] for f in files})
    print(len(files), "files,", len(split_of), "speakers")

    rows, feats, utts = [], [], []
    for n, path in enumerate(files):
        speaker, utt = path.parts[-3], path.stem
        text = path.with_name(utt + ".normalized.txt").read_text(encoding="utf-8").strip()
        audio = load_audio(path)
        dur = len(audio) / SR
        segs = speech_segments(audio)
        if not segs:
            continue
        n_commas = sum(text.count(c) for c in ",;:")
        utts.append({"utt": utt, "speaker": speaker, "split": split_of[speaker], "dur_s": dur,
                     "pauses_all": len(segs) - 1, "n_commas": n_commas,
                     "trailing_s": dur - segs[-1][1]})

        # Cut points: every pause inside the sentence (STILL) + the sentence end (DONE)
        cuts = []
        for i in range(len(segs) - 1):
            cuts.append((segs[i][1], 0, (segs[i + 1][0] - segs[i][1]) * 1000))
        if dur - segs[-1][1] >= MIN_TRAILING_S:
            cuts.append((segs[-1][1], 1, np.nan))

        for cut_s, label, pause_ms in cuts:
            if cut_s < WIN_S:          # need a full 2 s of audio before the cut
                continue
            c = int(round((cut_s + LISTEN_AFTER_S) * SR))
            feats.append(log_mel(audio[c - WIN:c]).astype(np.float16))
            rows.append({"split": split_of[speaker], "subset": path.parts[-4], "speaker": speaker,
                         "utt": utt, "label": label, "cut_s": round(cut_s, 3), "pause_ms": pause_ms,
                         "dur_s": round(dur, 3), "wav": str(path.relative_to(ROOT)), "text": text})
        if n % 1000 == 0:
            print(n, "files done,", len(rows), "windows")

    meta = pd.DataFrame(rows)
    X = np.stack(feats)
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        keep = (meta["split"] == split).to_numpy()
        np.save(OUT / f"X_{split}.npy", X[keep])
        meta[keep].to_csv(OUT / f"meta_{split}.csv", index=False)

    # ---- Sanity checks ----
    u = pd.DataFrame(utts)
    u.to_csv(OUT / "utterances.csv", index=False)
    corr = spearmanr(u["pauses_all"], u["n_commas"]).statistic
    pauses = meta.loc[meta["label"] == 0, "pause_ms"]
    stats = {
        "files": len(files), "speakers": len(split_of),
        "windows": {s: {"done": int(((meta.split == s) & (meta.label == 1)).sum()),
                        "still": int(((meta.split == s) & (meta.label == 0)).sum())}
                    for s in ["train", "val", "test"]},
        "speakers_per_split": {s: int((pd.Series(split_of) == s).sum()) for s in ["train", "val", "test"]},
        "ends_dropped_no_trailing_silence": int((u["trailing_s"] < MIN_TRAILING_S).sum()),
        "pauses_per_sentence_mean": round(float(u["pauses_all"].mean()), 2),
        "pause_ms_quantiles": {q: round(float(pauses.quantile(q))) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
        "spearman_pauses_vs_commas": round(float(corr), 3),
    }
    RES.mkdir(exist_ok=True)
    (RES / "libritts_data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    plt.figure(figsize=(6, 3.5))
    plt.hist(pauses.clip(upper=2000), bins=60, color="#4C72B0")
    plt.xlabel("Pause length inside a sentence (ms, capped at 2000)")
    plt.ylabel("Count")
    plt.title("How long people pause mid-sentence")
    plt.tight_layout()
    plt.savefig(RES / "libritts_pause_hist.png", dpi=130)


if __name__ == "__main__":
    main()
