"""Test-set results (official smart-turn test shard, never used in training).

1. Scores: CNN vs a logistic-regression baseline on simple hand-made features.
   Broken down by language and by human vs TTS voices.
2. What it means for a live bot, compared with a plain silence timer:
     - timer:          "reply after T ms of silence" -> cuts in whenever a mid-turn pause is longer than T
     - model + timer:  "after 200 ms of silence ask the model; if it is confident (P >= threshold) reply now,
                        otherwise fall back to the timer". Every (threshold, T) pair is tried; the best ones are kept.
   Done for our model and for Pipecat's Smart Turn (scores from compare_smartturn.py).
   Pause lengths are real human mid-sentence pauses measured in attempt 1 (LibriTTS audiobooks).
3. Attention plot, and the worst mistakes exported as wav files so you can listen to them.
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import TurnDetector
from train import load, predict

ROOT = Path(__file__).parent
RES = ROOT / "results"
CHECK_MS = 200       # ask the model after this much silence


def hand_features(X):
    """Baseline features from the log-mel image: what changes in the last moments of speech."""
    energy = X.mean(axis=1)                                     # (N, frames) overall loudness
    band_change = X[:, :, -30:].mean(axis=2) - X.mean(axis=2)  # (N, 64) per band: last 0.3 s vs whole window
    slope = np.polyfit(np.arange(50), energy[:, -50:].T, 1)[0]  # loudness trend over the last 0.5 s
    drop = energy[:, -10:].mean(axis=1) - energy[:, -100:-10].mean(axis=1)
    return np.column_stack([band_change, slope, drop])


def scores(y, p):
    pred = p >= 0.5
    return {"n": int(len(y)), "accuracy": round(accuracy_score(y, pred), 4),
            "precision": round(precision_score(y, pred), 4), "recall": round(recall_score(y, pred), 4),
            "f1": round(f1_score(y, pred), 4), "roc_auc": round(roc_auc_score(y, p), 4),
            "confusion_[[tn,fp],[fn,tp]]": confusion_matrix(y, pred).tolist()}


def timer_curve(pauses_ms):
    """Plain silence timer: average reply delay vs chance of cutting in at a mid-turn pause."""
    timer = []
    for wait in range(200, 2001, 50):
        timer.append({"wait_ms": wait, "cut_in_pct": round(100 * float(np.mean(pauses_ms > wait)), 2),
                      "delay_ms": wait})
    return timer


def model_plus_timer(y, p, pauses_ms):
    """Try every (threshold, fallback wait) pair; keep the best delay for each cut-in level (Pareto frontier)."""
    points = []
    for th in np.append(np.round(np.arange(0.05, 1.0, 0.025), 3), 1.01):   # 1.01 = never trust the model
        false_done = float(np.mean(p[y == 0] >= th))   # model wrongly says DONE at a pause -> cuts in
        caught = float(np.mean(p[y == 1] >= th))       # real ends answered after only 200 ms
        for wait in range(200, 2001, 50):
            cut_in = false_done + (1 - false_done) * float(np.mean(pauses_ms > wait))
            delay = CHECK_MS * caught + wait * (1 - caught)
            points.append((100 * cut_in, delay, float(th), wait, 100 * caught))
    points.sort()
    frontier, best = [], float("inf")
    for cut_in, delay, th, wait, caught in points:
        if delay < best:
            best = delay
            frontier.append({"cut_in_pct": round(cut_in, 2), "delay_ms": round(delay), "threshold": th,
                             "fallback_wait_ms": wait, "ends_answered_at_200ms_pct": round(caught, 1)})
    return frontier


def fastest_under(curve, max_pct):
    ok = [r["delay_ms"] for r in curve if r["cut_in_pct"] <= max_pct]
    return min(ok) if ok else None


def export_wavs(ids, folder):
    """Write the given test clips as wav files (to listen to)."""
    folder.mkdir(parents=True, exist_ok=True)
    wanted = dict(ids)
    for path in sorted((ROOT / "data" / "raw" / "smartturn").glob("test-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["id", "audio"]):
            for row in batch.to_pylist():
                if row["id"] in wanted:
                    audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                    sf.write(folder / f"{wanted[row['id']]}.wav", audio, sr)


def main():
    Xtr, ytr = load("train")
    Xte, yte = load("test")
    meta = pd.read_csv(ROOT / "data" / "processed" / "meta_test.csv")
    y = yte.numpy().astype(int)

    model = TurnDetector()
    model.load_state_dict(torch.load(ROOT / "models" / "best.pt", map_location="cpu"))
    p = predict(model, Xte, "cpu")

    scaler = StandardScaler().fit(hand_features(Xtr.numpy()))
    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    lr.fit(scaler.transform(hand_features(Xtr.numpy())), ytr.numpy())
    p_lr = lr.predict_proba(scaler.transform(hand_features(Xte.numpy())))[:, 1]

    by_group = {}
    for lang in ["eng", "hin", "ben", "mar"]:
        keep = (meta["language"] == lang).to_numpy()
        by_group[lang] = scores(y[keep], p[keep])
    human = (~meta["synthetic"]).to_numpy()
    by_group["human voices"] = scores(y[human], p[human])
    by_group["TTS voices"] = scores(y[~human], p[~human])

    pauses = []
    for split in ["train", "val", "test"]:
        m = pd.read_csv(ROOT / "data" / "processed_libritts" / f"meta_{split}.csv")
        pauses.append(m.loc[m["label"] == 0, "pause_ms"].to_numpy())
    pauses = np.concatenate(pauses)
    st = pd.read_csv(RES / "smartturn_test_probs.csv").set_index("id").loc[meta["id"], "p_same_cut"].to_numpy()
    timer = timer_curve(pauses)
    ours = model_plus_timer(y, p, pauses)
    smart = model_plus_timer(y, st, pauses)
    headline = {}
    for pct in [5, 10, 20]:
        headline[f"cut in <= {pct}%"] = {
            "timer_ms": fastest_under(timer, pct),
            "ours_plus_timer_ms": fastest_under(ours, pct),
            "ours_plus_timer_human_only_ms": fastest_under(model_plus_timer(y[human], p[human], pauses), pct),
            "smartturn_plus_timer_ms": fastest_under(smart, pct),
            "smartturn_plus_timer_human_only_ms": fastest_under(model_plus_timer(y[human], st[human], pauses), pct)}

    results = {"cnn": scores(y, p), "logistic_regression_baseline": scores(y, p_lr),
               "smartturn_same_cut": scores(y, st), "cnn_by_group": by_group,
               "live_bot": {"check_ms": CHECK_MS, "n_pauses": int(len(pauses)), "headline": headline,
                            "timer": timer, "ours_plus_timer": ours, "smartturn_plus_timer": smart}}
    (RES / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"cnn": results["cnn"], "lr": results["logistic_regression_baseline"],
                      "by_group": {k: {"n": v["n"], "acc": v["accuracy"], "auc": v["roc_auc"]} for k, v in by_group.items()},
                      "headline": headline}, indent=2))

    plt.figure(figsize=(6.5, 4.2))
    plt.plot([r["delay_ms"] for r in timer], [r["cut_in_pct"] for r in timer], "o-", ms=3,
             label="Silence timer only")
    plt.plot([r["delay_ms"] for r in ours], [r["cut_in_pct"] for r in ours], "s-", ms=3,
             label="Our tiny CNN + timer (93k params)")
    plt.plot([r["delay_ms"] for r in smart], [r["cut_in_pct"] for r in smart], "^-", ms=3,
             label="Pipecat Smart Turn + timer (8M params)")
    plt.axvline(500, color="grey", ls="--", lw=1)
    plt.text(510, 45, "~500 ms (Commotion's target)", fontsize=8, color="grey")
    plt.xlim(150, 1300)
    plt.ylim(0, 50)
    plt.xlabel("Average delay before the bot replies (ms)")
    plt.ylabel("Chance the bot cuts in at a pause (%)")
    plt.title("Reply fast without cutting people off")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RES / "tradeoff.png", dpi=130)

    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            parts.append(model(Xte[i:i + 512], return_attention=True)[1])
    w = torch.cat(parts).numpy()
    steps = w.shape[1]
    seconds = Xte.shape[2] / 100
    t = -(steps - np.arange(steps) - 0.5) * (seconds / steps)
    plt.figure(figsize=(6.5, 3.5))
    plt.plot(t, w[y == 1].mean(axis=0), "o-", label="DONE clips")
    plt.plot(t, w[y == 0].mean(axis=0), "s-", label="STILL clips")
    plt.xlabel("Time before the cut (s)  [cut = 100 ms after speech stops]")
    plt.ylabel("Average attention weight")
    plt.title("Which part of the audio the model listens to")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RES / "attention.png", dpi=130)

    # Worst human-voice mistakes -> wav files to listen to
    meta = meta.assign(p=p)
    hm = meta[~meta["synthetic"]]
    worst = pd.concat([hm[hm["label"] == 0].nlargest(4, "p"), hm[hm["label"] == 1].nsmallest(4, "p")])
    names = []
    for r in worst.itertuples():
        kind = "STILL_called_DONE" if r.label == 0 else "DONE_called_STILL"
        names.append((r.id, f"{kind}_{r.language}_p{r.p:.2f}_{r.id[:8]}"))
    export_wavs(names, RES / "mistakes")
    print("exported", len(names), "mistake clips to results/mistakes/")


if __name__ == "__main__":
    main()
