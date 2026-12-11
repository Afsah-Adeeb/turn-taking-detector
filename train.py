"""Train the turn detector. Saves the best model (by validation AUC) to models/best.pt."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import WIN_S, n_frames
from model import TurnDetector

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
EPOCHS = 30
BATCH = 128
LR = 1e-3
FRAMES = n_frames(WIN_S)   # the model hears the last WIN_S seconds (stored windows are 4 s)


def load(split, frames=FRAMES):
    X = torch.from_numpy(np.load(DATA / f"X_{split}.npy")[:, :, -frames:].astype(np.float32))
    y = torch.from_numpy(pd.read_csv(DATA / f"meta_{split}.csv")["label"].to_numpy().astype(np.float32))
    return X, y


def augment(x, mean):
    """Make training harder so the model generalises:
    random loudness (+-6 dB), hide a few mel bands, hide a short time slice (never the last 0.2 s)."""
    B, F, T = x.shape
    dev = x.device
    x = x + (torch.rand(B, 1, 1, device=dev) * 12 - 6) * 0.2303   # dB -> natural-log power

    f0 = torch.randint(0, F - 8, (B, 1), device=dev)
    fw = torch.randint(0, 9, (B, 1), device=dev)
    bands = torch.arange(F, device=dev)[None, :]
    hide_f = (bands >= f0) & (bands < f0 + fw)                       # (B, F)
    x = torch.where(hide_f[:, :, None], mean[None, :, None], x)

    t0 = torch.randint(0, T - 30, (B, 1), device=dev)
    tw = torch.randint(0, 11, (B, 1), device=dev)
    steps = torch.arange(T, device=dev)[None, :]
    hide_t = (steps >= t0) & (steps < t0 + tw)                       # (B, T)
    return torch.where(hide_t[:, None, :], mean[None, :, None], x)


def predict(model, X, device):
    """Probability of DONE for every window."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            out.append(torch.sigmoid(model(X[i:i + 512].to(device))).cpu())
    return torch.cat(out).numpy()


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr = load("train")
    Xva, yva = load("val")
    print("train", tuple(Xtr.shape), "val", tuple(Xva.shape), "device", device)

    model = TurnDetector()
    model.mean.copy_(Xtr.mean(dim=(0, 2)))
    model.std.copy_(Xtr.std(dim=(0, 2)))
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # DONE is the rarer class -> weight it up so both classes matter equally
    pos_weight = ((ytr == 0).sum() / (ytr == 1).sum()).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    log, best_auc, start = [], 0.0, time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(Xtr), BATCH):
            idx = order[i:i + BATCH]
            xb = augment(Xtr[idx].to(device), model.mean)
            loss = loss_fn(model(xb), ytr[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()

        p = predict(model, Xva, device)
        y = yva.numpy()
        val_loss = float(-np.mean(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)))
        val_auc = float(roc_auc_score(y, p))
        val_acc = float(np.mean((p >= 0.5) == (y == 1)))
        log.append({"epoch": epoch, "train_loss": total / len(Xtr), "val_loss": val_loss,
                    "val_auc": val_auc, "val_acc": val_acc})
        print(f"epoch {epoch:2d}  train_loss {total / len(Xtr):.4f}  val_loss {val_loss:.4f}  "
              f"val_auc {val_auc:.4f}  val_acc {val_acc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), ROOT / "models" / "best.pt")

    best = log[0]
    for row in log:
        if row["val_auc"] > best["val_auc"]:
            best = row
    summary = {"params": n_params, "epochs": EPOCHS, "best_epoch": best["epoch"],
               "best_val_auc": best["val_auc"], "best_val_acc": best["val_acc"],
               "train_minutes": round((time.time() - start) / 60, 1), "device": device, "log": log}
    (ROOT / "results" / "train_log.json").write_text(json.dumps(summary, indent=2))
    print("params", n_params, "| best epoch", best["epoch"], "| val AUC", round(best["val_auc"], 4))

    epochs = [r["epoch"] for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(epochs, [r["train_loss"] for r in log], label="train (weighted)")
    ax[0].plot(epochs, [r["val_loss"] for r in log], label="val")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].legend()
    ax[1].plot(epochs, [r["val_auc"] for r in log], color="green")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("val ROC-AUC")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "training_curve.png", dpi=130)


if __name__ == "__main__":
    main()
