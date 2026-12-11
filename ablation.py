"""How much audio does the model need? Train the same model on the last 0.5, 1, 2 and 4 s of each clip.
(Shorter inputs are just the last frames of the same stored 4 s windows, so the examples are identical.)
Saves results/ablation.json.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from features import n_frames
from model import TurnDetector
from train import BATCH, EPOCHS, LR, augment, load, predict

ROOT = Path(__file__).parent


def train_and_test(seconds, Xtr, ytr, Xva, yva, Xte, yte, device):
    frames = n_frames(seconds)
    torch.manual_seed(0)
    Xtr, Xva, Xte = Xtr[:, :, -frames:], Xva[:, :, -frames:], Xte[:, :, -frames:]
    model = TurnDetector()
    model.mean.copy_(Xtr.mean(dim=(0, 2)))
    model.std.copy_(Xtr.std(dim=(0, 2)))
    model.to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((ytr == 0).sum() / (ytr == 1).sum()).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_auc, best_state = 0.0, None
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), BATCH):
            idx = order[i:i + BATCH]
            loss = loss_fn(model(augment(Xtr[idx].to(device), model.mean)), ytr[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        auc = roc_auc_score(yva.numpy(), predict(model, Xva, device))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p = predict(model, Xte, device)
    y = yte.numpy()
    return {"window_s": seconds, "frames": frames, "val_auc": round(best_auc, 4),
            "test_auc": round(roc_auc_score(y, p), 4), "test_acc": round(float(np.mean((p >= 0.5) == (y == 1))), 4)}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = n_frames(4.0)
    Xtr, ytr = load("train", full)
    Xva, yva = load("val", full)
    Xte, yte = load("test", full)
    rows = []
    for seconds in [0.5, 1.0, 2.0, 4.0]:
        rows.append(train_and_test(seconds, Xtr, ytr, Xva, yva, Xte, yte, device))
        print(rows[-1])
    (ROOT / "results" / "ablation.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
