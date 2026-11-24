"""ResNet-50 (ImageNet) image features + sex -> bone age, trained on a normalized target, MAE in months.

python src/data.py --cache                       # once: 512 px square-padded images
python src/train.py --run-dir runs/full          # resumes from runs/full/last.pt if present
python src/train.py --epochs 1 --limit 256       # smoke test
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn

from baseline import mae_rows
from data import Hands, load_labels

RUNS = Path(__file__).resolve().parent.parent / "runs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class BoneAgeNet(nn.Module):
    """CNN image features concatenated with an embedding of sex (boys and girls mature at different rates)."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.cnn = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        n = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()
        self.sex = nn.Linear(1, 32)
        self.head = nn.Sequential(nn.Linear(n + 32, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x, male):
        return self.head(torch.cat([self.cnn(x), torch.relu(self.sex(male))], 1)).squeeze(1)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out = []
    for x, male, _ in loader:
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out.append(model(x.to(DEV), male.to(DEV)).float().cpu().numpy())
    return np.concatenate(out)


def main(epochs, bs, lr, limit, run_dir, seed=0):
    torch.manual_seed(seed)
    run_dir = Path(run_dir) if run_dir else RUNS / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    df = load_labels()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if limit:
        tr, va = tr.sample(min(limit, len(tr)), random_state=seed), va.head(max(limit // 8, 16))
    mean, std = tr.boneage.mean(), tr.boneage.std()  # target scaling from TRAIN only
    mk = lambda d, aug, sh: torch.utils.data.DataLoader(Hands(d, mean, std, aug), bs, shuffle=sh,
                                                       num_workers=8, pin_memory=True, drop_last=sh)
    train_dl, val_dl = mk(tr, True, True), mk(va, False, False)

    model = BoneAgeNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(train_dl))
    best, log, start = np.inf, [], 0
    if (run_dir / "last.pt").exists():  # docker restart -> continue the same run
        ck = torch.load(run_dir / "last.pt", map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, log, start = ck["best"], ck["log"], ck["epoch"] + 1
        print(f"resumed at epoch {start}, best val MAE {best:.2f} months", flush=True)
    for ep in range(start, epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, male, y in train_dl:
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                loss = nn.functional.l1_loss(model(x.to(DEV), male.to(DEV)).float(), y.to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        val_mae = float(np.abs(predict(model, val_dl) * std + mean - va.boneage.values).mean())
        log.append(dict(epoch=ep, loss=tot / len(train_dl), val_mae_months=val_mae, sec=time.time() - t0))
        print(json.dumps({k: round(v, 4) for k, v in log[-1].items()}), flush=True)
        if val_mae < best:
            best = val_mae
            torch.save(dict(model=model.state_dict(), mean=mean, std=std), run_dir / "model.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep, best=best, log=log), run_dir / "last.pt")

    # final: best checkpoint on val + test (touched once, here)
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=False)["model"])
    ev = df[df.split.isin(["val", "test"])]
    pred = predict(model, mk(ev, False, False)) * std + mean
    ev.assign(pred_months=pred)[["id", "male", "boneage", "split", "pred_months"]] \
        .to_csv(run_dir / "predictions.csv", index=False)
    res = pd.DataFrame(mae_rows("resnet50_sex", ev, pred)).assign(run=run_dir.name)
    out = RUNS / "results.csv"
    (pd.concat([pd.read_csv(out), res]) if out.exists() else res).to_csv(out, index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--limit", type=int, help="use only N training images (smoke test)")
    ap.add_argument("--run-dir", help="fixed output dir; resumes from its last.pt")
    a = ap.parse_args()
    main(a.epochs, a.bs, a.lr, a.limit, a.run_dir)
