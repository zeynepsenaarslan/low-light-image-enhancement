"""Train SCI on LOL-v1 without reference images.

The loss only uses the low-light images; the ground truth (`high`) is used only to compute
validation PSNR/SSIM and pick best.pt (highest val PSNR), as for Zero-DCE.

Official code (CVPR/train.py, multi_read_data.py): Adam lr 3e-4, betas (0.9, 0.999),
weight decay 3e-4, 1000 epochs, 3 stages, gradient clipping 5, batch 1, full-size images,
no augmentation. To match it use: --batch_size 1 --crop 0 --no_augment
(450 images x 1000 epochs = 450,000 updates).

Example:
    python train.py --data_root data/LOL --out runs/sci --epochs 1000
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import LOLDataset, list_pairs, train_val_split
from losses import sci_loss
from metrics import psnr, ssim, tensor_to_np
from model import SCI, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    ps, ss = [], []
    for low, high, _ in loader:
        out, _ = model.infer(low.to(device))
        for p, g in zip(out, high):
            p, g = tensor_to_np(p), tensor_to_np(g)
            ps.append(psnr(p, g))
            ss.append(ssim(p, g))
    model.train()
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder containing our485/ and eval15/")
    ap.add_argument("--out", default="runs/sci")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=3e-4)
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--val_count", type=int, default=35)
    ap.add_argument("--val_every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_augment", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    pairs = list_pairs(os.path.join(args.data_root, "our485"))
    train_pairs, val_pairs = train_val_split(pairs, args.val_count, args.seed)
    print(f"train: {len(train_pairs)}  val: {len(val_pairs)}")

    train_ds = LOLDataset(train_pairs, crop_size=args.crop, augment=not args.no_augment)
    val_ds = LOLDataset(val_pairs)  # full resolution
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True,
                          pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = SCI(stage=args.stage).to(device)
    print(f"SCI params: training {count_params(model)}  |  test (illumination net) {count_params(model.enhance)}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                           weight_decay=args.weight_decay)

    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "loss_fidelity", "loss_smooth",
                                "val_psnr", "val_ssim", "lr", "sec"])

    def save(name):
        torch.save({"model": model.state_dict(), "stage": args.stage}, os.path.join(args.out, name))

    best, best_ep = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot, comps = [], []
        for low, _high, _ in train_dl:  # `high` is intentionally unused (unsupervised)
            low = low.to(device)
            loss, c = sci_loss(*model(low))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot.append(loss.item())
            comps.append(c)
        train_loss = float(np.mean(tot))
        cm = {k: float(np.mean([c[k] for c in comps])) for k in ("fidelity", "smooth")}

        v = vs = float("nan")
        if epoch % args.val_every == 0 or epoch == args.epochs:
            v, vs = validate(model, val_dl, device)
            if v > best:
                best, best_ep = v, epoch
                save("best.pt")
        save("last.pt")

        sec = time.time() - t0
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, cm["fidelity"], cm["smooth"],
                                    v, vs, opt.param_groups[0]["lr"], round(sec, 1)])
        print(f"ep {epoch:4d} | loss {train_loss:.4f} (fid {cm['fidelity']:.4f}, smooth {cm['smooth']:.4f})"
              f" | val PSNR {v:.2f} SSIM {vs:.4f} | {sec:.1f}s")

    print(f"best val PSNR: {best:.4f} (epoch {best_ep})")


if __name__ == "__main__":
    main()
