"""Train a plain U-Net on LOL with L1 loss.

Example:
    python train.py --data_root data/LOL --epochs 3000 --out runs/unet_l1
    python train.py --data_root data/LOL --epochs 3000 --gamma --out runs/unet_gamma
    python train.py --data_root data/LOL --epochs 3000 --gamma --loss l1_ssim --out runs/unet_gamma_ssim
    python train.py --data_root data/LOL --epochs 3000 --gamma_rf --loss l1_ssim --out runs/unet_gamma_rf_ssim
    python train.py --data_root data/LOL --epochs 3000 --gamma --loss l1_ssim --ema --out runs/unet_gamma_ssim_ema

--block rca: residual channel attention blocks instead of the plain two-convolution blocks
(saved in config.json, evaluate.py picks it up automatically).

--ema: an exponential moving average (EMA) of the weights is kept next to the trained model:
    ema = d * ema + (1 - d) * weights      after every optimizer step (d = --ema_decay)
The EMA does not change training at all, so one run yields two models from the SAME training:
    best.pt / last.pt          EMA weights (best = highest EMA val PSNR)
    best_raw.pt / last_raw.pt  ordinary weights (best = highest raw val PSNR)
Both are validated; log.csv gets val_psnr_raw / val_ssim_raw next to val_psnr / val_ssim (EMA).
"""
import argparse
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import LOLDataset, list_pairs, split_from_csv, train_gt_mean, train_val_split
from losses import TrainLoss
from metrics import psnr, ssim, tensor_to_np
from model import UNet, count_params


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
        pred = model(low.to(device))
        for p, g in zip(pred, high):
            p, g = tensor_to_np(p), tensor_to_np(g)
            ps.append(psnr(p, g))
            ss.append(ssim(p, g))
    model.train()
    return float(np.mean(ps)), float(np.mean(ss))


class EMA:
    """Exponential moving average of model weights (buffers are copied)."""

    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        # warm-up: early on the average would be dominated by the random initial weights
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder containing our485/ and eval15/")
    ap.add_argument("--out", default="runs/unet_l1")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=32, help="U-Net base channels")
    ap.add_argument("--block", choices=["double", "rca"], default="double",
                    help="double = plain conv block, rca = residual channel attention block")
    ap.add_argument("--val_count", type=int, default=35, help="images held out from our485")
    ap.add_argument("--val_every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--split_csv", default=None,
                    help="explicit train/validation split CSV (image,split); overrides val_count/seed split")
    ap.add_argument("--loss", choices=["l1", "l1_ssim"], default="l1",
                    help="l1, or l1_ssim = L1 + ssim_weight * (1 - SSIM)")
    ap.add_argument("--ssim_weight", type=float, default=0.2)
    ap.add_argument("--gamma", action="store_true",
                    help="adaptive gamma on the low input; target = mean brightness of TRAIN GT")
    ap.add_argument("--ema", action="store_true",
                    help="keep an EMA of the weights; best.pt/last.pt = EMA, *_raw.pt = ordinary")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--gamma_rf", action="store_true",
                    help="adaptive gamma with a per-image target predicted by a Random Forest "
                         "from the low image (fit on the train split only, see gamma_rf.py)")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    pairs = list_pairs(os.path.join(args.data_root, "our485"))
    if args.split_csv:
        train_pairs, val_pairs = split_from_csv(pairs, args.split_csv)
    else:
        train_pairs, val_pairs = train_val_split(pairs, args.val_count, args.seed)
    print(f"train: {len(train_pairs)}  val: {len(val_pairs)}")

    if args.gamma and args.gamma_rf:
        raise SystemExit("use either --gamma (fixed target) or --gamma_rf (learned target)")
    # Gamma target comes from the training GT only (fixed number); val/test GT are never used.
    args.gamma_target = train_gt_mean(train_pairs) if args.gamma else None
    train_target = val_target = args.gamma_target
    if args.gamma:
        print(f"adaptive gamma ON, target brightness (train GT mean) = {args.gamma_target:.4f}")
    if args.gamma_rf:
        import joblib
        from gamma_rf import fit_rf_targets, gt_brightness, predict_targets
        from sklearn.metrics import r2_score
        print("learned gamma target: fitting Random Forest on the train split ...")
        train_target, rf, info = fit_rf_targets(train_pairs, seed=args.seed)
        val_target = predict_targets(rf, val_pairs)
        # val GT is read here ONLY to report how good the predicted targets are
        val_r2 = float(r2_score(gt_brightness(val_pairs), [val_target[os.path.basename(l)]
                                                            for l, _ in val_pairs]))
        info["val_r2"] = val_r2
        args.gamma_rf_info = info
        joblib.dump(rf, os.path.join(args.out, "gamma_rf.joblib"))  # used by evaluate.py
        with open(os.path.join(args.out, "gamma_targets.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "split", "target"])
            w.writerows([(n, "train", t) for n, t in sorted(train_target.items())])
            w.writerows([(n, "validation", t) for n, t in sorted(val_target.items())])
        print(f"RF target: train out-of-fold R2 {info['oof_r2']:.3f} (MAE {info['oof_mae']:.4f}), "
              f"val R2 {val_r2:.3f}")
        tv = list(train_target.values())
        print(f"train targets: {min(tv):.3f} - {max(tv):.3f} (mean {np.mean(tv):.3f})")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_ds = LOLDataset(train_pairs, crop_size=args.crop, augment=not args.no_augment,
                          gamma_target=train_target)
    val_ds = LOLDataset(val_pairs, gamma_target=val_target)  # full resolution
    if train_ds.gammas:
        print(f"train gamma range: {min(train_ds.gammas):.3f} - {max(train_ds.gammas):.3f}")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True,
                          pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = UNet(base=args.base, block=args.block).to(device)
    print(f"block: {args.block}  params: {count_params(model) / 1e6:.2f}M")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    criterion = TrainLoss(args.loss, args.ssim_weight)
    ema = EMA(model, args.ema_decay) if args.ema else None
    if ema:
        print(f"EMA ON (decay {args.ema_decay}): best.pt/last.pt = EMA weights, *_raw.pt = ordinary")
    print(f"loss: {args.loss}" + (f" (ssim_weight {args.ssim_weight})" if args.loss == "l1_ssim" else ""))

    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_l1", "train_ssim_loss",
                                "val_psnr", "val_ssim", "lr", "sec", "val_psnr_raw", "val_ssim_raw"])

    best_psnr = best_raw = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        losses, l1s, sls = [], [], []
        for low, high, _ in train_dl:
            low, high = low.to(device), high.to(device)
            loss, l1, s_loss = criterion(model(low), high)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema:
                ema.update(model)
            losses.append(loss.item())
            l1s.append(l1.item())
            sls.append(s_loss.item())
        sched.step()
        train_loss, train_l1, train_sl = float(np.mean(losses)), float(np.mean(l1s)), float(np.mean(sls))

        eval_model = ema.model if ema else model   # the model saved as best.pt / last.pt
        vp = vs = vpr = vsr = float("nan")
        if epoch % args.val_every == 0 or epoch == args.epochs:
            vp, vs = validate(eval_model, val_dl, device)
            if vp > best_psnr:
                best_psnr = vp
                torch.save(eval_model.state_dict(), os.path.join(args.out, "best.pt"))
            if ema:
                vpr, vsr = validate(model, val_dl, device)
                if vpr > best_raw:
                    best_raw = vpr
                    torch.save(model.state_dict(), os.path.join(args.out, "best_raw.pt"))
        torch.save(eval_model.state_dict(), os.path.join(args.out, "last.pt"))
        if ema:
            torch.save(model.state_dict(), os.path.join(args.out, "last_raw.pt"))

        sec = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, train_l1, train_sl, vp, vs, lr, round(sec, 1),
                                    vpr, vsr])
        raw = f" | raw PSNR {vpr:.2f} SSIM {vsr:.4f}" if ema else ""
        print(f"ep {epoch:4d} | loss {train_loss:.4f} (L1 {train_l1:.4f}, 1-SSIM {train_sl:.4f}) "
              f"| val PSNR {vp:.2f} SSIM {vs:.4f}{raw} | {sec:.1f}s")

    print(f"best val PSNR: {best_psnr:.2f}" + (" (EMA)" if ema else ""))
    if ema:
        print(f"best val PSNR (raw, no EMA): {best_raw:.2f}")


if __name__ == "__main__":
    main()
