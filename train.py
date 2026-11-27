"""
Training and evaluation script for MVCF.

Usage:
    python train.py --dataset mosi --pkl /path/to/mosi_data.pkl
    python train.py --dataset mosei --pkl /path/to/mosei_data.pkl --gpu 0

Expects MMSA-style pickle (see dataset.py for schema).
"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from configs import get_config
from dataset import get_loaders
from losses import MVCFLoss
from metrics import compute_metrics
from models import MVCF


def set_seed(seed: int = 1111):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip=1.0):
    model.train()
    running = {"total": 0.0, "task": 0.0, "diff": 0.0, "bin": 0.0, "recon": 0.0}
    n_batches = 0

    for batch in loader:
        batch = move_to_device(batch, device)
        optimizer.zero_grad()

        outputs = model(batch["text"], batch["audio"], batch["vision"])
        loss_dict = criterion(outputs, batch["label"])

        loss_dict["total"].backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        for k in running:
            running[k] += float(loss_dict[k].item() if hasattr(loss_dict[k], "item")
                                else loss_dict[k])
        n_batches += 1

    for k in running:
        running[k] /= max(n_batches, 1)
    return running


@torch.no_grad()
def evaluate(model, loader, criterion, device, dataset_name="mosi"):
    model.eval()
    all_preds, all_truths = [], []
    running = {"total": 0.0, "task": 0.0, "diff": 0.0, "bin": 0.0, "recon": 0.0}
    n_batches = 0

    for batch in loader:
        batch = move_to_device(batch, device)
        outputs = model(batch["text"], batch["audio"], batch["vision"])
        loss_dict = criterion(outputs, batch["label"])

        all_preds.append(outputs["pred"].cpu().numpy())
        all_truths.append(batch["label"].cpu().numpy())

        for k in running:
            running[k] += float(loss_dict[k].item() if hasattr(loss_dict[k], "item")
                                else loss_dict[k])
        n_batches += 1

    preds = np.concatenate(all_preds)
    truths = np.concatenate(all_truths)
    metrics = compute_metrics(preds, truths, dataset=dataset_name)
    for k in running:
        running[k] /= max(n_batches, 1)
    return metrics, running


def main():
    parser = argparse.ArgumentParser(description="MVCF Training")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["mosi", "mosei"])
    parser.add_argument("--pkl", type=str, required=True,
                        help="Path to MMSA-style pickle file with train/valid/test splits")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--num-workers", type=int, default=2)
    # allow CLI overrides of any config field
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--text-dim", type=int, default=None)
    parser.add_argument("--audio-dim", type=int, default=None)
    parser.add_argument("--vision-dim", type=int, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = get_config(args.dataset)

    # CLI overrides
    for k in ["lr", "batch_size", "epochs", "alpha", "beta", "gamma",
              "text_dim", "audio_dim", "vision_dim"]:
        v = getattr(args, k.replace("-", "_"), None)
        if v is not None:
            cfg[k] = v

    device = (
        torch.device(f"cuda:{args.gpu}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")
    print(f"Config: {cfg}")

    # Data
    train_loader, valid_loader, test_loader = get_loaders(
        args.pkl, batch_size=cfg["batch_size"], num_workers=args.num_workers
    )
    print(f"Train batches: {len(train_loader)}, "
          f"Valid: {len(valid_loader)}, Test: {len(test_loader)}")

    # Auto-detect modality dims from a sample batch (overrides config if differ)
    sample = next(iter(train_loader))
    detected = {
        "text_dim": sample["text"].size(-1),
        "audio_dim": sample["audio"].size(-1),
        "vision_dim": sample["vision"].size(-1),
    }
    for k, v in detected.items():
        if cfg[k] != v:
            print(f"  [auto] {k}: {cfg[k]} -> {v}")
            cfg[k] = v

    # Model
    model = MVCF(
        text_dim=cfg["text_dim"],
        audio_dim=cfg["audio_dim"],
        vision_dim=cfg["vision_dim"],
        audio_hidden=cfg["audio_hidden"],
        vision_hidden=cfg["vision_hidden"],
        hidden_dim=cfg["hidden_dim"],
        num_bins=cfg["num_bins"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        k_rdc=cfg["k_rdc"],
        s_rdc=cfg["s_rdc"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    criterion = MVCFLoss(diff_mode='paper', 
        alpha=cfg["alpha"], beta=cfg["beta"], gamma=cfg["gamma"],
        num_bins=cfg["num_bins"]
    )

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"mvcf_{args.dataset}_best.pt")

    best_valid_mae = float("inf")
    best_test_metrics = None

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_losses = train_one_epoch(model, train_loader, optimizer, criterion, device)
        valid_metrics, valid_losses = evaluate(
            model, valid_loader, criterion, device, cfg["dataset_name"]
        )

        elapsed = time.time() - t0
        print(
            f"[ep {epoch:3d}/{cfg['epochs']}] "
            f"train: {train_losses['total']:.4f} "
            f"(task={train_losses['task']:.4f}, "
            f"diff={train_losses['diff']:.4f}, "
            f"bin={train_losses['bin']:.4f}, "
            f"recon={train_losses['recon']:.4f}) | "
            f"valid MAE={valid_metrics['MAE']:.4f} Corr={valid_metrics['Corr']:.4f} "
            f"Acc2={valid_metrics.get('Acc2', 0):.4f} | "
            f"{elapsed:.1f}s"
        )

        if valid_metrics["MAE"] < best_valid_mae:
            best_valid_mae = valid_metrics["MAE"]
            test_metrics, _ = evaluate(
                model, test_loader, criterion, device, cfg["dataset_name"]
            )
            best_test_metrics = test_metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "valid_metrics": valid_metrics,
                    "test_metrics": test_metrics,
                },
                ckpt_path,
            )
            print(f"  >> new best: valid MAE={valid_metrics['MAE']:.4f} | "
                  f"test {test_metrics}")

    # Final report
    print("\n" + "=" * 70)
    print(f"Best validation MAE: {best_valid_mae:.4f}")
    print(f"Test metrics at best validation epoch:")
    if best_test_metrics is not None:
        for k, v in best_test_metrics.items():
            print(f"  {k}: {v:.4f}")
    print(f"Checkpoint saved to: {ckpt_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
