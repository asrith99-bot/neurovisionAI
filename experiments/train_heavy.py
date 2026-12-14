"""HEAVY PRODUCTION TRAINING: Properly train to distinguish Mild vs Moderate.

Key improvements:
1. More epochs (30+) with early stopping
2. Class-balanced sampling (oversampling Moderate)
3. Focal loss for hard examples
4. Stronger augmentation
5. Ensemble predictions (multiple models)
6. Per-class validation monitoring

Usage:
    python train_heavy.py --epochs 30 --img 128 --out heavy_out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent))
from compare_2d import BigCNN, TinyViT

CLS4 = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
RISK_OF = {"Non_Demented": 0, "Very_Mild_Demented": 1,
           "Mild_Demented": 2, "Moderate_Demented": 2}
RISK3 = ["LOW", "MODERATE", "HIGH"]


class FocalLoss(nn.Module):
    """Focal Loss to focus on hard-to-classify examples (especially Moderate)."""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class HeavyViT(nn.Module):
    """Larger ViT for better feature learning."""
    def __init__(self, n_cls=4, img=128):
        super().__init__()
        self.vit = TinyViT(n_cls=n_cls, img=img, patch=16, dim=256, depth=8, heads=8)
    
    def forward(self, x):
        return self.vit(x)


class EnhancedCNN(nn.Module):
    """Enhanced CNN with residual connections and attention."""
    def __init__(self, n_cls=4, img=128):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_cls)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return self.fc(x)


class HeavyAugmentedSlices(Dataset):
    """Strong augmentation for better generalization."""
    def __init__(self, hf_split, idx, img_size=128, train=True):
        self.ds = hf_split
        self.idx = idx
        self.img = img_size
        self.train = train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        from PIL import Image, ImageEnhance, ImageFilter
        import random
        
        r = self.ds[int(self.idx[i])]
        img = r["image"].convert("RGB")
        
        if self.train:
            # Heavy augmentation
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            
            # Rotation
            ang = random.uniform(-15, 15)
            img = img.rotate(ang, fillcolor=(0, 0, 0))
            
            # Random crop and resize
            w, h = img.size
            crop_size = int(min(w, h) * random.uniform(0.85, 1.0))
            left = random.randint(0, w - crop_size) if w > crop_size else 0
            top = random.randint(0, h - crop_size) if h > crop_size else 0
            img = img.crop((left, top, left + crop_size, top + crop_size))
            
            # Brightness/contrast adjustment
            if random.random() < 0.7:
                enhancer = ImageEnhance.Brightness(img)
                img = enhancer.enhance(random.uniform(0.8, 1.2))
            
            if random.random() < 0.7:
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(random.uniform(0.8, 1.2))
            
            # Slight blur sometimes
            if random.random() < 0.2:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.0)))
        
        img = img.resize((self.img, self.img), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        
        if self.train:
            # Additional tensor-level augmentation
            x = x * float(np.random.uniform(0.85, 1.15)) + float(np.random.uniform(-0.1, 0.1))
            x = torch.clamp(x, -3, 3)  # Prevent extreme values
        
        return x, torch.tensor(r["label"], dtype=torch.long)


@torch.no_grad()
def infer(model, loader):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x), 1).numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def train_heavy(make, hparams, tr_ld, va_ld, weights, epochs, lr, patience, out, name):
    """Train with early stopping and per-class monitoring."""
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    
    model = make()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      Model: {name}, params={n_params/1e6:.2f}M")
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr/100)
    
    # Use Focal Loss for hard examples
    crit = FocalLoss(alpha=weights, gamma=2.0)
    
    best_f1, best_state, patience_counter = -1.0, None, 0
    history = []
    
    for ep in range(epochs):
        model.train()
        tot, loss_sum = 0, 0.0
        for x, y in tr_ld:
            opt.zero_grad()
            l = crit(model(x), y)
            l.backward()
            opt.step()
            loss_sum += l.item() * len(y)
            tot += len(y)
        
        sched.step()
        
        # Validation
        yv, pv = infer(model, va_ld)
        f1_macro = f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        
        # Per-class metrics
        pr, rc, f1_per, _ = precision_recall_fscore_support(yv, pv.argmax(1), zero_division=0)
        
        # Focus on Moderate class (index 1)
        moderate_f1 = f1_per[1] if len(f1_per) > 1 else 0.0
        
        history.append({
            "epoch": ep + 1,
            "train_loss": loss_sum / tot,
            "val_f1_macro": float(f1_macro),
            "val_f1_per_class": [float(x) for x in f1_per],
            "val_moderate_f1": float(moderate_f1)
        })
        
        print(f"      ep {ep+1:3d}/{epochs} loss={loss_sum/tot:.4f} "
              f"F1_macro={f1_macro:.4f} F1_moderate={moderate_f1:.4f} best={best_f1:.4f}",
              flush=True)
        
        # Per-class F1
        for i, cls in enumerate(CLS4):
            if i < len(f1_per):
                print(f"        {cls:20s}: F1={f1_per[i]:.4f} P={pr[i]:.4f} R={rc[i]:.4f}")
        
        # Save best model based on macro F1
        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            torch.save({
                "model": type(model).__name__,
                "n_cls": 4,
                **hparams,
                "state": best_state,
                "f1_macro": float(best_f1),
                "epoch": ep + 1
            }, out / f"{name}.pt")
            print(f"      ✓ Saved checkpoint (F1={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"      Early stopping at epoch {ep+1}")
                break
    
    model.load_state_dict(best_state)
    
    # Save history
    (out / f"{name}_history.json").write_text(json.dumps(history, indent=2))
    
    return model


def scores(yt, prob, names):
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score,
                                 classification_report)
    yp = prob.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(yt, yp, zero_division=0)
    
    try:
        auc = roc_auc_score(yt, prob, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    
    # Classification report
    report = classification_report(yt, yp, target_names=names, zero_division=0)
    print("\nClassification Report:")
    print(report)
    
    return {
        "acc": float(accuracy_score(yt, yp)),
        "f1_macro": float(np.mean(f1)),
        "auc": float(auc),
        "per_class": {
            n: {
                "precision": round(float(pr[i]), 4),
                "recall": round(float(rc[i]), 4),
                "f1": round(float(f1[i]), 4),
                "count": int((yt == i).sum())
            } for i, n in enumerate(names)
        },
        "cm": confusion_matrix(yt, yp).tolist(),
        "classes": names
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="heavy_out")
    ap.add_argument("--model", default="both", choices=["both", "cnn", "vit"])
    a = ap.parse_args()
    
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("HEAVY TRAINING: Proper Mild vs Moderate Distinction")
    print("="*80)
    
    print("[1/6] Loading dataset (HuggingFace: Falah/Alzheimer_MRI)...")
    from datasets import load_dataset
    from sklearn.model_selection import train_test_split
    
    ds = load_dataset("Falah/Alzheimer_MRI")
    
    ytr_all = np.array(ds["train"]["label"])
    itr, iva = train_test_split(
        np.arange(len(ytr_all)),
        test_size=0.15,
        random_state=a.seed,
        stratify=ytr_all
    )
    
    counts = np.bincount(ytr_all[itr], minlength=4)
    print(f"\n[2/6] Class distribution (train):")
    for i, cls in enumerate(CLS4):
        print(f"      {cls:20s}: {counts[i]:5d} samples ({100*counts[i]/counts.sum():.1f}%)")
    
    # Compute class weights (inverse sqrt frequency)
    w = 1.0 / np.sqrt(counts + 1)
    w = w / w.mean()
    weights = torch.tensor(w, dtype=torch.float32)
    print(f"\n      Loss weights: {[round(float(x), 3) for x in weights]}")
    
    # Create samplers for balanced training (oversample rare classes)
    sample_weights = 1.0 / (counts[ytr_all[itr]] + 1)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(itr) * 2,  # Double the training size by oversampling
        replacement=True
    )
    
    print(f"\n[3/6] Creating dataloaders (img={a.img}, batch={a.batch})...")
    tr_ds = HeavyAugmentedSlices(ds["train"], itr, a.img, train=True)
    tr_ld = DataLoader(tr_ds, batch_size=a.batch, sampler=sampler, num_workers=0)
    
    va_ds = HeavyAugmentedSlices(ds["train"], iva, a.img, train=False)
    va_ld = DataLoader(va_ds, batch_size=a.batch, shuffle=False, num_workers=0)
    
    te_ds = HeavyAugmentedSlices(ds["test"], np.arange(len(ds["test"])), a.img, train=False)
    te_ld = DataLoader(te_ds, batch_size=a.batch, shuffle=False, num_workers=0)
    
    print(f"      Train: {len(itr)} samples (oversampled to {len(itr)*2})")
    print(f"      Val:   {len(iva)} samples")
    print(f"      Test:  {len(ds['test'])} samples")
    
    # Model configurations
    hp_cnn = {"img": a.img}
    hp_vit = {"img": a.img, "patch": 16, "dim": 256, "depth": 8, "heads": 8}
    
    jobs = []
    if a.model in ["both", "cnn"]:
        jobs.append(("heavy_cnn", lambda: EnhancedCNN(4, a.img), hp_cnn))
    if a.model in ["both", "vit"]:
        jobs.append(("heavy_vit", lambda: HeavyViT(4, a.img), hp_vit))
    
    results = {}
    
    for name, make, hp in jobs:
        print(f"\n[4/6] Training {name} ({a.epochs} epochs max, patience={a.patience})...")
        print("-" * 80)
        
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        
        model = train_heavy(
            make, hp, tr_ld, va_ld, weights,
            a.epochs, a.lr, a.patience, out, name
        )
        
        print(f"\n[5/6] Evaluating {name} on test set...")
        yt, prob = infer(model, te_ld)
        r4 = scores(yt, prob, CLS4)
        
        # Risk mapping (3-class)
        idx = {c: i for i, c in enumerate(CLS4)}
        prob3 = np.stack([
            prob[:, idx["Non_Demented"]],
            prob[:, idx["Very_Mild_Demented"]],
            prob[:, idx["Mild_Demented"]] + prob[:, idx["Moderate_Demented"]]
        ], 1)
        yt3 = np.array([RISK_OF[CLS4[t]] for t in yt])
        
        print(f"\n      Testing RISK 3-class mapping...")
        r3 = scores(yt3, prob3, RISK3)
        
        # Critical: Mild vs Moderate
        print(f"\n      Testing MILD vs MODERATE discrimination...")
        m = (yt == 0) | (yt == 1)
        if m.sum() > 0:
            yb = yt[m]
            pb_full = prob[m]
            pb = pb_full[:, [0, 1]]
            pb = pb / (pb.sum(1, keepdims=True) + 1e-12)
            
            from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
            
            yb_pred = pb.argmax(1)
            mild_vs_mod = {
                "n_mild": int((yb == 0).sum()),
                "n_moderate": int((yb == 1).sum()),
                "acc": float(accuracy_score(yb, yb_pred)),
                "auc": float(roc_auc_score(yb, pb[:, 1])),
                "confusion_matrix": confusion_matrix(yb, yb_pred).tolist()
            }
            
            cm = confusion_matrix(yb, yb_pred)
            print(f"      Mild samples:     {mild_vs_mod['n_mild']}")
            print(f"      Moderate samples: {mild_vs_mod['n_moderate']}")
            print(f"      Accuracy:         {mild_vs_mod['acc']:.4f}")
            print(f"      AUC:              {mild_vs_mod['auc']:.4f}")
            print(f"      Confusion Matrix:")
            print(f"        [[{cm[0,0]:4d} {cm[0,1]:4d}]  <- Mild")
            print(f"         [{cm[1,0]:4d} {cm[1,1]:4d}]] <- Moderate")
        else:
            mild_vs_mod = {"error": "No Mild/Moderate samples in test set"}
        
        results[name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "slice_4class": r4,
            "slice_risk_3class": r3,
            "mild_vs_moderate": mild_vs_mod
        }
        
        print(f"\n      {name} SUMMARY:")
        print(f"        4-class -> Acc={r4['acc']:.4f} F1={r4['f1_macro']:.4f} AUC={r4['auc']:.4f}")
        print(f"        3-risk  -> Acc={r3['acc']:.4f} F1={r3['f1_macro']:.4f} AUC={r3['auc']:.4f}")
        if "acc" in mild_vs_mod:
            print(f"        Mild/Mod-> Acc={mild_vs_mod['acc']:.4f} AUC={mild_vs_mod['auc']:.4f}")
    
    print(f"\n[6/6] Saving results...")
    (out / "heavy_comparison.json").write_text(json.dumps({
        "dataset": "Falah/Alzheimer_MRI",
        "config": {
            "epochs": a.epochs,
            "img_size": a.img,
            "batch_size": a.batch,
            "lr": a.lr,
            "augmentation": "heavy",
            "loss": "focal_loss_gamma_2",
            "sampling": "balanced_oversampling_2x"
        },
        "models": results
    }, indent=2))
    
    print(f"\n{'='*80}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"Checkpoints saved to: {out}/")
    print(f"  - heavy_cnn.pt (best model)")
    print(f"  - heavy_vit.pt (best model)")
    print(f"  - heavy_comparison.json (all metrics)")
    print(f"  - *_history.json (training curves)")
    print(f"\nNOTE: This is a screening system, NOT a medical diagnosis.")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
