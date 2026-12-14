"""Vision Transformer for 3D MRI -> MRI embedding.

Two paths:
  A) MONAI Swin UNETR / ViT encoder (preferred for 3D) — needs `monai`.
  B) Pure-PyTorch compact 3D ViT (no extra deps beyond torch) — good default for
     college GPUs / Colab; replace with pretrained weights when available.

Both expose: forward(x) -> logits, and encode(x) -> embedding vector.
Requires: torch (see ../requirements-full.txt).
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ------------------------------------------------------------- Path B: compact 3D ViT

class PatchEmbed3D(nn.Module):
    def __init__(self, in_ch=1, embed_dim=192, patch=16):
        super().__init__()
        self.proj = nn.Conv3d(in_ch, embed_dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)                      # (B, E, d, h, w)
        return x.flatten(2).transpose(1, 2)   # (B, N, E)


class CompactViT3D(nn.Module):
    """Small 3D ViT: patch-embed -> CLS token + pos emb -> Transformer -> head.

    Input: (B, 1, D, H, W), D/H/W divisible by patch (default 128^3 / 16 = 8^3 = 512 tokens).
    """

    def __init__(self, in_ch=1, img_size=128, patch=16, embed_dim=192,
                 depth=6, heads=6, mlp_ratio=4.0, num_classes=3,
                 dropout=0.1, embed_out=256):
        super().__init__()
        assert img_size % patch == 0
        self.n_patches = (img_size // patch) ** 3
        self.patch_embed = PatchEmbed3D(in_ch, embed_dim, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, 1 + self.n_patches, embed_dim))
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=heads,
                                           dim_feedforward=int(embed_dim * mlp_ratio),
                                           dropout=dropout, batch_first=True,
                                           activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.embed_head = nn.Sequential(nn.Linear(embed_dim, embed_out), nn.GELU(),
                                        nn.Dropout(dropout))
        self.classifier = nn.Linear(embed_out, num_classes)
        nn.init.trunc_normal_(self.pos, std=0.02);
        nn.init.trunc_normal_(self.cls, std=0.02)

    def encode(self, x):
        t = self.patch_embed(x)
        t = torch.cat([self.cls.expand(x.size(0), -1, -1), t], dim=1) + self.pos
        t = self.norm(self.blocks(t))
        return self.embed_head(t[:, 0])       # CLS -> embedding

    def forward(self, x):
        return self.classifier(self.encode(x))


# ------------------------------------------------- Path A: MONAI Swin/ViT encoder

def build_monai_vit(spatial_dims=3, in_channels=1, img_size=128,
                    num_classes=3, embed_out=256):
    """SwinTransformer encoder + embedding head (MONAI). Falls back to ViT."""
    try:
        from monai.networks.nets import SwinTransformer, ViT  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("monai not installed — use CompactViT3D or pip install monai") from e

    class MonaiWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            try:
                self.enc = SwinTransformer(spatial_dims=spatial_dims,
                                           in_chans=in_channels,
                                           embed_dim=96, window_size=7,
                                           depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24),
                                           mlp_ratio=4.0, qkv_bias=True,
                                           drop_rate=0.1, attn_drop_rate=0.1,
                                           use_checkpoint=False)
                feat = 768
            except Exception:
                self.enc = ViT(spatial_dims=spatial_dims, in_channels=in_channels,
                               img_size=img_size, patch_size=16, hidden_size=192,
                               mlp_dim=768, num_layers=6, num_heads=6,
                               classification=True)
                feat = 192
            self._feat = feat
            self.embed_head = nn.Sequential(nn.Linear(feat, embed_out), nn.GELU())
            self.classifier = nn.Linear(embed_out, num_classes)

        def encode(self, x):
            h = self.enc(x)
            if isinstance(h, (tuple, list)):
                h = h[0]
            if h.dim() == 5:  # feature map -> global mean
                h = h.mean(dim=(2, 3, 4))
            elif h.dim() == 3:  # tokens -> CLS/first
                h = h[:, 0]
            return self.embed_head(h)

        def forward(self, x):
            return self.classifier(self.encode(x))

    m = MonaiWrapper()
    print(f"built MONAI encoder (feat={m._feat} -> emb={embed_out})")
    return m


def build_model(name="compact_vit", **kw):
    name = name.lower()
    if name in ("compact_vit", "vit", "vit3d"):
        return CompactViT3D(**kw)
    if name in ("swin", "monai", "monai_swin", "monai_vit"):
        return build_monai_vit(**{k: v for k, v in kw.items()
                                  if k in ("spatial_dims", "in_channels", "img_size",
                                           "num_classes", "embed_out")})
    raise ValueError(f"unknown model {name!r}")


def save_embeddings(model: nn.Module, loader, device: str, out_path: str):
    """Save MRI embeddings for Stage 3 multimodal fusion."""
    import numpy as np
    model.eval()
    embs, labels, ids = [], [], []
    with torch.no_grad():
        for x, y, sid in loader:
            embs.append(model.encode(x.to(device)).cpu().numpy())
            labels.append(y.numpy());
            ids.extend(list(sid))
    np.savez(out_path, embeddings=np.concatenate(embs),
             labels=np.concatenate(labels), ids=np.array(ids))
    print(f"embeddings -> {out_path} {np.concatenate(embs).shape}")
