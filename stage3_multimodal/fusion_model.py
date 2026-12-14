"""Stage 3 — Multimodal fusion models (torch).

  MRI embedding [Dm] ─┐
                      ├→ fusion → joint rep → P(LOW/MOD/HIGH)
  Cog features/Cog embedding [Dc] ─┘

Models:
  MRIOnly, CogOnly ............ unimodal MLP baselines
  ConcatFusion ................ concat + Transformer baseline
  CrossAttnFusion ............. bidirectional cross-attention + Transformer (the innovation)
                                + modality_dropout for missing-modality robustness
All expose forward(mri, cog) -> logits and modality_weights(mri, cog) -> (w_mri, w_cog).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dims, dropout=0.1):
        super().__init__()
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers[:-2])  # drop last act/dropout

    def forward(self, x):
        return self.net(x)


class MRIOnly(nn.Module):
    def __init__(self, dm=64, hid=64, n_cls=3):
        super().__init__()
        self.net = MLP([dm, hid, n_cls])

    def forward(self, mri, cog=None):
        return self.net(mri)

    def modality_weights(self, mri, cog=None):
        return torch.ones(len(mri), 1), torch.zeros(len(mri), 1)


class CogOnly(nn.Module):
    def __init__(self, dc=10, hid=64, n_cls=3):
        super().__init__()
        self.net = MLP([dc, hid, n_cls])

    def forward(self, mri=None, cog=None):
        return self.net(cog)

    def modality_weights(self, mri=None, cog=None):
        return torch.zeros(len(cog), 1), torch.ones(len(cog), 1)


class ConcatFusion(nn.Module):
    def __init__(self, dm=64, dc=10, hid=64, n_cls=3):
        super().__init__()
        self.mri_p = MLP([dm, hid])
        self.cog_p = MLP([dc, hid])
        self.head = MLP([hid * 2, hid, n_cls])

    def forward(self, mri, cog):
        return self.head(torch.cat([self.mri_p(mri), self.cog_p(cog)], 1))

    def modality_weights(self, mri, cog):
        hm, hc = self.mri_p(mri).abs().mean(1, keepdim=True), \
                 self.cog_p(cog).abs().mean(1, keepdim=True)
        tot = (hm + hc).clamp_min(1e-8)
        return hm / tot, hc / tot


class CrossAttnFusion(nn.Module):
    """Bidirectional cross-attention: MRI queries attend to cog & vice versa."""

    def __init__(self, dm=64, dc=10, hid=64, heads=4, n_cls=3, modality_dropout=0.15):
        super().__init__()
        self.mri_p = MLP([dm, hid])
        self.cog_p = MLP([dc, hid])
        self.m2c = nn.MultiheadAttention(hid, heads, batch_first=True)
        self.c2m = nn.MultiheadAttention(hid, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.head = MLP([hid * 2, hid, n_cls])
        self.mod_drop = modality_dropout
        self._w: tuple[torch.Tensor, torch.Tensor] | None = None

    def _seq(self, v):
        return v.unsqueeze(1)  # (B,1,H) single-token sequences

    def forward(self, mri, cog):
        if self.training and self.mod_drop > 0:  # modality dropout
            if torch.rand(1).item() < self.mod_drop / 2:
                mri = torch.zeros_like(mri)
            elif torch.rand(1).item() < self.mod_drop / 2:
                cog = torch.zeros_like(cog)
        hm, hc = self.mri_p(mri), self.cog_p(cog)
        a_m, w_m = self.m2c(self._seq(hm), self._seq(hc), self._seq(hc))
        a_c, w_c = self.c2m(self._seq(hc), self._seq(hm), self._seq(hm))
        j = torch.cat([self.norm1(hm + a_m.squeeze(1)),
                       self.norm2(hc + a_c.squeeze(1))], 1)
        # contribution proxy: mean attention mass each direction received
        wm = w_c.mean((1, 2))  # cog queries -> mri keys
        wc = w_m.mean((1, 2))  # mri queries -> cog keys
        tot = (wm + wc).clamp_min(1e-8)
        self._w = (wm / tot, wc / tot)
        return self.head(j)

    def modality_weights(self, mri, cog):
        """Ablation-based contribution: how much do logits move when a
        modality is zeroed? More faithful than single-token attention mass."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            full = self.forward(mri, cog)
            no_mri = self.forward(torch.zeros_like(mri), cog)
            no_cog = self.forward(mri, torch.zeros_like(cog))
        if was_training:
            self.train()
        dm = (full - no_mri).abs().mean(1, keepdim=True)
        dc = (full - no_cog).abs().mean(1, keepdim=True)
        tot = (dm + dc).clamp_min(1e-8)
        return dm / tot, dc / tot


def build_fusion(name: str, **kw) -> nn.Module:
    cls = {"mri_only": MRIOnly, "cog_only": CogOnly, "concat": ConcatFusion,
           "cross_attn": CrossAttnFusion}[name]
    import inspect
    keep = {k: v for k, v in kw.items() if k in inspect.signature(cls.__init__).parameters}
    return cls(**keep)
