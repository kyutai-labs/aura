# Fullgraph-compilable decoder for vae2_1.py (Wan2.2, Apache-2.0): same weights, per-module causal caches.
"""Fullgraph-compilable variant of the VAE 2.1 (16ch) decoder.

Direct analogue of ``vae2_2_fg.py`` but for ``vae2_1.Decoder3d``. Mirrors that
decoder's submodule structure so ``state_dict`` loading is key-for-key, while
replacing the external ``feat_cache: list`` + ``'Rep'`` sentinel plumbing with
per-module buffers and Python-bool flags. The forward pass then has no list
mutations, no string sentinels, and no Tensor-dependent control flow — i.e. it
is compilable with ``torch.compile(..., fullgraph=True)``.

Differences vs the 2.2 FG decoder
----------------------------------
- 2.1's ``Decoder3d.upsamples`` is a *flat* ``nn.Sequential`` of
  ``ResidualBlock`` / ``Resample`` (no ``Up_ResidualBlock`` / ``DupUp3D`` /
  avg-shortcut), so there is no ``Up_ResidualBlockFG`` here.
- The decoder-side ``Resample`` halves channels (``Conv2d(dim, dim // 2, ...)``).
- The head outputs 3 channels directly (no 12ch → ``unpatchify`` step).

Cache semantics are identical to the 2.2 FG decoder (see that module's
docstring): ``CausalConv3dFG`` owns a ``[B, C_in, CACHE_T, H, W]`` buffer updated
in-place via ``copy_`` after warmup, and ``ResampleFG`` handles the "first chunk
skips temporal expansion" case with a ``_first_chunk`` bool that pre-populates
the ``time_conv`` cache with zeros (equivalent to the legacy ``'Rep'`` path).
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .vae2_1 import (
    CACHE_T,
    AttentionBlock,
    RMS_norm,
    Upsample,
)

__all__ = [
    "CausalConv3dFG",
    "ResampleFG",
    "ResidualBlockFG",
    "Decoder3dFG",
    "build_decoder3d_fg_from_legacy",
]


class CausalConv3dFG(nn.Conv3d):
    """Causal 3D conv that owns its own across-call cache.

    state_dict layout matches ``vae2_1.CausalConv3d`` (only ``weight`` and
    ``bias`` are persistent; ``_cache`` is a non-persistent buffer).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2], self.padding[2],
            self.padding[1], self.padding[1],
            2 * self.padding[0], 0,
        )
        self.padding = (0, 0, 0)
        self.register_buffer("_cache", torch.empty(0), persistent=False)
        self._cache_ready = False

    def reset_cache(self):
        self._cache = torch.empty(
            0, device=self._cache.device, dtype=self._cache.dtype
        )
        self._cache_ready = False

    def forward(self, x):
        time_pad = self._padding[4]
        if time_pad == 0:
            # kernel-size-1 (or no temporal padding): no across-call cache.
            return super().forward(F.pad(x, self._padding))

        if not self._cache_ready:
            # Warmup call: internal zero-pad on time (matches legacy
            # ``cache_x is None`` branch), then seed the cache from the tail.
            padded = F.pad(x, self._padding)
            t = x.shape[2]
            if t >= CACHE_T:
                new_cache = x[:, :, -CACHE_T:, :, :].clone()
            else:
                zpad = torch.zeros(
                    x.shape[0], x.shape[1], CACHE_T - t, x.shape[3], x.shape[4],
                    device=x.device, dtype=x.dtype,
                )
                new_cache = torch.cat([zpad, x], dim=2)
            self._cache = new_cache
            self._cache_ready = True
            return super().forward(padded)

        # Steady state: prepend cached frames, no temporal zero-pad.
        x_full = torch.cat([self._cache, x], dim=2)
        padding = list(self._padding)
        padding[4] = 0
        padded = F.pad(x_full, padding)
        self._cache.copy_(x_full[:, :, -CACHE_T:, :, :])
        return super().forward(padded)


class ResampleFG(nn.Module):
    """Decoder-side Resample (upsample2d/upsample3d) for VAE2.1.

    state_dict matches ``vae2_1.Resample``: ``resample.0`` (Upsample, no params)
    + ``resample.1`` (Conv2d, ``dim -> dim // 2``) and, for upsample3d, an extra
    ``time_conv``.
    """

    def __init__(self, dim, mode):
        assert mode in ("upsample2d", "upsample3d"), (
            f"FG decoder only supports upsample modes, got {mode}"
        )
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
        else:
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
            self.time_conv = CausalConv3dFG(
                dim, dim * 2, (3, 1, 1), padding=(1, 0, 0)
            )
            self._first_chunk = True

    def reset_cache(self):
        if hasattr(self, "time_conv"):
            self.time_conv.reset_cache()
            self._first_chunk = True

    def forward(self, x):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if self._first_chunk:
                # Skip time_conv & temporal expansion (matches legacy 'Rep'
                # init). Pre-populate time_conv's cache with zeros so the next
                # call hits the steady path with the correct shape — that path's
                # ``cat([zero_cache, x])`` is equivalent to the legacy
                # ``time_conv(x)`` (internal zero-pad) followed by stored cache.
                self.time_conv._cache = torch.zeros(
                    b, c, CACHE_T, h, w, device=x.device, dtype=x.dtype,
                )
                self.time_conv._cache_ready = True
                self._first_chunk = False
            else:
                x = self.time_conv(x)
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), dim=3)
                x = x.reshape(b, c, t * 2, h, w)

        t_new = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t_new)
        return x


class ResidualBlockFG(nn.Module):
    """Mirrors ``vae2_1.ResidualBlock`` with FG conv variants."""

    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3dFG(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3dFG(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = (
            CausalConv3dFG(in_dim, out_dim, 1)
            if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x):
        h = self.shortcut(x)
        return self.residual(x) + h


class Decoder3dFG(nn.Module):
    """Mirrors ``vae2_1.Decoder3d`` with FG submodules.

    Forward signature is ``forward(x)`` — the legacy ``feat_cache``/``feat_idx``
    args are gone (state lives on the modules themselves). Call ``reset_cache()``
    before the first chunk of each generation.
    """

    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_upsample=[False, True, True],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        # dimensions (identical derivation to vae2_1.Decoder3d)
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)

        self.conv1 = CausalConv3dFG(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            ResidualBlockFG(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlockFG(dims[0], dims[0], dropout),
        )

        # upsample blocks — replicate the legacy loop 1:1 so submodule ordering
        # (and therefore state_dict keys) match.
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i == 1 or i == 2 or i == 3:
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlockFG(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
                upsamples.append(ResampleFG(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)

        # Output: 3 channels directly (no unpatchify for VAE2.1).
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3dFG(out_dim, 3, 3, padding=1),
        )

        # Dispatcher state: the warmup call runs eagerly (it allocates the
        # per-module caches, which must live outside any cudagraph static pool
        # so 'reduce-overhead' steady captures can read them as stable inputs).
        self._cache_initialized = False
        self._compiled_impl = None

    def reset_cache(self):
        for m in self.modules():
            if isinstance(m, CausalConv3dFG):
                m.reset_cache()
            elif isinstance(m, ResampleFG):
                m.reset_cache()
        self._cache_initialized = False

    def forward(self, x):
        if not self._cache_initialized:
            # Warmup: eager. Allocates caches in regular CUDA memory so the
            # later compiled steady graph can read them as static inputs
            # (stable address, mutated only via .copy_()).
            out = self._forward_impl(x)
            self._cache_initialized = True
            return out
        if self._compiled_impl is not None:
            return self._compiled_impl(x)
        return self._forward_impl(x)

    def _forward_impl(self, x):
        x = self.conv1(x)
        x = self.middle(x)
        x = self.upsamples(x)
        x = self.head(x)
        return x


def build_decoder3d_fg_from_legacy(legacy_decoder):
    """Construct a ``Decoder3dFG`` with the same config & weights as a legacy
    ``vae2_1.Decoder3d`` instance. Submodule names match, so ``load_state_dict``
    is a direct copy (non-persistent ``_cache`` buffers are skipped)."""
    fg = Decoder3dFG(
        dim=legacy_decoder.dim,
        z_dim=legacy_decoder.z_dim,
        dim_mult=legacy_decoder.dim_mult,
        num_res_blocks=legacy_decoder.num_res_blocks,
        attn_scales=legacy_decoder.attn_scales,
        temperal_upsample=legacy_decoder.temperal_upsample,
    )
    missing, unexpected = fg.load_state_dict(
        legacy_decoder.state_dict(), strict=False
    )
    if unexpected:
        raise RuntimeError(
            f"Unexpected keys when loading legacy decoder into Decoder3dFG: "
            f"{unexpected[:5]}..."
        )
    try:
        ref_param = next(legacy_decoder.parameters())
        fg = fg.to(device=ref_param.device, dtype=ref_param.dtype)
    except StopIteration:
        pass
    fg.eval().requires_grad_(False)
    logging.info(
        f"Built Decoder3dFG (vae2_1) from legacy Decoder3d "
        f"(missing buffer keys ignored: {len(missing)})"
    )
    return fg
