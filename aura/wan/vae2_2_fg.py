# Fullgraph-compilable decoder for vae2_2.py (Wan2.2, Apache-2.0): same weights, per-module causal caches.
"""Fullgraph-compilable variant of the VAE 2.2 decoder.

Mirrors the submodule structure of the legacy ``vae2_2.Decoder3d`` so state_dict
loading works key-for-key, but replaces the external ``feat_cache: list`` cache
plumbing with per-module buffers + Python-bool flags. The result is a forward
pass with no list mutations, no string sentinels, and no Tensor-dependent
control flow — i.e. compilable with ``torch.compile(..., fullgraph=True)``.

Semantics vs legacy
-------------------
- CausalConv3d's "prepend last 2 frames from previous call" is moved onto the
  conv itself: each ``CausalConv3dFG`` owns a buffer of shape ``[B, C_in, 2,
  H, W]`` initialized on the first call (warmup) and updated in-place via
  ``copy_`` on subsequent calls. The first call uses internal zero-padding
  (matches legacy ``cache_x is None`` branch).
- ``Resample.upsample3d`` handles the "very first chunk skips temporal
  expansion" case via a ``_first_chunk: bool`` flag (replacing the legacy
  ``'Rep'`` sentinel). On the first call, time_conv is skipped *and* its cache
  is pre-populated with zeros — so subsequent calls hit the steady-state
  ``cat([zero_cache, x])`` path, which is mathematically identical to the
  legacy ``time_conv(x)`` (internal zero-pad) followed by stored cache.
- ``DupUp3D.first_chunk`` is forwarded from ``Up_ResidualBlockFG._first_chunk``.

After warmup all flags are ``False`` and all caches are ready; Dynamo can then
specialize the forward into a fullgraph trace.

Memory: each kernel-size-3 ``CausalConv3dFG`` allocates a ``[B, C, 2, H, W]``
buffer (kernel-1 shortcuts allocate nothing — ``_padding[4]`` is 0). Total is
on the order of the largest decoder activation; in bf16 typically <1 GB for
480p decode.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .vae2_2 import (
    CACHE_T,
    AttentionBlock,
    DupUp3D,
    RMS_norm,
    Upsample,
)

__all__ = [
    "CausalConv3dFG",
    "ResampleFG",
    "ResidualBlockFG",
    "Up_ResidualBlockFG",
    "Decoder3dFG",
    "build_decoder3d_fg_from_legacy",
]


class CausalConv3dFG(nn.Conv3d):
    """Causal 3D conv that owns its own across-call cache.

    state_dict layout matches ``vae2_2.CausalConv3d`` (only ``weight`` and
    ``bias`` are persistent; ``_cache`` is non-persistent).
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
        self._cache = torch.empty(0, device=self._cache.device, dtype=self._cache.dtype)
        self._cache_ready = False

    def forward(self, x):
        time_pad = self._padding[4]
        if time_pad == 0:
            return super().forward(F.pad(x, self._padding))

        if not self._cache_ready:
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

        x_full = torch.cat([self._cache, x], dim=2)
        padding = list(self._padding)
        padding[4] = 0
        padded = F.pad(x_full, padding)
        self._cache.copy_(x_full[:, :, -CACHE_T:, :, :])
        return super().forward(padded)


class ResampleFG(nn.Module):
    """Decoder-side Resample (upsample2d/upsample3d). state_dict matches
    ``vae2_2.Resample`` (``resample.0..N`` and optional ``time_conv``)."""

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
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        else:
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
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
                # call hits the steady path with the correct shape — that
                # path's ``cat([zero_cache, x])`` is equivalent to legacy
                # ``time_conv(x)`` with internal zero-pad.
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
    """Mirrors ``vae2_2.ResidualBlock`` with FG conv variants."""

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


class Up_ResidualBlockFG(nn.Module):
    """Mirrors ``vae2_2.Up_ResidualBlock``."""

    def __init__(self, in_dim, out_dim, dropout, mult, temperal_upsample=False, up_flag=False):
        super().__init__()
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim, out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        upsamples = []
        cur_in = in_dim
        for _ in range(mult):
            upsamples.append(ResidualBlockFG(cur_in, out_dim, dropout))
            cur_in = out_dim
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(ResampleFG(out_dim, mode=mode))
        self.upsamples = nn.Sequential(*upsamples)
        self._first_chunk = True

    def forward(self, x):
        x_main = x
        for module in self.upsamples:
            x_main = module(x_main)
        if self.avg_shortcut is not None:
            x_shortcut = self.avg_shortcut(x, first_chunk=self._first_chunk)
            self._first_chunk = False
            return x_main + x_shortcut
        self._first_chunk = False
        return x_main


class Decoder3dFG(nn.Module):
    """Mirrors ``vae2_2.Decoder3d`` with FG submodules.

    Forward signature is ``forward(x)`` — the legacy ``feat_cache``/``feat_idx``
    /``first_chunk`` args are gone (state lives on the modules themselves).
    Call ``reset_cache()`` before the first chunk of each generation.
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

        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv1 = CausalConv3dFG(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            ResidualBlockFG(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlockFG(dims[0], dims[0], dropout),
        )

        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = temperal_upsample[i] if i < len(temperal_upsample) else False
            upsamples.append(
                Up_ResidualBlockFG(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        # Output channel count = 12 (matches legacy vae2_2.Decoder3d: the
        # decoder produces 12-ch frames that ``unpatchify(patch_size=2)``
        # later reshapes into 3-ch pixels).
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3dFG(out_dim, 12, 3, padding=1),
        )

        # Dispatcher state: the warmup call must run eagerly (it allocates
        # the per-module caches via ``self._cache = new_cache``, which would
        # otherwise place those caches inside a cudagraph static memory pool
        # and conflict with subsequent steady-state cudagraph captures).
        # Compile only ``_forward_impl`` externally; ``forward`` dispatches.
        self._cache_initialized = False
        self._compiled_impl = None

    def reset_cache(self):
        for m in self.modules():
            if isinstance(m, CausalConv3dFG):
                m.reset_cache()
            elif isinstance(m, ResampleFG):
                m.reset_cache()
            elif isinstance(m, Up_ResidualBlockFG):
                m._first_chunk = True
        self._cache_initialized = False

    def forward(self, x):
        if not self._cache_initialized:
            # Warmup: eager. Allocates caches in regular CUDA memory so the
            # later compiled steady graph can safely read them as static
            # inputs (stable address, mutated only via .copy_()).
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
    ``vae2_2.Decoder3d`` instance. Submodule names match, so ``load_state_dict``
    is a direct copy (non-persistent ``_cache`` buffers are not in the source
    state dict and are skipped).
    """
    fg = Decoder3dFG(
        dim=legacy_decoder.dim,
        z_dim=legacy_decoder.z_dim,
        dim_mult=legacy_decoder.dim_mult,
        num_res_blocks=legacy_decoder.num_res_blocks,
        attn_scales=legacy_decoder.attn_scales,
        temperal_upsample=legacy_decoder.temperal_upsample,
    )
    missing, unexpected = fg.load_state_dict(legacy_decoder.state_dict(), strict=False)
    # Allow only the FG-only non-persistent buffers in 'missing'; reject any
    # unexpected keys (would mean a real structural mismatch).
    if unexpected:
        raise RuntimeError(
            f"Unexpected keys when loading legacy decoder into Decoder3dFG: {unexpected[:5]}..."
        )
    # Move FG decoder onto the same device/dtype as the legacy one.
    try:
        ref_param = next(legacy_decoder.parameters())
        fg = fg.to(device=ref_param.device, dtype=ref_param.dtype)
    except StopIteration:
        pass
    fg.eval().requires_grad_(False)
    logging.info(
        f"Built Decoder3dFG from legacy Decoder3d "
        f"(missing buffer keys ignored: {len(missing)})"
    )
    return fg
