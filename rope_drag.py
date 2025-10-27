# flux/rope_drag.py
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from .math import rope  # your existing rope() function


# -----------------------------
#  Utilities: masks & schedules
# -----------------------------

def gaussian_blur_2d(x: Tensor, k: int = 7, sigma: float = 3.0) -> Tensor:
    if k <= 1:
        return x
    device, dtype = x.device, x.dtype
    xs = torch.arange(k, device=device, dtype=dtype) - (k - 1) / 2
    kern1d = torch.exp(-(xs**2) / (2 * sigma**2))
    kern1d = kern1d / kern1d.sum()
    k2d = torch.outer(kern1d, kern1d)[None, None]  # [1,1,k,k]
    return F.conv2d(x, k2d, padding=k // 2)

def lerp(a: Tensor, b: Tensor, t: float | Tensor) -> Tensor:
    return a * (1.0 - t) + b * t

def ramp_schedule(step: int, T0: int, start: float = 1.0, end: float = 0.0) -> float:
    if T0 <= 1: 
        return end
    step = max(0, min(step, T0 - 1))
    return float(start + (end - start) * (step / (T0 - 1)))


# --------------------------------------------
#  Dense flow from handle→target drag pairs
# --------------------------------------------
# Lightweight, training-free dense displacement:
#  - Smoothly spreads each handle displacement with a Gaussian kernel
#  - Normalized by per-pixel weight sum (behaves like MLS with radial basis)
#
# Args:
#   H_img,W_img: image resolution (pixels)
#   handles, targets: lists of (x,y) in *pixel* coords (0..W-1, 0..H-1)
#   sigma_px: spread radius (pixels)
#
# Returns: flow_uv_img [1,2,H_img,W_img] in pixels (+x right, +y down)
def build_dense_flow_from_drags(
    H_img: int, W_img: int,
    handles: List[Tuple[float,float]],
    targets: List[Tuple[float,float]],
    sigma_px: float = 48.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    assert len(handles) == len(targets) and len(handles) > 0
    device = device or torch.device("cpu")
    yy, xx = torch.meshgrid(
        torch.arange(H_img, device=device, dtype=dtype),
        torch.arange(W_img, device=device, dtype=dtype),
        indexing="ij"
    )  # [H,W]
    num = torch.zeros(2, H_img, W_img, device=device, dtype=dtype)
    den = torch.zeros(1, H_img, W_img, device=device, dtype=dtype) + 1e-8
    inv2s2 = 1.0 / (2.0 * sigma_px * sigma_px)

    for (xh, yh), (xt, yt) in zip(handles, targets):
        dx = float(xt - xh); dy = float(yt - yh)
        w = torch.exp(-((xx - xh) ** 2 + (yy - yh) ** 2) * inv2s2)  # [H,W]
        num[0] += w * dx
        num[1] += w * dy
        den[0] += w

    flow = num / den  # [2,H,W]
    return flow.unsqueeze(0)  # [1,2,H,W]


# --------------------------------------------------
#  Token-grid conversion + cumulative axis offsets
# --------------------------------------------------

def make_token_flow(
    flow_uv_img: Tensor,   # [1,2,H_img,W_img] in pixels
    mask_img: Tensor,      # [1,1,H_img,W_img] in [0,1]
    H_toks: int, W_toks: int,
    patch_px: int,         # pixels per token (e.g., 16 if your seq packs 2x2 @ stride 8)
    blur_px: int = 7,
    strength: float = 1.0,
) -> Tuple[Tensor, Tensor]:
    # downsample to token grid
    flow_uv_tok = F.interpolate(flow_uv_img, size=(H_toks, W_toks), mode="bilinear", align_corners=False)
    mask_tok    = F.interpolate(mask_img,    size=(H_toks, W_toks), mode="bilinear", align_corners=False)

    # convert pixels → token units
    flow_uv_tok = flow_uv_tok / float(patch_px)

    # soften mask border
    if blur_px > 0:
        mask_tok = gaussian_blur_2d(mask_tok, k=blur_px, sigma=max(1.0, blur_px/3))

    flow_uv_tok = flow_uv_tok * mask_tok * strength
    return flow_uv_tok, mask_tok  # [1,2,Ht,Wt], [1,1,Ht,Wt]

def cumulative_axis_offsets(flow_uv_tok: Tensor) -> Tuple[Tensor, Tensor]:
    # flow_uv_tok: [1,2,Ht,Wt] = (u,v) in token units (+x right, +y down)
    u = flow_uv_tok[:, 0]    # [1,Ht,Wt]
    v = flow_uv_tok[:, 1]
    v_cum = torch.cumsum(v, dim=1)  # over rows (y)
    u_cum = torch.cumsum(u, dim=2)  # over cols (x)

    B, Ht, Wt = v_cum.shape
    ys = torch.arange(Ht, device=v_cum.device, dtype=v_cum.dtype).view(1, Ht, 1).expand(B, Ht, Wt)
    xs = torch.arange(Wt, device=u_cum.device, dtype=u_cum.dtype).view(1, 1, Wt).expand(B, Ht, Wt)

    y_warp = ys + v_cum
    x_warp = xs + u_cum
    return y_warp.unsqueeze(1), x_warp.unsqueeze(1)  # [B,1,Ht,Wt]


# -------------------------------------------------------
#  Build warped RoPE (push / pull / both) for image seq
# -------------------------------------------------------

@dataclass
class DragRoPESettings:
    # schedules for first T0 steps
    T0_src: int = 10      # push fadeout length
    T0_dst: int = 12      # pull fadeout length
    alpha_src0: float = 0.6   # initial push strength
    alpha_dst0: float = 1.0   # initial pull strength
    # use push/pull toggles
    use_push: bool = True
    use_pull: bool = True
    # restrict to mid-frequency channels (avoid color drift)
    freq_keep_ratio_low: float = 0.0   # keep from 0% (lowest) ...
    freq_keep_ratio_high: float = 1.0  # ... to 100% (highest). Leave [0,1] for all.

class DragRoPE:
    """
    Builds a mask-aware, bidirectional (push–pull) warped RoPE for Flux image tokens.
    """
    def __init__(self, axes_dim: List[int], theta: int, patch_px: int):
        self.axes_dim = axes_dim  # e.g. [Dh, Dw]
        self.theta    = theta
        self.patch_px = patch_px

    @staticmethod
    def _rope_axis(pos_flat: Tensor, dim_axis: int, theta: int) -> Tensor:
        # pos_flat: [B, L]
        return rope(pos_flat, dim_axis, theta)  # [B, L, dim_axis, 2, 2]

    def _build_axiswise(self, y_pos_flat: Tensor, x_pos_flat: Tensor,
                        keep_low: float, keep_high: float) -> Tensor:
        Dh, Dw = self.axes_dim
        pe_y = self._rope_axis(y_pos_flat, Dh, self.theta)  # [B,L,Dh,2,2]
        pe_x = self._rope_axis(x_pos_flat, Dw, self.theta)  # [B,L,Dw,2,2]

        # optional: zero-out hi/lo frequency bands
        def band_mask(D: int) -> Tensor:
            lo = int(math.floor(keep_low * D))
            hi = int(math.ceil(keep_high * D))
            m = torch.zeros(D, device=y_pos_flat.device, dtype=y_pos_flat.dtype)
            if hi > lo:
                m[lo:hi] = 1.0
            return m  # [D]

        if (keep_low > 0.0) or (keep_high < 1.0):
            by = band_mask(Dh).view(1,1,Dh,1,1)
            bx = band_mask(Dw).view(1,1,Dw,1,1)
            pe_y = pe_y * by
            pe_x = pe_x * bx

        pe_img = torch.cat([pe_y, pe_x], dim=-3)  # [B,L,Dh+Dw,2,2]
        return pe_img.unsqueeze(1)                 # [B,1,L,D,2,2]

    def _compose_img_pe(self,
                        Ht: int, Wt: int,
                        mask_src: Tensor, mask_dst: Tensor,
                        y_warp_src: Tensor, x_warp_src: Tensor,
                        y_warp_dst: Tensor, x_warp_dst: Tensor,
                        alpha_src: float, alpha_dst: float,
                        keep_low: float, keep_high: float) -> Tensor:
        """
        Build final image pe with push (src) and pull (dst) blended into default.
        mask_*: [B,1,Ht,Wt], y/x_warp_*: [B,1,Ht,Wt]
        """
        B = y_warp_src.shape[0]
        ys = torch.arange(Ht, device=y_warp_src.device, dtype=y_warp_src.dtype).view(1,1,Ht,1).expand(B,1,Ht,Wt)
        xs = torch.arange(Wt, device=y_warp_src.device, dtype=y_warp_src.dtype).view(1,1,1,Wt).expand(B,1,Ht,Wt)

        # default integer positions
        y_def = ys; x_def = xs

        # flatten
        def flat(u): return rearrange(u, "b c h w -> b (h w)")

        y_def_f = flat(y_def); x_def_f = flat(x_def)
        y_src_f = flat((1-mask_src)*y_def + mask_src*y_warp_src)
        x_src_f = flat((1-mask_src)*x_def + mask_src*x_warp_src)

        # reverse-warp for destination (pull): new tokens behave as old
        # here, we reflect the displacement: y_dst = y_def - (y_warp_src - y_def at corresponding src)
        # equivalently, use provided y_warp_dst/x_warp_dst if computed (below we compute symmetrically)
        y_dst_f = flat((1-mask_dst)*y_def + mask_dst*y_warp_dst)
        x_dst_f = flat((1-mask_dst)*x_def + mask_dst*x_warp_dst)

        # construct default pe once
        pe_def = self._build_axiswise(y_def_f, x_def_f, keep_low, keep_high)  # [B,1,L,D,2,2]

        # push & pull
        pe_push = self._build_axiswise(y_src_f, x_src_f, keep_low, keep_high)
        pe_pull = self._build_axiswise(y_dst_f, x_dst_f, keep_low, keep_high)

        # blend per region
        # We implement blending by constructing separate PEs and mixing by masks after apply_rope.
        # Simpler: form a *single* PE by convex combination in RoPE space:
        pe_img = pe_def.clone()
        if alpha_src > 0:
            pe_img = lerp(pe_img, pe_push, alpha_src)
        if alpha_dst > 0:
            pe_img = lerp(pe_img, pe_pull, alpha_dst)
        return pe_img  # [B,1,L,D,2,2]

    def build_img_pe(
        self,
        Ht: int, Wt: int,
        mask_src_tok: Tensor,   # [B,1,Ht,Wt]  src (original) region
        mask_dst_tok: Tensor,   # [B,1,Ht,Wt]  dst (advected) region
        flow_tok: Tensor,       # [B,2,Ht,Wt]  token-units flow (+x right, +y down)
        step_idx: int, settings: DragRoPESettings
    ) -> Tensor:
        # cumulative offsets (source push)
        y_warp_src, x_warp_src = cumulative_axis_offsets(flow_tok)  # [B,1,Ht,Wt]

        # pull: reverse displacement (approx by negative cumulative offsets)
        y_warp_dst = (torch.arange(Ht, device=flow_tok.device, dtype=flow_tok.dtype)
                      .view(1,1,Ht,1).expand_as(y_warp_src))
        x_warp_dst = (torch.arange(Wt, device=flow_tok.device, dtype=flow_tok.dtype)
                      .view(1,1,1,Wt).expand_as(x_warp_src))
        # subtract cumulative offsets only in dst (so dst behaves like src)
        y_warp_dst = y_warp_dst - (y_warp_src - y_warp_dst) * mask_dst_tok
        x_warp_dst = x_warp_dst - (x_warp_src - x_warp_dst) * mask_dst_tok

        # schedules
        alpha_src = settings.alpha_src0 * (ramp_schedule(step_idx, settings.T0_src) if settings.use_push else 0.0)
        alpha_dst = settings.alpha_dst0 * (ramp_schedule(step_idx, settings.T0_dst) if settings.use_pull else 0.0)

        return self._compose_img_pe(
            Ht, Wt,
            mask_src_tok, mask_dst_tok,
            y_warp_src, x_warp_src,
            y_warp_dst, x_warp_dst,
            alpha_src, alpha_dst,
            settings.freq_keep_ratio_low,
            settings.freq_keep_ratio_high
        )


# -----------------------------
#  High-level helper per step
# -----------------------------

def build_full_pe_for_flux(
    pe_embedder,              # your EmbedND instance (for shapes & defaults)
    txt_ids: Tensor,          # [B, L_txt, 3]
    img_ids: Tensor,          # [B, L_img, 3]
    mask_src_img: Tensor,     # [B,1,H_img,W_img] original mask in *pixels*
    flow_uv_img: Tensor,      # [B,2,H_img,W_img] in *pixels* (from drags)
    Ht: int, Wt: int,         # token grid
    patch_px: int,            # pixels per token
    step_idx: int,
    rope_drag: DragRoPE,
    settings: DragRoPESettings,
) -> Tensor:
    """
    Returns pe: [B, 1, (L_txt+L_img), D, 2, 2]
    - text part is *unwarped* (default)
    - image part is push–pull warped
    """
    B = img_ids.shape[0]

    # map source mask to token grid; derive destination mask by warping centers
    mask_src_tok = F.interpolate(mask_src_img, size=(Ht, Wt), mode="bilinear", align_corners=False).clamp(0,1)
    # advect mask roughly by forward flow (single step and blur)
    flow_uv_tok, _ = make_token_flow(flow_uv_img, mask_src_img, Ht, Wt, patch_px, blur_px=0, strength=1.0)
    # forward warp: sample mask at (x - u, y - v)
    yy, xx = torch.meshgrid(
        torch.linspace(0, Ht - 1, Ht, device=mask_src_tok.device),
        torch.linspace(0, Wt - 1, Wt, device=mask_src_tok.device),
        indexing="ij"
    )
    grid_x = (xx - flow_uv_tok[:,0, ...]).clamp(0, Wt - 1)
    grid_y = (yy - flow_uv_tok[:,1, ...]).clamp(0, Ht - 1)
    # normalize to [-1,1] for grid_sample
    gx = (grid_x / max(1, Wt - 1)) * 2 - 1
    gy = (grid_y / max(1, Ht - 1)) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)  # [B,Ht,Wt,2]
    mask_dst_tok = F.grid_sample(mask_src_tok, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    # soften
    mask_src_tok = gaussian_blur_2d(mask_src_tok, 7, 3.0)
    mask_dst_tok = gaussian_blur_2d(mask_dst_tok, 7, 3.0)

    # reuse the token flow built above with softness
    flow_tok, _ = make_token_flow(flow_uv_img, mask_src_img, Ht, Wt, patch_px, blur_px=7, strength=1.0)

    # build warped image PE
    pe_img = rope_drag.build_img_pe(
        Ht, Wt, mask_src_tok, mask_dst_tok, flow_tok, step_idx, settings
    )  # [B,1,L_img,D,2,2]

    # build default text PE (unwarped)
    pe_txt = pe_embedder(txt_ids)  # [B,1,L_txt,D,2,2]

    # concat
    pe = torch.cat([pe_txt, pe_img], dim=2)  # [B,1,L_txt+L_img,D,2,2]
    return pe
