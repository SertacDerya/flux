import torch
from einops import rearrange
from torch import Tensor
import torch.nn.functional as F


def attention(q: Tensor, k: Tensor, v: Tensor, pe: Tensor) -> Tensor:
    q, k = apply_rope(q, k, pe)

    x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    x = rearrange(x, "B H L D -> B L (H D)")

    return x


def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)

# -------------------------------
# utilities: schedules & identity
# -------------------------------
def lerp(a, b, t):  # t in [0,1]
    return a * (1.0 - t) + b * t

def ramp_down(step: int, T0: int) -> float:
    """early-step weight: 1→0 over first T0 steps"""
    if step >= T0: return 0.0
    if T0 <= 1:    return 0.0
    return 1.0 - (step / float(T0 - 1))

def identity_pe(B: int, L: int, D_total: int, device, dtype=torch.float32):
    """make 'do-nothing' RoPE: 2x2 identity for every 2-dim pair."""
    assert D_total % 2 == 0
    # cos=1, sin=0  => [[1,0],[0,1]] per pair
    cos = torch.ones(B, 1, L, D_total//2, 1, device=device, dtype=dtype)
    zeros = torch.zeros_like(cos)
    # [B,1,L,D/2,2,2]
    return torch.stack([cos, zeros, zeros, cos], dim=-1)  # cos,-sin,sin,cos


# -----------------------------
# core: token-grid warp builder
# -----------------------------
def _downsample_to_tokens(tensor_hw, H_toks, W_toks, mode="bilinear"):
    # tensor_hw: [B,C,H,W] or [B,1,H,W]; returns [B,C,H_toks,W_toks]
    return F.interpolate(tensor_hw, size=(H_toks, W_toks),
                         mode=mode, align_corners=False if mode=="bilinear" else None)

def _advect_mask(mask_src, flow_uv, normalize_xy=True):
    """
    make a destination mask by warping source mask with forward flow (approx.).
    mask_src: [B,1,H,W], flow_uv: [B,2,H,W] in token units
    returns M_dst in [0,1]
    """
    B, _, H, W = mask_src.shape
    # grid_sample expects normalized coords in [-1,1]
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=mask_src.device),
        torch.linspace(-1, 1, W, device=mask_src.device),
        indexing="ij"
    )
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(B,1,1,1)  # [B,H,W,2] (x,y)
    # convert token displacements to normalized coords
    # shift in x by du/W * 2, in y by dv/H * 2
    du = flow_uv[:,0] * (2.0 / max(1,W))
    dv = flow_uv[:,1] * (2.0 / max(1,H))
    grid = grid + torch.stack([du, dv], dim=-1)  # [B,H,W,2]
    M_dst = F.grid_sample(mask_src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return M_dst.clamp(0,1)

def _cumulative_axis_offsets(flow_uv_tok):
    """
    flow_uv_tok: [B,2,H,W] (u along +x, v along +y) in token units
    returns y_warp, x_warp: [B,1,H,W] fractional indices per axis (cumulative trick)
    """
    u = flow_uv_tok[:,0]   # [B,H,W]
    v = flow_uv_tok[:,1]   # [B,H,W]
    B, H, W = u.shape

    ys = torch.arange(H, device=u.device).view(1,H,1).expand(B,H,W)
    xs = torch.arange(W, device=u.device).view(1,1,W).expand(B,H,W)

    v_cum = torch.cumsum(v, dim=1)   # integrate down rows
    u_cum = torch.cumsum(u, dim=2)   # integrate across cols

    y_warp = ys + v_cum
    x_warp = xs + u_cum
    return y_warp.unsqueeze(1), x_warp.unsqueeze(1)  # [B,1,H,W]


def _build_axis_rope(y_or_x_pos_flat, D_axis, theta):
    """
    y_or_x_pos_flat: [B, L] fractional positions for one axis
    returns: [B, L, D_axis/2, 2, 2]
    """
    return rope(y_or_x_pos_flat, D_axis, theta)  # uses your rope()


def _build_img_pe_from_indices(embed_axes_dim, theta, y_pos, x_pos):
    """
    y_pos, x_pos: [B,1,H,W] fractional indices (already blended by mask if desired)
    returns pe_img: [B,1,L_img,D_total,2,2]
    """
    B, _, H, W = y_pos.shape
    L_img = H*W
    Dh, Dw = embed_axes_dim
    y_flat = rearrange(y_pos, "b c h w -> b (h w)")
    x_flat = rearrange(x_pos, "b c h w -> b (h w)")

    pe_y = _build_axis_rope(y_flat, Dh, theta)  # [B,L_img,Dh/2,2,2]
    pe_x = _build_axis_rope(x_flat, Dw, theta)  # [B,L_img,Dw/2,2,2]
    pe_img = torch.cat([pe_y, pe_x], dim=-3)    # concat over the axis-dim halves
    return pe_img.unsqueeze(1)                  # [B,1,L_img,D_total,2,2]


# ---------------------------------------
# main: push–pull, mask-aware RoPE (Flux)
# ---------------------------------------
class DragRoPEFlux:
    """
    Build per-step RoPE for Flux (image tokens masked, push–pull; text tokens identity).
    - axes_dim: e.g., [D_h, D_w] (must sum to attention_head_dim per head-grouping)
    - theta: the same theta flux uses
    - patch_px: pixels per token (or latent→token stride) to convert pixel flow to token flow
    """
    def __init__(self, axes_dim: list[int], theta: int, patch_px: int = 16):
        assert len(axes_dim) == 2, "Assuming 2D image RoPE (H and W)."
        self.axes_dim = axes_dim
        self.theta = theta
        self.patch_px = patch_px

    @torch.no_grad()
    def build(
        self,
        step: int,
        T0_src: int,
        T0_dst: int,
        H_toks: int, W_toks: int,
        mask_src_img: torch.Tensor,     # [B,1,H_img,W_img] 0..1
        flow_uv_img: torch.Tensor,      # [B,2,H_img,W_img] pixels (+x right, +y down)
        L_txt: int,
        device=None,
        dtype=torch.float32,
        push_strength: float = 1.0,
        pull_strength: float = 1.0,
        soften_px_tok: int = 5,
    ):
        """
        Returns pe_total: [B,1,L_txt+L_img,D_total,2,2]
        Schedules: α_src(step)=ramp_down(step,T0_src), α_dst(step)=ramp_down(step,T0_dst)
        """
        device = device or mask_src_img.device
        B = mask_src_img.size(0)
        Dh, Dw = self.axes_dim
        D_total = Dh + Dw
        L_img = H_toks * W_toks

        # 1) downsample mask & flow to token grid
        flow_tok = _downsample_to_tokens(flow_uv_img, H_toks, W_toks) / float(self.patch_px)  # pixels -> tokens
        Msrc_tok = _downsample_to_tokens(mask_src_img, H_toks, W_toks)

        # soften mask edges (token space)
        if soften_px_tok > 0:
            k = max(1, 2 * (soften_px_tok // 2) + 1)  # odd kernel
            Msrc_tok = F.gaussian_blur(Msrc_tok, (k, k), sigma=(soften_px_tok/2.0, soften_px_tok/2.0))

        # 2) destination mask by advecting source with flow (token space)
        Mdst_tok = _advect_mask(Msrc_tok, flow_tok)

        # 3) cumulative indices
        y_warp, x_warp = _cumulative_axis_offsets(flow_tok)     # [B,1,H,W]
        ys = torch.arange(H_toks, device=device).view(1,1,H_toks,1).expand(B,1,H_toks,W_toks)
        xs = torch.arange(W_toks, device=device).view(1,1,1,W_toks).expand(B,1,H_toks,W_toks)

        # 4) PUSH (source -> destination): inside source, act as y',x'
        y_push = lerp(ys, y_warp, push_strength)
        x_push = lerp(xs, x_warp, push_strength)

        # 5) PULL (destination <- source): inside dest, act as reverse warp back to source
        #    reverse indices ~ y_rev = y - (y_warp - y), x_rev = x - (x_warp - x) = 2y - y_warp
        y_rev = 2*ys - y_warp
        x_rev = 2*xs - x_warp
        y_pull = lerp(ys, y_rev, pull_strength)
        x_pull = lerp(xs, x_rev, pull_strength)

        # 6) build per-region warped indices with masks
        y_img = ys * (1 - Msrc_tok) + y_push * Msrc_tok
        x_img = xs * (1 - Msrc_tok) + x_push * Msrc_tok

        y_img = y_img * (1 - Mdst_tok) + y_pull * Mdst_tok
        x_img = x_img * (1 - Mdst_tok) + x_pull * Mdst_tok

        # 7) build PE(img) from indices
        pe_img_warp = _build_img_pe_from_indices(self.axes_dim, self.theta, y_img, x_img)  # [B,1,L_img,D,2,2]

        # 8) default PE(img) from integer indices (no warp)
        pe_img_def  = _build_img_pe_from_indices(self.axes_dim, self.theta, ys, xs)

        # 9) step schedules: strong pull early, moderate push early, both fade
        α_src = ramp_down(step, T0_src)  # source (push)
        α_dst = ramp_down(step, T0_dst)  # dest   (pull)

        # blend per-region (so fading happens while keeping masks)
        # do by constructing region-wise default vs warped again:
        y_img_src = ys * (1 - Msrc_tok) + y_warp * Msrc_tok
        x_img_src = xs * (1 - Msrc_tok) + x_warp * Msrc_tok
        pe_img_src = _build_img_pe_from_indices(self.axes_dim, self.theta, y_img_src, x_img_src)

        y_img_dst = ys * (1 - Mdst_tok) + y_rev * Mdst_tok
        x_img_dst = xs * (1 - Mdst_tok) + x_rev * Mdst_tok
        pe_img_dst = _build_img_pe_from_indices(self.axes_dim, self.theta, y_img_dst, x_img_dst)

        # fade separately then combine by masks
        pe_img = pe_img_def.clone()
        pe_img = pe_img * (1 - Msrc_tok) + lerp(pe_img_def, pe_img_src, α_src) * Msrc_tok
        pe_img = pe_img * (1 - Mdst_tok) + lerp(pe_img_def, pe_img_dst, α_dst) * Mdst_tok

        # 10) text PE = identity (no rotation)
        pe_txt = identity_pe(B, L_txt, D_total, device=device, dtype=dtype)

        # 11) concat along sequence dimension: [txt | img]
        pe_total = torch.cat([pe_txt, pe_img], dim=2)  # [B,1,L_txt+L_img,D,2,2]
        return pe_total