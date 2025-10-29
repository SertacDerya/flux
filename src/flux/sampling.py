import math
from typing import Callable

import numpy as np
import torch
from einops import rearrange, repeat
from PIL import Image
from torch import Tensor

from .model import Flux
from .modules.autoencoder import AutoEncoder
from .modules.conditioner import HFEmbedder
from .modules.image_embedders import CannyImageEncoder, DepthImageEncoder, ReduxImageEncoder
from .util import PREFERED_KONTEXT_RESOLUTIONS

def _bbox_from_mask_pixels(mask_path: str):
    m = Image.open(mask_path).convert("L")
    m = (np.array(m) > 127).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if ys.size == 0:
        raise ValueError(f"Mask {mask_path} is empty.")
    top, left = int(ys.min()), int(xs.min())
    bottom, right = int(ys.max()) + 1, int(xs.max()) + 1
    H, W = m.shape
    return top, left, bottom, right, H, W

def warp_img_ids_rect_autogrid(
    img_ids: torch.Tensor,
    src_mask_path: str,
    dst_mask_path: str,
) -> torch.Tensor:
    """
    Push-only RoPE warp: make DEST tokens 'act like' they are at the SOURCE coords.
    We infer the RoPE id grid (h_ids, w_ids) from img_ids themselves; no fixed stride.
    - img_ids: (B, T, 3) as produced by prepare(...).
    - src_mask_path, dst_mask_path: binary masks with SAME pixel size.
    """
    ids = img_ids.clone()
    B, T, C = ids.shape
    if B != 1:
        # Works for B>1 as well; but we infer grid from the first sample.
        pass

    # (1) infer the id grid from existing ids (unique y/x indices)
    yvals = torch.unique(ids[0, :, 1]).cpu().numpy()
    xvals = torch.unique(ids[0, :, 2]).cpu().numpy()
    h_ids, w_ids = int(len(yvals)), int(len(xvals))
    assert h_ids * w_ids == T, f"Unexpected id grid: {h_ids}×{w_ids}!={T}"

    ids_grid = ids.view(B, h_ids, w_ids, C)

    # (2) read bboxes and sizes from masks, verify same pixel size
    st, sl, sb, sr, Hs, Ws = _bbox_from_mask_pixels(src_mask_path)
    dt, dl, db, dr, Hd, Wd = _bbox_from_mask_pixels(dst_mask_path)
    if (Hs != Hd) or (Ws != Wd):
        raise ValueError("src/dst masks must have the same pixel dimensions.")
    H, W = Hs, Ws

    # (3) map pixel bbox → id-space bbox by proportional scaling
    def to_id_space(t, l, b, r):
        # Use floor/ceil so we cover the same pixel region in id space
        t_id = int(np.floor(t * h_ids / H))
        b_id = int(np.ceil (b * h_ids / H))
        l_id = int(np.floor(l * w_ids / W))
        r_id = int(np.ceil (r * w_ids / W))
        # clip to valid range
        t_id = max(0, min(t_id, h_ids))
        b_id = max(0, min(b_id, h_ids))
        l_id = max(0, min(l_id, w_ids))
        r_id = max(0, min(r_id, w_ids))
        return t_id, l_id, b_id, r_id

    st_id, sl_id, sb_id, sr_id = to_id_space(st, sl, sb, sr)
    dt_id, dl_id, db_id, dr_id = to_id_space(dt, dl, db, dr)

    # ensure same id-window size (masks are same size, but rounding can differ by 1)
    h_win = min(sb_id - st_id, db_id - dt_id)
    w_win = min(sr_id - sl_id, dr_id - dl_id)
    if h_win <= 0 or w_win <= 0:
        raise ValueError("One of the mapped rectangles collapsed after rounding.")

    # (4) PUSH-ONLY: copy (y,x) id indices from source-window → destination-window
    # We keep stream id channel (..,0) unchanged.
    for dy in range(h_win):
        sy = st_id + dy
        ty = dt_id + dy
        # slice once per row for speed
        src_yx = ids_grid[:, sy, sl_id:sl_id + w_win, 1:3]  # (..., 2)
        ids_grid[:, ty, dl_id:dl_id + w_win, 1:3] = src_yx

    return ids_grid.view(B, T, C)

def _bbox_to_rope_ids(top, left, bottom, right, stride=32):
    # map pixel bbox to RoPE-id bbox at ~32px stride
    t_id = top // stride
    l_id = left // stride
    b_id = math.ceil(bottom / stride)
    r_id = math.ceil(right / stride)
    return t_id, l_id, b_id, r_id  # [t_id, b_id), [l_id, r_id)

def warp_img_ids_rect(img_ids: torch.Tensor,
                      src_mask_path: str,
                      dst_mask_path: str,
                      height_px: int,
                      width_px: int,
                      stride: int = 32) -> torch.Tensor:
    """
    img_ids: (B, T, 3) as produced by prepare(...).
      channel meanings: [stream_id, y_index, x_index]
    We rewrite only the y/x RoPE indices for tokens inside the destination rectangle,
    copying them from the aligned source rectangle (same size).
    """
    ids = img_ids.clone()
    B, T, C = ids.shape
    # infer grid size of RoPE ids
    h_ids = math.ceil(height_px / stride)
    w_ids = math.ceil(width_px  / stride)
    assert T == h_ids * w_ids, f"RoPE id grid mismatch: expected {h_ids*w_ids}, got {T}"

    ids_grid = ids.view(B, h_ids, w_ids, C)

    # rectangles in pixel coords → RoPE-id coords
    st, sl, sb, sr = _bbox_from_mask_pixels(src_mask_path)
    dt, dl, db, dr = _bbox_from_mask_pixels(dst_mask_path)
    st, sl, sb, sr = _bbox_to_rope_ids(st, sl, sb, sr, stride=stride)
    dt, dl, db, dr = _bbox_to_rope_ids(dt, dl, db, dr, stride=stride)

    h_win_src, w_win_src = (sb - st), (sr - sl)
    h_win_dst, w_win_dst = (db - dt), (dr - dl)
    if h_win_src != h_win_dst or w_win_src != w_win_dst:
        raise ValueError("Source and destination rectangles must be the same size at RoPE resolution.")

    # push-only: rewrite destination tokens to use source (y,x) indices
    for dy in range(h_win_dst):
        for dx in range(w_win_dst):
            sy, sx = st + dy, sl + dx
            ty, tx = dt + dy, dl + dx
            ids_grid[:, ty, tx, 1] = float(sy)  # y-index
            ids_grid[:, ty, tx, 2] = float(sx)  # x-index

    return ids_grid.view(B, T, C)


def _map_bbox_pixels_to_ids(bbox_px, H, W, h_ids, w_ids):
    t, l, b, r = bbox_px
    t_id = int(np.floor(t * h_ids / H))
    b_id = int(np.ceil (b * h_ids / H))
    l_id = int(np.floor(l * w_ids / W))
    r_id = int(np.ceil (r * w_ids / W))
    t_id = max(0, min(t_id, h_ids))
    b_id = max(0, min(b_id, h_ids))
    l_id = max(0, min(l_id, w_ids))
    r_id = max(0, min(r_id, w_ids))
    return t_id, l_id, b_id, r_id

def build_rope_blend_setup(img_ids: torch.Tensor,
                           src_mask_path: str,
                           dst_mask_path: str):
    """
    Returns:
      ids_orig:     (B, T, 3) original ids
      ids_srcpush:  (B, T, 3) ids with DEST window y/x copied from SOURCE window (your 'push' mapping)
      alpha_space:  (1, T, 1) per-token spatial feather in [0,1] (DEST window only)
                    1 in the inner core, fades to 0 near window edges
    """
    ids_orig = img_ids.clone()
    B, T, C = ids_orig.shape
    h_ids, w_ids = _infer_id_grid(ids_orig)
    ids_orig_grid = ids_orig.view(B, h_ids, w_ids, C)

    # read pixel bboxes
    st, sl, sb, sr, Hs, Ws = _bbox_from_mask_pixels(src_mask_path)
    dt, dl, db, dr, Hd, Wd = _bbox_from_mask_pixels(dst_mask_path)
    if (Hs != Hd) or (Ws != Wd):
        raise ValueError("src/dst masks must have same pixel size.")
    H, W = Hs, Ws

    # map to id-space
    st_id, sl_id, sb_id, sr_id = _map_bbox_pixels_to_ids((st, sl, sb, sr), H, W, h_ids, w_ids)
    dt_id, dl_id, db_id, dr_id = _map_bbox_pixels_to_ids((dt, dl, db, dr), H, W, h_ids, w_ids)
    h_win = min(sb_id - st_id, db_id - dt_id)
    w_win = min(sr_id - sl_id, dr_id - dl_id)
    if h_win <= 0 or w_win <= 0:
        raise ValueError("Mapped rectangles collapsed after rounding.")

    # build push-only ids (copy source y/x into dest window)
    ids_srcpush = ids_orig.clone().view(B, h_ids, w_ids, C)
    for dy in range(h_win):
        sy = st_id + dy
        ty = dt_id + dy
        ids_srcpush[:, ty, dl_id:dl_id + w_win, 1:3] = ids_orig_grid[:, sy, sl_id:sl_id + w_win, 1:3]
    ids_srcpush = ids_srcpush.view(B, T, C)

    # spatial feather α_space in id-space over DEST window: core=1, edge→0
    alpha_space = torch.zeros((1, h_ids, w_ids, 1), dtype=ids_orig.dtype, device=ids_orig.device)
    alpha_space = torch.clamp(alpha_space * 1.2, 0.0, 1.0)
    # choose feather width in tokens
    feather = max(2, min(h_win, w_win)//6)  # e.g., 25% of the window
    for y in range(dt_id, dt_id + h_win):
        for x in range(dl_id, dl_id + w_win):
            dy = min(y - dt_id, dt_id + h_win - 1 - y)
            dx = min(x - dl_id, dl_id + w_win - 1 - x)
            d_edge = min(dy, dx)  # distance to closest edge in tokens
            a = min(1.0, max(0.0, float(d_edge) / float(feather)))  # linear ramp
            alpha_space[0, y, x, 0] = a

    alpha_space = alpha_space.view(1, T, 1)
    return ids_orig, ids_srcpush, alpha_space


def _infer_id_grid(img_ids: torch.Tensor):
    # img_ids: (B, T, 3) with channels [stream_id, y_idx, x_idx]
    yvals = torch.unique(img_ids[0, :, 1]).cpu().numpy()
    xvals = torch.unique(img_ids[0, :, 2]).cpu().numpy()
    h_ids, w_ids = len(yvals), len(xvals)
    assert h_ids * w_ids == img_ids.shape[1], "Unexpected RoPE id layout"
    return h_ids, w_ids, yvals, xvals

def _mask_pixels_to_id_mask(mask_path: str, h_ids: int, w_ids: int) -> torch.Tensor:
    """
    Returns a boolean id-space mask shaped (h_ids, w_ids).
    """
    m = Image.open(mask_path).convert("L")
    # resize mask to RoPE grid resolution; PIL expects (W,H)
    m_small = m.resize((w_ids, h_ids), Image.NEAREST)
    m_arr = (np.array(m_small) > 127).astype(np.uint8)  # threshold
    return torch.from_numpy(m_arr.astype(np.bool_))  # (h_ids, w_ids)

def _centroid(mask_bool: torch.Tensor):
    ys, xs = torch.nonzero(mask_bool, as_tuple=True)
    if ys.numel() == 0:
        raise ValueError("Mask is empty after id-grid resampling.")
    return ys.float().mean().item(), xs.float().mean().item()

@torch.no_grad()
def warp_img_ids_mask_autogrid(
    img_ids: torch.Tensor,       # (B, T, 3)
    src_mask_path: str,
    dst_mask_path: str,
) -> torch.Tensor:
    """
    Arbitrary-shape push-only RoPE warp:
    - For each DEST token inside dst_mask (in id space), rewrite its (y,x) RoPE indices
      to come from a corresponding SOURCE token inside src_mask.

    Mapping = centroid-aligned shift with nearest-neighbor fallback.
    Returns a new (B, T, 3) tensor.
    """
    ids = img_ids.clone()
    B, T, C = ids.shape
    h_ids, w_ids, yvals, xvals = _infer_id_grid(ids)
    ids_grid = ids.view(B, h_ids, w_ids, C)

    # build id-space boolean masks
    dst_idmask = _mask_pixels_to_id_mask(dst_mask_path, h_ids, w_ids).to(ids.device)
    src_idmask = _mask_pixels_to_id_mask(src_mask_path, h_ids, w_ids).to(ids.device)

    # centroids (in id coords, not pixels)
    y_dst_c, x_dst_c = _centroid(dst_idmask)
    y_src_c, x_src_c = _centroid(src_idmask)
    dy = y_src_c - y_dst_c
    dx = x_src_c - x_dst_c

    # list of coords
    dst_ys, dst_xs = torch.nonzero(dst_idmask, as_tuple=True)          # (Nd,)
    src_ys, src_xs = torch.nonzero(src_idmask, as_tuple=True)          # (Ns,)
    if src_ys.numel() == 0:
        raise ValueError("Source mask empty in id-space.")
    src_coords = torch.stack([src_ys, src_xs], dim=-1).float()         # (Ns, 2)

    # initial centroid-shift targets for every dest token
    tgt_y = torch.clamp((dst_ys.float() + dy).round(), 0, h_ids - 1)
    tgt_x = torch.clamp((dst_xs.float() + dx).round(), 0, w_ids - 1)
    tgt_y = tgt_y.long()
    tgt_x = tgt_x.long()

    # which of these land inside the source mask?
    ok = src_idmask[tgt_y, tgt_x]                                     # (Nd,) bool

    # fallback set: nearest source token by Euclidean distance
    need = (~ok).nonzero(as_tuple=False).flatten()                    # indices into (Nd,)
    if need.numel() > 0:
        # gather fallback dest coords
        fb_dst = torch.stack([dst_ys[need].float(), dst_xs[need].float()], dim=-1)  # (Nf, 2)
        # compute nearest source for each fallback (vectorized)
        # fb_dst: (Nf, 2) -> (Nf, Ns) distances
        d2 = torch.cdist(fb_dst.unsqueeze(0), src_coords.unsqueeze(0), p=2.0).squeeze(0)  # (Nf, Ns)
        nn_idx = torch.argmin(d2, dim=1)                                                 # (Nf,)
        nn_coords = src_coords[nn_idx].long()                                            # (Nf, 2)
        tgt_y[need] = nn_coords[:, 0]
        tgt_x[need] = nn_coords[:, 1]

    # write remapped (y,x) into DEST tokens
    # broadcast over batch
    for b in range(B):
        ids_grid[b, dst_ys, dst_xs, 1] = torch.tensor(yvals, device=ids.device)[tgt_y]
        ids_grid[b, dst_ys, dst_xs, 2] = torch.tensor(xvals, device=ids.device)[tgt_x]

    return ids_grid.view(B, T, C)

def get_noise(
    num_samples: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
):
    return torch.randn(
        num_samples,
        16,
        # allow for packing
        2 * math.ceil(height / 16),
        2 * math.ceil(width / 16),
        dtype=dtype,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    ).to(device)


def prepare(t5: HFEmbedder, clip: HFEmbedder, img: Tensor, prompt: str | list[str]) -> dict[str, Tensor]:
    bs, c, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img.shape[0] == 1 and bs > 1:
        img = repeat(img, "1 ... -> bs ...", bs=bs)

    img_ids = torch.zeros(h // 2, w // 2, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // 2)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // 2)[None, :]
    img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

    if isinstance(prompt, str):
        prompt = [prompt]
    txt = t5(prompt)
    if txt.shape[0] == 1 and bs > 1:
        txt = repeat(txt, "1 ... -> bs ...", bs=bs)
    txt_ids = torch.zeros(bs, txt.shape[1], 3)

    vec = clip(prompt)
    if vec.shape[0] == 1 and bs > 1:
        vec = repeat(vec, "1 ... -> bs ...", bs=bs)

    return {
        "img": img,
        "img_ids": img_ids.to(img.device),
        "txt": txt.to(img.device),
        "txt_ids": txt_ids.to(img.device),
        "vec": vec.to(img.device),
    }


def prepare_control(
    t5: HFEmbedder,
    clip: HFEmbedder,
    img: Tensor,
    prompt: str | list[str],
    ae: AutoEncoder,
    encoder: DepthImageEncoder | CannyImageEncoder,
    img_cond_path: str,
) -> dict[str, Tensor]:
    # load and encode the conditioning image
    bs, _, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")

    width = w * 8
    height = h * 8
    img_cond = img_cond.resize((width, height), Image.Resampling.LANCZOS)
    img_cond = np.array(img_cond)
    img_cond = torch.from_numpy(img_cond).float() / 127.5 - 1.0
    img_cond = rearrange(img_cond, "h w c -> 1 c h w")

    with torch.no_grad():
        img_cond = encoder(img_cond)
        img_cond = ae.encode(img_cond)

    img_cond = img_cond.to(torch.bfloat16)
    img_cond = rearrange(img_cond, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    return_dict = prepare(t5, clip, img, prompt)
    return_dict["img_cond"] = img_cond
    return return_dict


def prepare_fill(
    t5: HFEmbedder,
    clip: HFEmbedder,
    img: Tensor,
    prompt: str | list[str],
    ae: AutoEncoder,
    img_cond_path: str,
    mask_path: str,
) -> dict[str, Tensor]:
    # load and encode the conditioning image and the mask
    bs, _, _, _ = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")
    img_cond = np.array(img_cond)
    img_cond = torch.from_numpy(img_cond).float() / 127.5 - 1.0
    img_cond = rearrange(img_cond, "h w c -> 1 c h w")

    mask = Image.open(mask_path).convert("L")
    mask = np.array(mask)
    mask = torch.from_numpy(mask).float() / 255.0
    mask = rearrange(mask, "h w -> 1 1 h w")

    with torch.no_grad():
        img_cond = img_cond.to(img.device)
        mask = mask.to(img.device)
        img_cond = img_cond * (1 - mask)
        img_cond = ae.encode(img_cond)
        mask = mask[:, 0, :, :]
        mask = mask.to(torch.bfloat16)
        mask = rearrange(
            mask,
            "b (h ph) (w pw) -> b (ph pw) h w",
            ph=8,
            pw=8,
        )
        mask = rearrange(mask, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
        if mask.shape[0] == 1 and bs > 1:
            mask = repeat(mask, "1 ... -> bs ...", bs=bs)

    img_cond = img_cond.to(torch.bfloat16)
    img_cond = rearrange(img_cond, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    img_cond = torch.cat((img_cond, mask), dim=-1)

    return_dict = prepare(t5, clip, img, prompt)
    return_dict["img_cond"] = img_cond.to(img.device)
    return return_dict


def prepare_redux(
    t5: HFEmbedder,
    clip: HFEmbedder,
    img: Tensor,
    prompt: str | list[str],
    encoder: ReduxImageEncoder,
    img_cond_path: str,
) -> dict[str, Tensor]:
    bs, _, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")
    with torch.no_grad():
        img_cond = encoder(img_cond)

    img_cond = img_cond.to(torch.bfloat16)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    img = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img.shape[0] == 1 and bs > 1:
        img = repeat(img, "1 ... -> bs ...", bs=bs)

    img_ids = torch.zeros(h // 2, w // 2, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // 2)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // 2)[None, :]
    img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

    if isinstance(prompt, str):
        prompt = [prompt]
    txt = t5(prompt)
    txt = torch.cat((txt, img_cond.to(txt)), dim=-2)
    if txt.shape[0] == 1 and bs > 1:
        txt = repeat(txt, "1 ... -> bs ...", bs=bs)
    txt_ids = torch.zeros(bs, txt.shape[1], 3)

    vec = clip(prompt)
    if vec.shape[0] == 1 and bs > 1:
        vec = repeat(vec, "1 ... -> bs ...", bs=bs)

    return {
        "img": img,
        "img_ids": img_ids.to(img.device),
        "txt": txt.to(img.device),
        "txt_ids": txt_ids.to(img.device),
        "vec": vec.to(img.device),
    }


def prepare_kontext(
    t5: HFEmbedder,
    clip: HFEmbedder,
    prompt: str | list[str],
    ae: AutoEncoder,
    img_cond_path: str,
    seed: int,
    device: torch.device,
    target_width: int | None = None,
    target_height: int | None = None,
    bs: int = 1,
) -> tuple[dict[str, Tensor], int, int]:
    # load and encode the conditioning image
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img_cond = Image.open(img_cond_path).convert("RGB")
    width, height = img_cond.size
    aspect_ratio = width / height
    # Kontext is trained on specific resolutions, using one of them is recommended
    _, width, height = min((abs(aspect_ratio - w / h), w, h) for w, h in PREFERED_KONTEXT_RESOLUTIONS)
    width = 2 * int(width / 16)
    height = 2 * int(height / 16)

    img_cond = img_cond.resize((8 * width, 8 * height), Image.Resampling.LANCZOS)
    img_cond = np.array(img_cond)
    img_cond = torch.from_numpy(img_cond).float() / 127.5 - 1.0
    img_cond = rearrange(img_cond, "h w c -> 1 c h w")
    img_cond_orig = img_cond.clone()

    with torch.no_grad():
        img_cond = ae.encode(img_cond.to(device))

    img_cond = img_cond.to(torch.bfloat16)
    img_cond = rearrange(img_cond, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img_cond.shape[0] == 1 and bs > 1:
        img_cond = repeat(img_cond, "1 ... -> bs ...", bs=bs)

    # image ids are the same as base image with the first dimension set to 1
    # instead of 0
    img_cond_ids = torch.zeros(height // 2, width // 2, 3)
    img_cond_ids[..., 0] = 1
    img_cond_ids[..., 1] = img_cond_ids[..., 1] + torch.arange(height // 2)[:, None]
    img_cond_ids[..., 2] = img_cond_ids[..., 2] + torch.arange(width // 2)[None, :]
    img_cond_ids = repeat(img_cond_ids, "h w c -> b (h w) c", b=bs)

    if target_width is None:
        target_width = 8 * width
    if target_height is None:
        target_height = 8 * height

    img = get_noise(
        1,
        target_height,
        target_width,
        device=device,
        dtype=torch.bfloat16,
        seed=seed,
    )

    return_dict = prepare(t5, clip, img, prompt)
    return_dict["img_cond_seq"] = img_cond
    return_dict["img_cond_seq_ids"] = img_cond_ids.to(device)
    return_dict["img_cond_orig"] = img_cond_orig
    return return_dict, target_height, target_width


def time_shift(mu: float, sigma: float, t: Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(
    x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15
) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_schedule(
    num_steps: int,
    image_seq_len: int,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
    shift: bool = True,
) -> list[float]:
    # extra step for zero
    timesteps = torch.linspace(1, 0, num_steps + 1)

    # shifting the schedule to favor high timesteps for higher signal images
    if shift:
        # estimate mu based on linear estimation between two points
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)

    return timesteps.tolist()


def denoise(
    model: Flux,
    img: torch.Tensor,
    img_ids: torch.Tensor,
    txt: torch.Tensor,
    txt_ids: torch.Tensor,
    vec: torch.Tensor,
    timesteps: list[float],
    guidance: float = 4.0,
    img_cond: torch.Tensor | None = None,
    img_cond_seq: torch.Tensor | None = None,
    img_cond_seq_ids: torch.Tensor | None = None,
    rope_callback=None,  # NEW: callable(step_idx, num_steps, current_img_ids) -> new_img_ids
):
    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)
    num = len(timesteps) - 1
    for step_idx, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)

        # allow per-step RoPE blending
        img_input_ids = img_ids
        if rope_callback is not None:
            img_input_ids = rope_callback(step_idx, num, img_input_ids)

        img_input = img
        if img_cond is not None:
            img_input = torch.cat((img, img_cond), dim=-1)
        if img_cond_seq is not None:
            assert img_cond_seq_ids is not None
            img_input = torch.cat((img_input, img_cond_seq), dim=1)
            img_input_ids = torch.cat((img_input_ids, img_cond_seq_ids), dim=1)

        pred = model(
            img=img_input,
            img_ids=img_input_ids,
            txt=txt,
            txt_ids=txt_ids,
            y=vec,
            timesteps=t_vec,
            guidance=guidance_vec,
        )
        if img_cond_seq is not None:
            pred = pred[:, : img.shape[1]]

        img = img + (t_prev - t_curr) * pred

    return img



def unpack(x: Tensor, height: int, width: int) -> Tensor:
    return rearrange(
        x,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=math.ceil(height / 16),
        w=math.ceil(width / 16),
        ph=2,
        pw=2,
    )
