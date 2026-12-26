# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone background NumPy worker invoked by bake_ops to bake 16-bit SDF PNGs without blocking the UI."""

import os
import sys
import json
import numpy as np

# Ensure sibling sdf_engine.py is importable when executed directly via sys.executable
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import sdf_engine


def _write_progress(progress_path, factor, stage):
    if not progress_path:
        return
    try:
        tmp = progress_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"factor": float(factor), "stage": str(stage)}, f, ensure_ascii=False)
        os.replace(tmp, progress_path)
    except Exception:
        pass


def _close_small_holes_in_coverage_b(image, pad_px=8):
    """Fill tiny interior micro-gaps (e.g., mouth slits) in the coverage channel B without affecting eye sockets."""
    h, w, _ = image.shape
    cov = image[..., 2] > 0.5
    if not np.any(cov):
        return image
    inv = ~cov
    visited = np.zeros((h, w), dtype=bool)
    from collections import deque
    q = deque()
    for x in range(w):
        if inv[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if inv[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if inv[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if inv[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and inv[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    holes = inv & (~visited)
    if np.any(holes):
        ys, xs = np.where(holes)
        seen = np.zeros((h, w), dtype=bool)
        max_hole = max(64, int((w * h) * 0.0025))
        fill_mask = np.zeros((h, w), dtype=bool)
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            if seen[y0, x0]:
                continue
            comp = []
            dq = deque([(y0, x0)])
            seen[y0, x0] = True
            while dq:
                cy, cx = dq.popleft()
                comp.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and holes[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        dq.append((ny, nx))
            if len(comp) <= max_hole:
                for cy, cx in comp:
                    fill_mask[cy, cx] = True
        if np.any(fill_mask):
            image[..., 2] = np.where(fill_mask, 1.0, image[..., 2])
            cov = image[..., 2] > 0.5

    if pad_px > 0:
        m = cov.copy()
        for _ in range(2):
            p = np.pad(m, 1, mode="constant", constant_values=False)
            m = (
                p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
                | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
                | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
            )
        image[..., 2] = np.maximum(image[..., 2], m.astype(image.dtype))
    return image


def run_job(job_json_path):
    with open(job_json_path, "r", encoding="utf-8") as f:
        job = json.load(f)

    proj = job["proj"]
    npz = np.load(job["npz"])
    projected = npz["projected"]
    uvs = npz["uvs"]
    out_png = job["out_png"]
    out_json = job.get("out_json", "")
    progress_path = job.get("progress_path")
    output_mode = str(job.get("output_mode", "DUAL")).upper()
    is_gray = (output_mode == "GRAYSCALE")

    size = int(proj["settings"]["resolution"])
    pad_px = int(proj["settings"].get("padding", 8))
    smooth_base = float(proj["settings"].get("smoothing", 1.8))

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)

    _write_progress(progress_path, 0.12, "1/6 Projecting 3D face depth...")
    depth = sdf_engine.project_face_depth(projected, size)
    valid_dom = np.isfinite(depth)

    _write_progress(progress_path, 0.28, "2/6 Compiling 13-frame SDF...")
    ltr_frames = proj["sweeps"][sdf_engine.LTR]
    thr_ltr = sdf_engine.compile_sweep_threshold(ltr_frames, sdf_engine.LTR, size, valid_domain=valid_dom)
    thr_rtl = None
    if not is_gray:
        rtl_frames = proj["sweeps"][sdf_engine.RTL]
        thr_rtl = sdf_engine.compile_sweep_threshold(rtl_frames, sdf_engine.RTL, size, valid_domain=valid_dom)

    _write_progress(progress_path, 0.56, "3/6 Smoothing SDF transition field...")
    sigma = smooth_base * (size / 1024.0)
    thr_ltr = sdf_engine.gaussian_smooth_2d(thr_ltr, sigma)
    if thr_rtl is not None:
        thr_rtl = sdf_engine.gaussian_smooth_2d(thr_rtl, sigma)

    _write_progress(progress_path, 0.72, "4/6 Baking pixels to UV map...")
    image = sdf_engine.bake_to_uv(thr_ltr, thr_rtl, uvs, projected, size)

    _write_progress(progress_path, 0.88, "5/6 Padding UV seams...")
    if is_gray:
        image = _close_small_holes_in_coverage_b(image, pad_px=0)
        image = sdf_engine.pad_grayscale_clean(image, pad_px=pad_px)
    else:
        image = sdf_engine.pad_uv_image(image, pad_px=pad_px, fill_bg_yellow=True)
        image = _close_small_holes_in_coverage_b(image, pad_px=pad_px)

    _write_progress(progress_path, 0.95, "6/6 Encoding lossless 16-bit PNG...")
    sdf_engine.save_png_16bit_rgb(out_png, image)

    if out_json:
        proj_save = dict(proj)
        proj_save["output_mode"] = "GRAYSCALE" if is_gray else "DUAL"
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(proj_save, jf, ensure_ascii=False, indent=2)

    _write_progress(progress_path, 1.0, "Done")
    print(f"BG_BAKE_OK: {out_png}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        run_job(sys.argv[1])
