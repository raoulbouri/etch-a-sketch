"""Photo -> line image for the planner: a subject outline from a segmentation mask, and straight edges.

The toy draws only horizontal and vertical lines, so both sources are made rectilinear before planning:
  outline_from_mask  mask (from scripts/segment.py: SAM 3 text prompt, or ISNet) -> outline whose near-horizontal and
                     near-vertical edges are snapped exactly onto the axes; lines on the photo border are dropped
                     (the subject is cut off there, not outlined)
  straight_segments  near-horizontal/vertical edges of the photo (Canny + Hough), snapped onto the axes, broken pieces
                     on the same line merged, ends extended to meet at corners; longest first
Both return pixel geometry in the photo's frame; `planner.plan_route` takes the bool line image as is.
No model is imported here (CLAUDE.md rule 6 style: the segmentation model runs in its own environment).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

Segment = tuple[float, float, float, float]       # x1, y1, x2, y2 in photo pixels (axis-aligned)


# ---- mask -> outline ---------------------------------------------------------------------------------
def clean_mask(mask: np.ndarray, min_area_frac: float = 0.02) -> np.ndarray:
    """Smooth the mask, keep parts of at least min_area_frac of the photo, fill holes."""
    m = np.asarray(mask).astype(np.uint8)
    h, w = m.shape
    k = max(3, int(0.01 * max(h, w)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    lab, n = ndimage.label(m)
    if n == 0:
        return m.astype(bool)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= min_area_frac * h * w])
    return ndimage.binary_fill_holes(m)


def mask_stats(mask: np.ndarray, band_frac: float = 0.02) -> dict:
    """Coverage, photo borders touched, and the share of the subject's outline that lies on the photo border.

    border_share is what tells a close-up (the "outline" is mostly the photo frame) from a large subject that is
    merely cut off on one or two sides (a building filling 65 % of the photo still has its roofline and walls).
    """
    m = np.asarray(mask, bool)
    touches = [bool(m[0].any()), bool(m[-1].any()), bool(m[:, 0].any()), bool(m[:, -1].any())]
    share = 0.0
    if m.any():
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = np.vstack([c[:, 0, :] for c in contours])
        h, w = m.shape
        border_px = max(2, int(band_frac * max(h, w)))     # "on the border" = within this band of the frame
        on = (pts[:, 0] < border_px) | (pts[:, 0] >= w - border_px) | (pts[:, 1] < border_px) | (pts[:, 1] >= h - border_px)
        share = float(on.mean())
    return {"coverage": float(m.mean()), "borders": int(sum(touches)), "border_share": share}


def snap_polygon(P: np.ndarray, ang_tol_deg: float = 20.0) -> np.ndarray:
    """Closed polygon -> near-horizontal/vertical edges made exactly horizontal/vertical.

    Each edge is H, V or D (diagonal: kept, the planner turns it into a staircase). Neighbouring H (or V) edges
    merge into one line at their length-weighted mean level; corners are where neighbouring lines meet.
    """
    P = np.asarray(P, float)
    edges = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        d = b - a
        L = float(np.hypot(*d))
        if L == 0:
            continue
        ang = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
        t = "H" if ang <= ang_tol_deg else "V" if ang >= 90 - ang_tol_deg else "D"
        edges.append({"t": t, "b": b, "parts": [(a, b, L)]})
    merged: list[dict] = []
    for e in edges:
        if merged and e["t"] != "D" and merged[-1]["t"] == e["t"]:
            merged[-1]["b"] = e["b"]
            merged[-1]["parts"] += e["parts"]
        else:
            merged.append(e)
    if len(merged) > 1 and merged[0]["t"] == merged[-1]["t"] != "D":      # the run wraps round the start
        merged[0]["parts"] = merged.pop()["parts"] + merged[0]["parts"]

    def level(e):                                    # y of an H line, x of a V line
        ax = 1 if e["t"] == "H" else 0
        w = np.array([p[2] for p in e["parts"]])
        v = np.array([(p[0][ax] + p[1][ax]) / 2 for p in e["parts"]])
        return float((w * v).sum() / w.sum())

    out = []
    for i, e in enumerate(merged):
        f = merged[(i + 1) % len(merged)]
        corner = np.array(e["b"], float)
        for g in (e, f):
            if g["t"] == "H":
                corner[1] = level(g)
            elif g["t"] == "V":
                corner[0] = level(g)
        out.append(corner)
    return np.array(out)


def outline_from_mask(mask: np.ndarray, eps_frac: float = 0.012, ang_tol_deg: float = 20.0,
                      border_px: int = 2) -> np.ndarray:
    """Bool line image (photo size) of the mask's snapped outline. Empty if nothing large enough is masked."""
    m = clean_mask(mask).astype(np.uint8)
    h, w = m.shape
    out = np.zeros((h, w), np.uint8)
    if not m.any():
        return out.astype(bool)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        P = cv2.approxPolyDP(c, eps_frac * max(h, w), True)[:, 0, :]
        if len(P) >= 3:
            Q = snap_polygon(P, ang_tol_deg)
            cv2.polylines(out, [np.round(Q).astype(np.int32)], True, 1, 1)
    if border_px:
        out[:border_px] = out[-border_px:] = 0
        out[:, :border_px] = out[:, -border_px:] = 0
    return out.astype(bool)


# ---- photo -> straight lines -------------------------------------------------------------------------
def _hough_hv(gray: np.ndarray, ang_tol_deg: float):
    h, w = gray.shape
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(g))
    edges = cv2.Canny(g, int(0.66 * med), int(1.33 * med))
    s = max(h, w)
    L = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=30, minLineLength=0.03 * s, maxLineGap=0.01 * s)
    H, V = [], []
    for x1, y1, x2, y2 in ([] if L is None else L.reshape(-1, 4)):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        if min(a, 180 - a) <= ang_tol_deg:
            H.append([(y1 + y2) / 2, min(x1, x2), max(x1, x2)])          # level, start, end
        elif abs(a - 90) <= ang_tol_deg:
            V.append([(x1 + x2) / 2, min(y1, y2), max(y1, y2)])
    return H, V


def _merge_collinear(segs: list, level_tol: float, gap_tol: float) -> list:
    """Join pieces on (nearly) the same line whose spans overlap or leave a gap under gap_tol."""
    groups: list[list] = []
    for s in sorted(segs, key=lambda s: s[0]):
        if groups and s[0] - np.mean([g[0] for g in groups[-1]]) <= level_tol:
            groups[-1].append(s)
        else:
            groups.append([s])
    out = []
    for g in groups:
        g = sorted(g, key=lambda s: s[1])
        run = [g[0]]
        for s in g[1:] + [None]:
            if s is not None and s[1] - max(r[2] for r in run) <= gap_tol:
                run.append(s)
                continue
            wt = np.array([r[2] - r[1] + 1e-6 for r in run])
            out.append([float((wt * np.array([r[0] for r in run])).sum() / wt.sum()),
                        min(r[1] for r in run), max(r[2] for r in run)])
            if s is not None:
                run = [s]
    return out


def _close_corners(A: list, B: list, tol: float) -> None:
    """Extend or trim each end of A's lines to the nearest perpendicular line of B within tol."""
    for a in A:
        for k in (1, 2):
            near = [b[0] for b in B if b[1] - tol <= a[0] <= b[2] + tol and abs(b[0] - a[k]) <= tol]
            if near:
                a[k] = min(near, key=lambda x: abs(x - a[k]))


def straight_segments(image, ang_tol_deg: float = 8.0, merge_gap_frac: float = 0.04, level_frac: float = 0.015,
                      corner_frac: float = 0.025, min_len_frac: float = 0.06) -> list[Segment]:
    """Axis-aligned straight lines of a photo, longest first (add them in this order until the budget is used).

    level_frac: lines closer than this (fraction of the photo's long side) are one line. A dark stroke has an edge on
    each side, a few px apart; and two lines within ~1 grid cell (2 mm of ~150 mm = 1.3 %) cannot be drawn apart anyway.
    """
    a = np.asarray(image)
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a.astype(np.uint8)
    s = max(gray.shape)
    H, V = _hough_hv(gray, ang_tol_deg)
    H = _merge_collinear(H, level_frac * s, merge_gap_frac * s)
    V = _merge_collinear(V, level_frac * s, merge_gap_frac * s)
    for _ in range(2):
        _close_corners(H, V, corner_frac * s)
        _close_corners(V, H, corner_frac * s)
    segs = [(x[2] - x[1], (x[1], x[0], x[2], x[0])) for x in H if x[2] - x[1] >= min_len_frac * s]
    segs += [(x[2] - x[1], (x[0], x[1], x[0], x[2])) for x in V if x[2] - x[1] >= min_len_frac * s]
    return [seg for _, seg in sorted(segs, key=lambda t: -t[0])]


def draw_segments(segs: list[Segment], shape: tuple[int, int]) -> np.ndarray:
    """Bool line image of the segments."""
    m = np.zeros(shape[:2], np.uint8)
    for x1, y1, x2, y2 in segs:
        cv2.line(m, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, 1)
    return m.astype(bool)


# ---- photo -> plan (mode choice and budget) ----------------------------------------------------------
def has_subject(mask: np.ndarray | None, max_coverage: float = 0.85, max_border_share: float = 0.6) -> bool:
    """A mask worth outlining: something large enough whose outline is mostly its own edge, not the photo's frame.

    Measured 2026-12-07 with SAM 3: building.jpg 65 % coverage cut off at two sides -> subject; box.png 94 % -> close-up.
    """
    if mask is None:
        return False
    m = clean_mask(mask)
    st = mask_stats(m)
    return bool(m.any()) and st["coverage"] <= max_coverage and st["border_share"] <= max_border_share


def segments_inside(segs: list[Segment], mask: np.ndarray, grow_frac: float = 0.02,
                    min_inside: float = 0.6) -> list[Segment]:
    """Segments lying mostly on the (slightly grown) subject: its interior detail, not the background's."""
    m = clean_mask(mask).astype(np.uint8)
    k = max(3, int(grow_frac * max(m.shape)) | 1)
    m = cv2.dilate(m, np.ones((k, k), np.uint8)) > 0
    keep = []
    for s in segs:
        line = draw_segments([s], m.shape)
        if line.any() and m[line].mean() >= min_inside:
            keep.append(s)
    return keep


def _most_that_fit(base: np.ndarray, segs: list[Segment], plan) -> tuple:
    """Largest n such that base + the n longest segments plans within budget (binary search). Returns (route, n, lines)."""
    best = None
    lo, hi = 0 if base.any() else 1, len(segs)
    while lo <= hi:
        mid = (lo + hi) // 2
        lines = base | draw_segments(segs[:mid], base.shape)
        r = plan(lines)
        if r.fits:
            best, lo = (r.route, mid, lines), mid + 1
        else:
            hi = mid - 1
    return best


def plan_photo(image, mask: np.ndarray | None = None, budget_s: float = 1500.0, params=None,
               pen_mm: tuple[float, float] | None = None, mode: str = "auto", max_tol_mm: float = 3.0):
    """Photo (+ optional subject mask) -> (Route, info). Fills the budget with as much of the picture as fits.

    mode  "outline"  the subject's snapped outline only
          "lines"    the photo's straight lines, longest first, as many as fit
          "both"     outline + straight lines on the subject (interior detail: windows, panels), as many as fit
          "auto"     "both" when the mask has a subject (not empty, not a close-up whose outline is the frame), else "lines"
    The staircase tolerance never exceeds max_tol_mm: when the picture does not fit, fewer lines are drawn instead.
    """
    from types import SimpleNamespace

    from .planner import plan_for_budget

    a = np.asarray(image)
    shape = a.shape[:2]
    if mask is not None and np.asarray(mask).shape[:2] != shape:
        raise ValueError(f"mask {np.asarray(mask).shape[:2]} does not match photo {shape}")
    if mode == "auto":
        mode = "both" if has_subject(mask) else "lines"
    if mode in ("outline", "both") and not has_subject(mask):
        raise ValueError(f"mode {mode!r} needs a mask with a subject (not empty, not a close-up)")

    def plan(lines):
        r = plan_for_budget(lines, budget_s, params, pen_mm, max_tol_mm=max_tol_mm)
        return SimpleNamespace(route=r, fits=r.stats["est_time_s"] <= budget_s)

    outline = outline_from_mask(mask) if mode in ("outline", "both") else np.zeros(shape, bool)
    segs = straight_segments(a) if mode in ("lines", "both") else []
    if mode == "both":
        segs = segments_inside(segs, mask)
    found = _most_that_fit(outline, segs, plan) if (segs or outline.any()) else None
    if found is None:                                 # even the outline (or the longest line) is over budget
        if not (outline.any() or segs):
            raise ValueError("nothing to draw: no subject outline and no straight lines found")
        lines = outline if outline.any() else draw_segments(segs[:1], shape)
        route, n = plan(lines).route, int(not outline.any())
    else:
        route, n, lines = found
    info = {"mode": mode, "outline": bool(outline.any()), "lines_used": n, "lines_found": len(segs),
            "fits": route.stats["est_time_s"] <= budget_s, "budget_s": budget_s, "lines": lines}
    return route, info


def photo_panel(photo, mask, lines: np.ndarray, route, screen_mm: tuple[float, float], title: str = "",
                cell: tuple[int, int] = (420, 290)):
    """photo | subject mask | lines given to the planner | planned knob route, as one PIL image (for out/)."""
    from PIL import Image, ImageDraw

    W, H = cell
    panel = Image.new("RGB", (4 * W + 50, H + 46), "white")
    d = ImageDraw.Draw(panel)
    d.text((10, 6), title, fill=(0, 0, 0))

    def put(img, k, label):
        img = img.copy()
        img.thumbnail((W, H))
        panel.paste(img, (10 + k * (W + 10), 36))
        d.text((10 + k * (W + 10), 22), label, fill=(80, 80, 80))

    put(Image.fromarray(np.asarray(photo)).convert("RGB"), 0, "photo")
    put(Image.fromarray(((np.asarray(mask, bool) if mask is not None else np.zeros(lines.shape, bool)) * 255)
                        .astype(np.uint8)), 1, "subject mask" if mask is not None else "no mask")
    put(Image.fromarray((~lines * 255).astype(np.uint8)), 2, "lines given to the planner")
    rt = Image.new("RGB", (W, H), (236, 236, 236))
    sc = min(W / screen_mm[0], H / screen_mm[1])
    ImageDraw.Draw(rt).line([(x * sc, H - 1 - y * sc) for x, y in route.polyline], fill=(40, 100, 200), width=1)
    st = route.stats
    put(rt, 3, f"knob route: {st['switches']} switches, ~{st['est_time_s'] / 60:.1f} min, tol {st['tol_mm']:g} mm")
    return panel
