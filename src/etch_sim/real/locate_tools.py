"""Tools for finding the Etch-a-Sketch cursor with the wrist camera (stage 3 of the cursor-locate agent).

3.1 `look`: a straightened, front-on picture of the screen in SCREEN millimetres (origin at the bottom-left of the
drawable area, x right, y up; CLAUDE.md conventions), built from the calibrated wrist camera, the arm's pose and the
re-located board. No homography guess: each screen point is projected through the camera model, so the picture is
right wherever the camera stands, as long as the drawing plane's depth is right.

The drawn line lies on the underside of the screen glass, below the marker surface the board model is fitted to.
Its depth (DRAW_DEPTH_MM, ~10 mm) was fitted from four marker-placed views of a drawn rectangle (stage 3.1, 2026-11-29).

The Kortex colour sensor's exposure cannot be locked (depth sensor only, Kortex VisionConfig docs), so `look` waits
until the auto exposure has settled and averages a few frames; the line is then found relative to local brightness
(sketch_extract), not by absolute grey levels.

Motion (planning only here; the arm moves through the aims-kinova motion server inside an approved envelope):
tilted screen views are allowed only above the envelope's low_zone_z_m (aims-kinova PR #5); `route` keeps every move
that touches the low zone upright at both ends, as the server requires.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .. import sketch_extract as SX
from . import board_model as B
from . import view_plan as V
from . import wrist_camera as W

DRAW_DEPTH_MM = 10.0      # drawing plane below the marker surface: fitted 2026-11-29 from 4 marker-placed sweep views of
                          # the drawn rectangle (sides agree to 0.26 mm rms, flat 9-11 mm); not a ruler value (glass <= 5 mm)
PX_PER_MM = 3.0           # straightened resolution (native ~3.2-3.8 px/mm from 0.34-0.40 m)
SATURATION = 250          # raw grey counted as glare; 245 (sketch_extract default) flagged unclipped screen (bg ~235-245)
SCREEN_MAX_SAT = 90       # HSV saturation: the screen is grey (~10-40), the frame red (>150)
SCREEN_MIN_VAL = 70       # HSV value: the frame's dark lip and deep shadow are not screen
MAX_CROSSING_GAP_MM = 1.5  # find_move_line: a move's line may dip this long where it crosses an older line
OLD_LINE_RATIO = 2.0      # diff: on an old line, change counts only if the line got this much stronger
BORDER_MM = 5.0           # ignore this much inside the screen edge: the frame lip and its shadow read as lines
ROOT = Path(__file__).resolve().parents[3]
RELOC = ROOT / "test_images" / "relocate"


# ---- screen geometry -----------------------------------------------------------------------------------------
@dataclass
class ScreenGeom:
    """The drawable screen in the board frame (mm) and the drawing plane's height."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    marker_z_m: float
    depth_mm: float = DRAW_DEPTH_MM
    px_per_mm: float = PX_PER_MM

    @classmethod
    def from_model(cls, model: dict | None = None, depth_mm: float = DRAW_DEPTH_MM, px_per_mm: float = PX_PER_MM):
        m = model or B.load_model()
        s = m["screen_in_board_mm"]
        return cls(s["x_min_mm"], s["x_max_mm"], s["y_min_mm"], s["y_max_mm"], float(m["marker_surface_z_m_when_taught"]),
                   depth_mm, px_per_mm)

    @property
    def size_mm(self) -> tuple[float, float]:
        return self.x_max - self.x_min, self.y_max - self.y_min

    @property
    def shape_px(self) -> tuple[int, int]:
        w, h = self.size_mm
        return int(round(h * self.px_per_mm)), int(round(w * self.px_per_mm))

    def to_board_m(self, sx, sy) -> np.ndarray:
        """Screen mm (bottom-left origin) -> points in the board frame (m), on the drawing plane."""
        sx, sy = np.asarray(sx, float), np.asarray(sy, float)
        return np.stack([(self.x_min + sx) / 1000, (self.y_min + sy) / 1000, np.full_like(sx, -self.depth_mm / 1000)], -1)

    def px_to_mm(self, col, row) -> tuple[np.ndarray, np.ndarray]:
        """Straightened-image pixel (column, row; row 0 at the top) -> screen mm."""
        return (np.asarray(col, float) + 0.5) / self.px_per_mm, self.size_mm[1] - (np.asarray(row, float) + 0.5) / self.px_per_mm

    def mm_to_px(self, sx, sy) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(sx, float) * self.px_per_mm - 0.5, (self.size_mm[1] - np.asarray(sy, float)) * self.px_per_mm - 0.5


def board_pose(result: dict, z: float) -> W.Pose:
    b = result["board"]
    return B.flat_pose(b["x"], b["y"], z, np.radians(b["yaw_deg"]))


def latest_board(z: float) -> tuple[W.Pose, str]:
    """The board from the newest re-locate (test_images/relocate/<time>/result.json)."""
    for d in sorted(RELOC.glob("2*"), reverse=True):
        if (d / "result.json").exists():
            return board_pose(json.loads((d / "result.json").read_text()), z), d.name
    raise SystemExit("no re-locate result: run scripts/relocate.py auto first")


def screen_points(board: W.Pose, g: ScreenGeom, n=(5, 4)) -> np.ndarray:
    """Base-frame points spread over the screen's drawing plane (for view planning)."""
    w, h = g.size_mm
    xs, ys = np.meshgrid(np.linspace(0, w, n[0]), np.linspace(0, h, n[1]))
    return board.apply(g.to_board_m(xs.ravel(), ys.ravel()))


# ---- 3.1 look: straighten, find lines and glare, annotate ---------------------------------------------------------
def camera_in_board(frame: np.ndarray, layout_mm_deg: dict, K, D, min_markers: int = 2) -> tuple[W.Pose | None, dict]:
    """The camera's pose in the BOARD frame from the toy's markers in this frame (PnP over all their corners).

    Independent of the arm's pose and of the wrist mount calibration (provisional, ~2 deg / 3 mm), which at 0.4 m
    would move the picture by several mm per view. None if fewer than min_markers are seen."""
    m = B.detect_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    ids = [i for i in sorted(m) if i in layout_mm_deg]
    if len(ids) < min_markers:
        return None, {"markers": ids}
    local = {i: B.flat_pose(v[0] / 1000, v[1] / 1000, 0.0, np.radians(v[2])) for i, v in layout_mm_deg.items()}
    obj = np.vstack([local[i].apply(B.LOCAL) for i in ids])
    img = np.vstack([m[i] for i in ids])
    ok, rv, tv = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, {"markers": ids}
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, D, rv, tv)
    pr, _ = cv2.projectPoints(obj, rv, tv, K, D)
    rms = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
    cam_from_board = W.Pose(Rotation.from_rotvec(rv.ravel()), tv.ravel())
    return cam_from_board.inv(), {"markers": ids, "pnp_rms_px": round(rms, 2)}


def rectify(frame: np.ndarray, status: dict, board: W.Pose, g: ScreenGeom, K, D, mount,
            cam_in_board: W.Pose | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Camera frame (BGR) -> (front-on screen image (BGR, row 0 = top of the screen), in-view mask).
    The camera pose comes from the markers in the frame (cam_in_board) when given, else from the arm's pose."""
    hh, ww = g.shape_px
    cols, rows = np.meshgrid(np.arange(ww), np.arange(hh))
    sx, sy = g.px_to_mm(cols, rows)
    p_board = g.to_board_m(sx.ravel(), sy.ravel())
    if cam_in_board is not None:
        pc = cam_in_board.inv().apply(p_board)
    else:
        pc = W.camera_pose(status, mount).inv().apply(board.apply(p_board))
    uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)
    uv = uv.reshape(hh, ww, 2).astype(np.float32)
    in_front = (pc[:, 2] > 0).reshape(hh, ww)
    H, Wd = frame.shape[:2]
    inview = in_front & (uv[..., 0] >= 0) & (uv[..., 0] <= Wd - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1)
    img = cv2.remap(frame, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img, inview


def native_px_per_mm(status: dict, board: W.Pose, g: ScreenGeom, K, mount) -> float:
    """Camera pixels per screen mm at the screen centre (the real resolution; the straightened image resamples it)."""
    w, h = g.size_mm
    c = board.apply(g.to_board_m(np.array(w / 2), np.array(h / 2)))
    pc = W.camera_pose(status, mount).inv().apply(c)
    return float(K[0, 0] / (pc[2] * 1000))


@dataclass
class Look:
    image: np.ndarray            # straightened screen, BGR
    inview: np.ndarray           # bool: pixel seen by the camera
    glare: np.ndarray            # bool: saturated (unknown)
    lines: np.ndarray            # bool: drawn line pixels
    response: np.ndarray         # line strength (sketch_extract)
    metrics: dict


def analyse(frames_bgr: list[np.ndarray], statuses: list[dict], board: W.Pose, g: ScreenGeom, K, D, mount,
            layout_mm_deg: dict | None = None) -> Look:
    """Average the straightened frames, then find lines and glare on the screen. With the marker layout, each frame is
    placed by its own markers (falls back to the arm's pose for a frame that sees fewer than 2)."""
    rects, sources = [], []
    for f, s in zip(frames_bgr, statuses):
        cib, info = camera_in_board(f, layout_mm_deg, K, D) if layout_mm_deg else (None, {})
        rects.append(rectify(f, s, board, g, K, D, mount, cib))
        sources.append(dict(info, source="markers" if cib is not None else "arm pose"))
    inview = np.logical_and.reduce([r[1] for r in rects])
    img = np.mean([r[0].astype(np.float32) for r in rects], axis=0).round().astype(np.uint8)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ex = SX.extract(rgb, None, SX.ExtractParams(px_per_mm=g.px_per_mm, saturation=SATURATION, border_mm=BORDER_MM))
    glare = (ex.unknown | (img.max(axis=2) >= SATURATION)) & inview
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    screen = (hsv[..., 1] <= SCREEN_MAX_SAT) & (hsv[..., 2] >= SCREEN_MIN_VAL)
    screen = cv2.morphologyEx(screen.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    screen = cv2.erode(screen, np.ones((3, 3), np.uint8)).astype(bool)
    inview = inview & screen                                   # the red frame and the dark lip are not screen
    lines = ex.mask & inview & ~glare
    seen = inview.mean()
    m = {"in_view_frac": round(float(seen), 3),
         "glare_frac_of_screen": round(float(glare.sum() / max(inview.sum(), 1)), 3),
         "usable_frac": round(float((inview & ~glare).mean()), 3),
         "noise_sigma": round(float(ex.stats["noise_sigma"]), 5),
         "line_px": int(lines.sum()),
         "native_px_per_mm": round(native_px_per_mm(statuses[-1], board, g, K, mount), 2),
         "tilt_deg": round(V.tilt_deg(W.tool_pose(statuses[-1])), 1),
         "frames": len(frames_bgr),
         "placed_by": sources[-1].get("source"), "markers": sources[-1].get("markers"),
         "pnp_rms_px": sources[-1].get("pnp_rms_px")}
    return Look(img, inview, glare, lines, ex.response, m)


def annotate(lk: Look, g: ScreenGeom, marks: dict | None = None, title: str = "") -> np.ndarray:
    """Straightened screen with a 10 mm grid, glare hatched red, found lines blue, out of view dark, marks labelled."""
    out = lk.image.copy()
    out[~lk.inview] = (out[~lk.inview] * 0.25).astype(np.uint8)
    hatch = np.zeros(out.shape[:2], bool)
    rr, cc = np.indices(out.shape[:2])
    hatch[((rr + cc) % 8) < 2] = True
    out[lk.glare & hatch] = (40, 40, 220)
    out[lk.lines] = (230, 120, 20)
    w, h = g.size_mm
    for x in np.arange(0, w + 1e-6, 10):
        c = int(round(float(g.mm_to_px(x, 0)[0])))
        cv2.line(out, (c, 0), (c, out.shape[0] - 1), (0, 160, 0) if x % 50 else (0, 220, 0), 1)
    for y in np.arange(0, h + 1e-6, 10):
        r = int(round(float(g.mm_to_px(0, y)[1])))
        cv2.line(out, (0, r), (out.shape[1] - 1, r), (0, 160, 0) if y % 50 else (0, 220, 0), 1)
    for name, (x, y) in (marks or {}).items():
        c, r = (int(round(float(v))) for v in g.mm_to_px(x, y))
        cv2.drawMarker(out, (c, r), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(out, name, (c + 6, r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    m = lk.metrics
    band = np.full((44, out.shape[1], 3), 255, np.uint8)
    cv2.putText(band, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(band, f"glare {m['glare_frac_of_screen']:.0%}  in view {m['in_view_frac']:.0%}  native "
                      f"{m['native_px_per_mm']} px/mm  tilt {m['tilt_deg']} deg  noise {m['noise_sigma']}",
                (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return np.vstack([out, band])


def rectangle_edges(lines: np.ndarray, g: ScreenGeom, min_frac: float = 0.35) -> dict:
    """Positions (screen mm) of an axis-aligned rectangle's sides, each found on its own, so a side hidden by glare does
    not lose the others: left/right = strongest column in the left/right half, top/bottom = strongest row in the
    top/bottom half, kept only if at least min_frac of the strongest side's weight. lines: a weight map
    (Look.response * Look.lines)."""
    hh, ww = lines.shape
    cols, rows = lines.sum(axis=0).astype(float), lines.sum(axis=1).astype(float)
    peak = max(cols.max(), rows.max(), 1e-12)

    def centre(p, k):
        lo, hi = max(0, k - 2), min(len(p), k + 3)
        return float(np.average(np.arange(lo, hi), weights=p[lo:hi] + 1e-12))

    out = {}
    for name, prof, lo, hi in (("left", cols, 0, ww // 2), ("right", cols, ww // 2, ww),
                               ("top", rows, 0, hh // 2), ("bottom", rows, hh // 2, hh)):
        k = lo + int(np.argmax(prof[lo:hi]))
        if prof[k] >= min_frac * peak:
            c = centre(prof, k)
            out[name] = float(g.px_to_mm(c, 0)[0]) if name in ("left", "right") else float(g.px_to_mm(0, c)[1])
    return out


def rectangle_corners(lines: np.ndarray, g: ScreenGeom, min_frac: float = 0.25) -> dict | None:
    """Corners (screen mm) of an axis-aligned drawn rectangle: the two strongest rows and columns of line pixels.
    For checking `look` against a ruler (stage 3.1); None if two of each are not found.

    lines: a weight map, best the line response inside the line mask (Look.response * Look.lines). A plain bool mask
    is several pixels wide and flat across, so its peak lands on an edge pixel: up to ~0.7 mm off in the synthetic
    test, against ~0.1 mm for the response-weighted profile."""
    def two_peaks(profile, sep_px):
        p = profile.astype(float)
        if p.max() <= 0:
            return None
        i = int(np.argmax(p))
        q = p.copy()
        q[max(0, i - sep_px):i + sep_px + 1] = 0
        j = int(np.argmax(q))
        if q[j] < min_frac * p[i]:
            return None
        def centre(k):                                   # weighted centre of the peak's +-2 px
            lo, hi = max(0, k - 2), min(len(p), k + 3)
            return float(np.average(np.arange(lo, hi), weights=p[lo:hi] + 1e-9))
        return sorted([centre(i), centre(j)])
    sep = int(10 * g.px_per_mm)
    rows = two_peaks(lines.sum(axis=1), sep)
    cols = two_peaks(lines.sum(axis=0), sep)
    if rows is None or cols is None:
        return None
    xs = [float(g.px_to_mm(c, 0)[0]) for c in cols]
    ys = [float(g.px_to_mm(0, r)[1]) for r in rows]            # rows[0] is nearer the top: larger y
    top, bottom = max(ys), min(ys)
    return {"TL": (xs[0], top), "TR": (xs[1], top), "BR": (xs[1], bottom), "BL": (xs[0], bottom)}


# ---- capture -------------------------------------------------------------------------------------------------------
def settled_frames(grab: W.RtspGrabber, n: int = 5, tol: float = 0.02, timeout_s: float = 6.0) -> tuple[list, dict]:
    """Wait until the auto exposure has settled (mean brightness of the last 3 frames within tol), then take n frames.
    Returns (frames, info)."""
    t, means, t0 = time.time(), [], time.time()
    while time.time() - t0 < timeout_s:
        f = grab.frame_after(t)
        t = time.time()
        means.append(float(cv2.resize(f, (160, 90)).mean()))
        if len(means) >= 3 and (max(means[-3:]) - min(means[-3:])) / max(np.mean(means[-3:]), 1) <= tol:
            break
    settled = len(means) >= 3 and (max(means[-3:]) - min(means[-3:])) / max(np.mean(means[-3:]), 1) <= tol
    frames = []
    for _ in range(n):
        frames.append(grab.frame_after(t))
        t = time.time()
    return frames, {"settled": bool(settled), "settle_frames": len(means), "brightness": round(means[-1], 1)}


# ---- motion planning that respects the envelope's height zone ----------------------------------------------------------
MIN_VIEW_RHO_M = 0.20    # tool distance from the base axis for screen views: a move at 0.195 m with a 34 deg wrist turn was
                         # aborted by the arm (ACTION_ABORT, abort_details 3; re-locate view, 2026-11-29)
MAX_TURN_DEG = 25.0      # per move for screen views (35 in view_plan): smaller wrist turns per command


def zone_ok(tool: W.Pose, env: dict, margin_m: float = 0.005) -> bool:
    """The aims-kinova envelope check for one pose, including the low zone (upright below low_zone_z_m)."""
    if not V.inside_envelope(tool, env, margin_m):
        return False
    z_line = env.get("low_zone_z_m")
    if z_line is not None and tool.t[2] <= z_line + margin_m:
        return V.tilt_deg(tool) <= env.get("low_zone_max_tilt_deg", 5.0) - 0.5
    return True


def upright(tool: W.Pose) -> W.Pose:
    """Same position, tool pointing straight down, keeping the tool's heading (its x axis seen from above)."""
    x = tool.R.apply([1.0, 0.0, 0.0])
    yaw = np.arctan2(x[1], x[0]) if np.hypot(x[0], x[1]) > 1e-6 else 0.0
    return W.Pose(Rotation.from_euler("z", yaw) * Rotation.from_euler("x", 180, degrees=True), tool.t.copy())


def route(cur: W.Pose, goal: W.Pose, env: dict, clear_m: float = 0.03, max_step_m: float = 0.22,
          max_turn_deg: float = MAX_TURN_DEG) -> list[W.Pose]:
    """Poses to send (ending at goal) so that no move brings a tilted tool into the envelope's low zone:
    both ends above the line -> direct; otherwise straighten above the line, travel upright at a safe height, and
    descend upright (or tilt into the goal only once above the line)."""
    z_line = env.get("low_zone_z_m")
    lim = env.get("low_zone_max_tilt_deg", 5.0) - 0.5
    if z_line is None:
        return V.path_to(cur, goal, max_step_m, max_turn_deg)
    above = z_line + clear_m
    if cur.t[2] > above - 1e-9 and goal.t[2] > above - 1e-9:
        return V.path_to(cur, goal, max_step_m, max_turn_deg)
    out: list[W.Pose] = []
    p = cur
    if V.tilt_deg(p) > lim:                                  # tilted: only possible above the line; straighten in place
        p = upright(p)
        out.append(p)
    if p.t[2] < above:                                       # lift straight up, upright
        p = W.Pose(p.R, np.array([p.t[0], p.t[1], above]))
        out.append(p)
    g_up = upright(goal) if V.tilt_deg(goal) > lim else goal
    over = W.Pose(g_up.R, np.array([goal.t[0], goal.t[1], max(above, goal.t[2])]))
    out += V.path_to(p, over, max_step_m, max_turn_deg)      # travel upright at a safe height
    if goal.t[2] < over.t[2] - 1e-9:
        out.append(goal)                                     # descend upright
    elif V.tilt_deg(goal) > lim:
        out += V.path_to(over, goal, max_step_m, max_turn_deg)   # tilt into the view, above the line
    return out


def plan_screen_views(board: W.Pose, g: ScreenGeom, env: dict, K, start: W.Pose, n: int = 6, model=None,
                      dist_m=(0.30, 0.45), tilts=(0, 10, 20, 30)) -> list[V.View]:
    """Up to n diverse views that see the whole screen, inside the envelope, above its low-zone line, and at least
    MIN_VIEW_RHO_M from the base axis."""
    z_floor = (env.get("low_zone_z_m") or env["box_min"][2]) + 0.02
    lim = V.ViewLimits(rho_min_m=MIN_VIEW_RHO_M, rho_max_m=0.25, dist_m=dist_m, n_dist=3, tilts_deg=tilts,
                       min_visible=1.0, margin_px=40.0, tool_z_min_m=z_floor)
    ref_x = W.camera_pose({"tool_pose": dict(zip(("x", "y", "z", "theta_x", "theta_y", "theta_z"),
                                                 V.kortex_pose(start)))}).R.apply([1.0, 0.0, 0.0])
    cands = [c for c in V.candidates(screen_points(board, g), lim, K=K, ref_x=ref_x) if zone_ok(c.tool, env, 0.01)]
    check = (lambda t: V.reachable(t, model)) if model is not None else None
    return V.order(V.select(cands, n, start, check), start)


# ---- 3.2 diff: what was drawn between two looks ----------------------------------------------------------------------
@dataclass
class Segment:
    axis: str                   # "x" (horizontal), "y" (vertical) or "other"
    p0: tuple                   # end points, screen mm (p0 has the smaller coordinate along the axis)
    p1: tuple
    length_mm: float
    strength_sigma: float       # mean change in noise sigmas
    across_mm: float            # where it runs: y for an x segment, x for a y segment
    end_hidden: bool = False    # the far end runs into pixels the camera cannot judge (frame lip, edge band, glare):
                                # the line may continue there, so the end is a lower bound (find_move_line)


def _align(before: Look, after: Look, valid: np.ndarray, max_px: float) -> np.ndarray:
    """Translation (px) that best lines up after with before (ECC on the lighting-flattened grey), at most max_px."""
    def flat(img):
        gry = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return gry / (cv2.GaussianBlur(gry, (0, 0), 15) + 1)
    a, b = flat(before.image), flat(after.image)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), valid.astype(np.uint8), 5)
    except cv2.error:
        return np.zeros(2)
    t = warp[:, 2].astype(float)
    return t if np.hypot(*t) <= max_px else np.zeros(2)


def _shift(img: np.ndarray, t: np.ndarray, nearest: bool = False) -> np.ndarray:
    M = np.float32([[1, 0, -t[0]], [0, 1, -t[1]]])
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, img.shape[1::-1], flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def diff(before: Look, after: Look, g: ScreenGeom, k_sigma: float = 5.0, min_len_mm: float = 2.0,
         max_align_mm: float = 2.0, merge_gap_mm: float = 6.0, merge_across_mm: float = 1.2,
         border_mm: float = BORDER_MM) -> dict:
    """New line segments in `after` that are not in `before` (both straightened into the same screen frame, possibly from
    different views). Only pixels seen without glare in BOTH looks count; a residual shift of up to max_align_mm is
    removed first. Returns {"segments": [Segment...] longest first, "valid": mask, "change": map, "shift_mm": ...}."""
    valid0 = before.inview & after.inview & ~before.glare & ~after.glare
    t = _align(before, after, valid0, max_align_mm * g.px_per_mm)
    resp_a = _shift(after.response.astype(np.float32), t)
    valid = valid0 & _shift(valid0.astype(np.uint8), t, nearest=True).astype(bool)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    b = int(round(border_mm * g.px_per_mm))                  # the frame's edge shifts between looks: never a new line
    valid[:b], valid[-b:], valid[:, :b], valid[:, -b:] = False, False, False, False
    change = resp_a - before.response.astype(np.float32)
    if valid.sum() < 100:
        return {"segments": [], "valid": valid, "change": change, "shift_mm": (t / g.px_per_mm).tolist(), "noise": None}
    med = float(np.median(change[valid]))
    sig = float(1.4826 * np.median(np.abs(change[valid] - med))) or 1e-9
    # old lines: where `before` already had a line AND `after` is not much stronger there. The same old line seen from
    # another angle differs by well under 2x; a new line drawn over a faint old trace (a grip-test stub, 2026-11-29)
    # is 3-10x stronger and must still count.
    k5 = np.ones((5, 5), np.uint8)
    before_max = cv2.dilate(before.response.astype(np.float32), k5)
    old = cv2.dilate(before.lines.astype(np.uint8), k5).astype(bool) & (resp_a < OLD_LINE_RATIO * before_max)
    new = (change > med + k_sigma * sig) & valid & ~old     # an old line seen from another angle is not new; a move
                                                           # that retraces an old line cannot be seen at all
    new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & valid
    n, lab, stats, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8), connectivity=8)
    pieces = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 4:
            continue
        sx, sy = g.px_to_mm(xs, ys)
        P = np.c_[sx, sy]
        c = P.mean(0)
        u, s_, vt = np.linalg.svd(P - c, full_matrices=False)
        d = vt[0]
        proj = (P - c) @ d
        lo, hi = np.percentile(proj, 2), np.percentile(proj, 98)
        if hi - lo < min_len_mm:
            continue
        ang = abs(np.degrees(np.arctan2(d[1], d[0]))) % 180
        axis = "x" if min(ang, 180 - ang) < 20 else ("y" if abs(ang - 90) < 20 else "other")
        w = (change[ys, xs] - med) / sig
        pieces.append({"axis": axis, "P": P, "w": w})
    # merge collinear pieces of one line split by noise or a glare gap
    segs: list[Segment] = []
    for axis in ("x", "y", "other"):
        ps = [p for p in pieces if p["axis"] == axis]
        if axis == "other":
            groups = [[p] for p in ps]
        else:
            ai, ci = (0, 1) if axis == "x" else (1, 0)
            ps.sort(key=lambda p: np.median(p["P"][:, ci]))
            groups = []
            for p in ps:
                for gr in groups:
                    across = np.median(np.concatenate([q["P"][:, ci] for q in gr]))
                    span = np.concatenate([q["P"][:, ai] for q in gr])
                    gap = max(p["P"][:, ai].min() - span.max(), span.min() - p["P"][:, ai].max(), 0.0)
                    if abs(np.median(p["P"][:, ci]) - across) <= merge_across_mm and gap <= merge_gap_mm:
                        gr.append(p)
                        break
                else:
                    groups.append([p])
        for gr in groups:
            P = np.vstack([q["P"] for q in gr])
            w = np.concatenate([q["w"] for q in gr])
            if axis == "other":
                c = P.mean(0)
                d = np.linalg.svd(P - c, full_matrices=False)[2][0]
                proj = (P - c) @ d
                a0, a1 = c + np.percentile(proj, 2) * d, c + np.percentile(proj, 98) * d
                across = float("nan")
            else:
                ai, ci = (0, 1) if axis == "x" else (1, 0)
                across = float(np.average(P[:, ci], weights=np.clip(w, 1e-3, None)))
                lo, hi = np.percentile(P[:, ai], 2), np.percentile(P[:, ai], 98)
                a0, a1 = np.zeros(2), np.zeros(2)
                a0[ai], a1[ai], a0[ci], a1[ci] = lo, hi, across, across
            if axis != "other":
                a0, a1 = _refine_ends(np.clip(change, 0, None), g, axis, across, a0, a1)   # old lines cancel here
            L = float(np.hypot(*(a1 - a0)))
            if L >= min_len_mm:
                segs.append(Segment(axis, tuple(np.round(a0, 2)), tuple(np.round(a1, 2)), round(L, 2),
                                    round(float(np.mean(w)), 1), round(across, 2)))
    segs.sort(key=lambda s: -s.length_mm)
    return {"segments": segs, "valid": valid, "change": change, "shift_mm": (t / g.px_per_mm).round(2).tolist(),
            "noise": sig, "old": old}


def _refine_ends(resp: np.ndarray, g: ScreenGeom, axis: str, across: float, a0, a1, half_width_mm: float = 0.7,
                 search_mm: float = 3.0):
    """Move each end of an axis-aligned segment to where the line strength falls to half its median along the
    segment. Thresholding the (along-the-line averaged) strength puts the ends ~1-1.5 mm too far out."""
    ai = 0 if axis == "x" else 1
    lo, hi = a0[ai], a1[ai]
    step = 1.0 / g.px_per_mm
    s = np.arange(lo - search_mm, hi + search_mm + 1e-9, step)
    offs = np.arange(-half_width_mm, half_width_mm + 1e-9, step)
    prof = []
    for o in offs:
        x = s if axis == "x" else np.full_like(s, across + o)
        y = np.full_like(s, across + o) if axis == "x" else s
        c, r = g.mm_to_px(x, y)
        prof.append(cv2.remap(resp.astype(np.float32), c.astype(np.float32)[None], r.astype(np.float32)[None],
                              cv2.INTER_LINEAR)[0])
    prof = np.max(prof, axis=0)
    inside = (s >= lo) & (s <= hi)
    if inside.sum() < 3:
        return a0, a1
    half = 0.5 * float(np.median(prof[inside]))
    above = prof >= half
    i_lo, i_hi = np.searchsorted(s, lo), np.searchsorted(s, hi) - 1
    if not above[i_lo:i_hi + 1].any():
        return a0, a1
    gap = int(round(MAX_CROSSING_GAP_MM / step))         # step over a crossing with an older line (see find_move_line)
    j = i_lo
    while not above[j]:                                  # started past the end: walk inward first
        j += 1
    while j > 0:
        if above[j - 1]:
            j -= 1
            continue
        nxt = [q for q in range(j - 2, max(-1, j - 2 - gap), -1) if above[q]]
        if not nxt:
            break
        j = nxt[0]
    k = i_hi
    while not above[k]:
        k -= 1
    while k < len(s) - 1:
        if above[k + 1]:
            k += 1
            continue
        nxt = [q for q in range(k + 2, min(len(s), k + 2 + gap)) if above[q]]
        if not nxt:
            break
        k = nxt[0]
    def cross(i_in, i_out):                              # sub-pixel: where the profile crosses half
        if i_out < 0 or i_out >= len(s) or above[i_out]:
            return s[i_in]
        p_in, p_out = prof[i_in], prof[i_out]
        return s[i_in] + (s[i_out] - s[i_in]) * (p_in - half) / max(p_in - p_out, 1e-12)
    n0, n1 = np.array(a0, float), np.array(a1, float)
    n0[ai], n1[ai] = cross(j, j - 1), cross(k, k + 1)
    return n0, n1


def visible_fraction(valid: np.ndarray, g: ScreenGeom, start_mm, axis: str, mm: float) -> float:
    """Share of an expected straight move (from start_mm, mm along axis) that lies in pixels both looks saw clearly."""
    t = np.linspace(0, 1, 50)
    x = start_mm[0] + (mm * t if axis == "x" else 0 * t)
    y = start_mm[1] + (mm * t if axis == "y" else 0 * t)
    c, r = (np.round(v).astype(int) for v in g.mm_to_px(x, y))
    ok = (c >= 0) & (c < valid.shape[1]) & (r >= 0) & (r < valid.shape[0])
    return float(np.mean(valid[r[ok], c[ok]])) if ok.any() else 0.0


def readings_from_move(seg: Segment, axis: str, mm: float, tag: str) -> list[dict]:
    """Cursor readings from the line one knob move drew: along the move, the cursor is at the line's far end; across
    it, the cursor is where the line runs. The line's start is returned too ("start", not a reading of the cursor now):
    it must match where the previous readings put the cursor (see add_move_readings)."""
    if seg.axis != axis:
        return []
    ai = 0 if axis == "x" else 1
    end = (seg.p1 if mm > 0 else seg.p0)[ai]
    start = (seg.p0 if mm > 0 else seg.p1)[ai]
    other = "y" if axis == "x" else "x"
    return [{"axis": axis, "value": float(end), "source": f"{tag}: end of the {axis} line", "kind": "end",
             "start": float(start)},
            {"axis": other, "value": float(seg.across_mm), "source": f"{tag}: where the {axis} line runs", "kind": "across"}]


def add_move_readings(readings: list[dict], new: list[dict], tol_mm: float = 1.5) -> dict:
    """Append one move's readings. Readings of the moved axis taken BEFORE the move describe where the cursor was:
    they are retired (current=False), after checking that the new line starts where they put the cursor (chain check).
    Readings of the other axis stay current: that coordinate did not change. Returns the chain check."""
    end = next((r for r in new if r.get("kind") == "end"), None)
    check = {}
    if end is not None:
        prior = [r for r in readings if r["axis"] == end["axis"] and r.get("current", True)]
        if prior:
            p = float(np.mean([r["value"] for r in prior]))
            check = {"axis": end["axis"], "line_start": end["start"], "prior": round(p, 2),
                     "diff_mm": round(abs(end["start"] - p), 2), "ok": abs(end["start"] - p) <= tol_mm}
            for r in prior:
                r["current"] = False
        end["chain_ok"] = check.get("ok")
    for r in new:
        r.setdefault("current", True)
        readings.append(r)
    return check


def accept_cursor(readings: list[dict], tol_mm: float = 1.5) -> dict:
    """report_cursor's check: each axis needs two readings from different sources within tol_mm of each other.
    Returns {"ok", "x", "y", "why"}; the value is the mean of the largest agreeing group."""
    out, why = {"ok": True}, []
    for axis in ("x", "y"):
        rs = [r for r in readings if r["axis"] == axis and r.get("current", True)]
        best = []
        for r in rs:
            grp = [q for q in rs if abs(q["value"] - r["value"]) <= tol_mm]
            if len({q["source"] for q in grp}) > len({q["source"] for q in best}):
                best = grp
        chained = [r for r in rs if r.get("kind") == "end" and r.get("chain_ok")]
        if len({q["source"] for q in best}) >= 2:
            out[axis] = round(float(np.mean([q["value"] for q in best])), 2)
            out[f"{axis}_spread_mm"] = round(float(np.ptp([q["value"] for q in best])), 2)
        elif len(rs) == 1 and chained:
            # one current reading: the end of the last line on this axis, whose start matched the cursor's previous
            # position (two looks agree on where the line began, so its end is trusted)
            out[axis] = round(chained[0]["value"], 2)
            out[f"{axis}_spread_mm"] = 0.0
            out[f"{axis}_by"] = "chain"
        else:
            out["ok"] = False
            out[axis] = None
            why.append(f"{axis}: {len(rs)} reading(s), no two from different sources within {tol_mm} mm "
                       f"({', '.join(f'{q['value']:.1f}' for q in rs) or 'none'})")
    out["why"] = "; ".join(why)
    return out


def annotate_diff(before: Look, after: Look, d: dict, g: ScreenGeom, marks: dict | None = None, title: str = "") -> np.ndarray:
    """before | after | change, with the found segments drawn (red, numbered) and invalid pixels dark."""
    ch = d["change"]
    sig = d["noise"] or 1.0
    vis = np.clip(128 + 12 * ch / sig, 0, 255).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    vis[~d["valid"]] = (40, 20, 20)
    panels = [before.image.copy(), after.image.copy(), vis]
    for p in panels:
        for i, s in enumerate(d["segments"], 1):
            a = tuple(int(round(float(v))) for v in g.mm_to_px(*s.p0))
            b = tuple(int(round(float(v))) for v in g.mm_to_px(*s.p1))
            cv2.line(p, a, b, (0, 0, 255), 1)
            cv2.putText(p, str(i), (b[0] + 4, b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        for name, (x, y) in (marks or {}).items():
            c, r = (int(round(float(v))) for v in g.mm_to_px(x, y))
            cv2.drawMarker(p, (c, r), (0, 160, 0), cv2.MARKER_CROSS, 16, 2)
    row = np.hstack([cv2.copyMakeBorder(p, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels])
    band = np.full((22 + 16 * max(1, len(d["segments"][:4])), row.shape[1], 3), 255, np.uint8)
    cv2.putText(band, title + f"   shift {d['shift_mm']} mm", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    for i, s in enumerate(d["segments"][:4], 1):
        cv2.putText(band, f"{i}: {s.axis} {s.p0} -> {s.p1}, {s.length_mm} mm, {s.strength_sigma} sigma", (6, 15 + 16 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1)
    return np.vstack([row, band])


def find_move_line(d: dict, g: ScreenGeom, axis: str, start_est, mm: float, search_mm: float = 12.0,
                   k_sigma: float = 3.0, min_len_mm: float = 1.5) -> Segment | None:
    """The line one known knob move drew, searched where it must be: parallel to `axis`, starting within search_mm of
    start_est (window mm) and running in the move's direction. Scans strips across the move, picks the strip with the
    most new-line evidence (positive change in noise sigmas, valid pixels only), then takes the longest run above
    k_sigma along it and refines its ends at half strength. More robust than generic segmentation for a faint line
    that touches old lines and noise (stage 3.2, 2026-11-29)."""
    ch = d["change"]
    sig = d["noise"] or 1e-9
    ok = d["valid"] & ~d.get("old", np.zeros_like(d["valid"]))     # never on an old line (as in diff's segments)
    z = np.where(ok, np.clip(ch / sig, 0, 20), 0).astype(np.float32)
    ai, ci = (0, 1) if axis == "x" else (1, 0)
    step = 1.0 / g.px_per_mm
    a_lo = start_est[ai] + min(0.0, mm) - search_mm
    a_hi = start_est[ai] + max(0.0, mm) + search_mm
    along = np.arange(a_lo, a_hi + 1e-9, step)
    best = None
    for c in np.arange(start_est[ci] - search_mm, start_est[ci] + search_mm + 1e-9, step):
        cols = []
        for o in (-step, 0.0, step):                      # +-1 px across: the line is ~2 px wide
            x = along if axis == "x" else np.full_like(along, c + o)
            y = np.full_like(along, c + o) if axis == "x" else along
            cc, rr = g.mm_to_px(x, y)
            cols.append(cv2.remap(z, cc.astype(np.float32)[None], rr.astype(np.float32)[None], cv2.INTER_LINEAR)[0])
        prof = np.max(cols, axis=0)
        sm = np.convolve(prof, np.ones(3) / 3, mode="same")
        on = sm > k_sigma
        # longest run
        runs, i = [], 0
        while i < len(on):
            if on[i]:
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                runs.append((i, j))
                i = j + 1
            else:
                i += 1
        # bridge short gaps: where the line crosses an older one, both sides are dark and the line response collapses
        # for ~1 mm (2026-11-29: two stop lines read 2-7 mm short at crossings)
        gap_px = int(round(MAX_CROSSING_GAP_MM / step))
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] - 1 <= gap_px:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append(r)
        runs = merged
        # the move's line starts at the pen and runs the move's way: its near end within search_mm of the estimate
        s0 = start_est[ai]
        runs = [(i, j) for i, j in runs
                if (abs(along[i] - s0) <= search_mm if mm > 0 else abs(along[j] - s0) <= search_mm)]
        if not runs:
            continue
        i, j = max(runs, key=lambda r: prof[r[0]:r[1] + 1].sum())
        score = float(prof[i:j + 1].sum())
        if best is None or score > best[0]:
            best = (score, c, i, j, prof)
    if best is None:
        return None
    score, c, i, j, prof = best
    # where the line runs: strength-weighted centre across it (uncapped change; the capped strips above tie, and the
    # first, lowest one would win: ~0.5 mm low in the synthetic test)
    pos = np.clip(ch, 0, None).astype(np.float32)
    seg_along = along[i:j + 1]
    offs = np.arange(c - 1.5, c + 1.5 + 1e-9, step / 2)
    w = []
    for o in offs:
        x = seg_along if axis == "x" else np.full_like(seg_along, o)
        y = np.full_like(seg_along, o) if axis == "x" else seg_along
        cc, rr = g.mm_to_px(x, y)
        w.append(float(np.mean(cv2.remap(pos, cc.astype(np.float32)[None], rr.astype(np.float32)[None],
                                         cv2.INTER_LINEAR)[0])))
    w = np.array(w)
    keep = w >= 0.5 * w.max()
    if keep.any() and w[keep].sum() > 0:
        c = float(np.average(offs[keep], weights=w[keep]))
    p0, p1 = np.zeros(2), np.zeros(2)
    p0[ai], p1[ai], p0[ci], p1[ci] = along[i], along[j], c, c
    p0, p1 = _refine_ends(np.where(d["valid"], np.clip(ch, 0, None), 0), g, axis, float(c), p0, p1,
                          search_mm=12.0)   # follow the line past crossings; only pixels the camera can judge
    L = float(np.hypot(*(p1 - p0)))
    if L < min_len_mm:
        return None
    far = np.array(p1 if mm > 0 else p0, float)
    beyond = far.copy()
    beyond[ai] += np.sign(mm) * 1.5                          # 1.5 mm past the far end: can the camera judge it?
    bc, br = (int(round(float(v))) for v in g.mm_to_px(*beyond))
    seen = 0 <= br < d["valid"].shape[0] and 0 <= bc < d["valid"].shape[1] and bool(d["valid"][br, bc])
    return Segment(axis, tuple(np.round(p0, 2)), tuple(np.round(p1, 2)), round(L, 2),
                   round(float(prof[i:j + 1].mean()), 1), round(float(c), 2), end_hidden=not seen)
