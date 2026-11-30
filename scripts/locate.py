"""Cursor-locate tools, stage 3.1: `look` at the screen with the wrist camera (green arm).

Only `sweep` and `look` move the arm, through the aims-kinova motion server started with
hardware/envelopes/cursor_locate_10.json (needs aims-kinova with low_zone_z_m) and approved by a person. Re-locate the
board first (scripts/relocate.py auto) so the board pose is current; nothing here moves the toy or turns a knob.

    uv run python scripts/locate.py plan [--n 6]              # screen views for the last re-locate; no arm motion
    uv run python scripts/locate.py sweep                     # visit them, save frames + straightened looks
    uv run python scripts/locate.py look --view 2             # one view again
    uv run python scripts/locate.py analyse [--depth 10]      # redo the looks from the saved frames (no arm)
    uv run python scripts/locate.py check --corners "TL=37,88 TR=117,88 BR=117,20 BL=37,20"   # vs a ruler (no arm)
    uv run python scripts/locate.py replay test_images/relocate/20261124-223747                # old frames (no arm)

Stage 3.2 (diff + guarded turn; `snap` and `turn` move the arm):
    uv run python scripts/locate.py start --pen-window 45,96.3 --unc 6    # new session: pen estimate (window mm)
    uv run python scripts/locate.py snap --view 4 --tag b0                # look, saved under a tag
    uv run python scripts/locate.py turn --axis y --mm 5                  # guarded knob move, safe route there and back
    uv run python scripts/locate.py diff --before b0 --after a1 --move y:5   # new line -> cursor readings (no arm)
    uv run python scripts/locate.py report                                # two readings per axis within 1.5 mm (no arm)

Two screen frames: the camera reports the VISIBLE window (board_model.json screen_in_board_mm, 159.8 x 113.3 mm); the
end-stop guard works in the pen's TRAVEL (152.6 x 101.7 mm from stop to stop, 2026-11-29). travel = window +
WINDOW_TO_TRAVEL_MM, measured from the end stops seen by the camera (hand-turned to each stop, 2026-11-29).

Output: test_images/locate/<time>/ (git-ignored): views.json, look_XX_fN.png + .json (raw frames, arm status),
look_XX.png (annotated), looks.json (metrics).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from etch_sim.real import board_model as B
from etch_sim.real import locate_tools as LT
from etch_sim.real import view_plan as V
from etch_sim.real import wrist_camera as W

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "test_images" / "locate"
ENV_FILE = ROOT / "hardware" / "envelopes" / "cursor_locate_10.json"
LIVE = ROOT / "hardware" / "knob_poses_live.json"
WINDOW_TO_TRAVEL_MM = (-5.1, -3.8)   # measured 2026-11-29: left/bottom end stops at window (5.1, 3.8) +-0.5 (stops_final.json)


def session(new: bool = False) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    olds = sorted(p for p in OUT.glob("2*") if p.is_dir())
    if new or not olds:
        s = OUT / time.strftime("%Y%m%d-%H%M%S")
        s.mkdir()
        return s
    return olds[-1]


def pose_of(v: list[float]) -> W.Pose:
    return W.Pose(Rotation.from_euler("xyz", v[3:], degrees=True), np.array(v[:3]))


def context(depth: float | None = None):
    model = B.load_model()
    g = LT.ScreenGeom.from_model(model, depth if depth is not None else LT.DRAW_DEPTH_MM)
    board, src = LT.latest_board(g.marker_z_m)
    return model, g, board, src


# ---- plan ---------------------------------------------------------------------------------------------------------
def plan(a) -> None:
    from etch_sim.mj.scene import EtchScene
    env = json.loads(ENV_FILE.read_text())
    _, g, board, src = context()
    K = W.load_calibration()[0]
    st = W.arm_status()
    cur = W.tool_pose(st)
    views = LT.plan_screen_views(board, g, env, K, cur, a.n, EtchScene().model)
    if not views:
        raise SystemExit("no screen view fits the envelope for this board placement. Nothing written.")
    s = session(True)
    out, prev = [], cur
    print(f"board from re-locate {src}: ({board.t[0]:.3f}, {board.t[1]:.3f}) m; arm at {np.round(cur.t, 3)}")
    for j, v in enumerate(views):
        steps = LT.route(prev, v.tool, env)
        ok = all(LT.zone_ok(p, env, 0.0) for p in steps)
        dist = float(np.linalg.norm(v.cam.t - board.t))
        print(f"  view {j}: tool {np.round(v.tool.t, 3)} tilt {V.tilt_deg(v.tool):.0f} deg, camera {dist:.2f} m from the "
              f"board, {len(steps)} move(s){'' if ok else '  OUTSIDE THE ENVELOPE'}")
        if not ok:
            raise SystemExit("a planned move is outside the envelope: not written")
        out.append({"pose": V.kortex_pose(v.tool), "tilt_deg": round(V.tilt_deg(v.tool), 1)})
        prev = v.tool
    (s / "views.json").write_text(json.dumps({"board": src, "envelope": ENV_FILE.name, "views": out}, indent=1))
    print(f"wrote {s.relative_to(ROOT)}/views.json ({len(out)} views)")


# ---- sweep / look (arm) -------------------------------------------------------------------------------------------
def visit(s: Path, idx: list[int], frames: int) -> None:
    from etch_sim.real.backend import ArmRefused
    from etch_sim.real.view_run import ViewRunner
    env = json.loads(ENV_FILE.read_text())
    views = json.loads((s / "views.json").read_text())["views"]
    r = ViewRunner()
    try:
        for j in idx:
            cur = W.tool_pose(r.status())
            for p in LT.route(cur, pose_of(views[j]["pose"]), env):
                r.move(V.kortex_pose(p), f"view {j}")
            time.sleep(0.8)
            fr, info = LT.settled_frames(r.grab, frames)
            st = r.status()
            for k, f in enumerate(fr):
                cv2.imwrite(str(s / f"look_{j:02d}_f{k}.png"), f)
            (s / f"look_{j:02d}.json").write_text(json.dumps({"status": st, "t": time.time(), "settle": info,
                                                               "planned": views[j]["pose"]}, indent=1))
            print(f"  view {j}: {len(fr)} frames, exposure {'settled' if info['settled'] else 'NOT settled'} "
                  f"(brightness {info['brightness']})", flush=True)
    except ArmRefused as e:
        print(f"REFUSED: {e}\nThe routine has ended; nothing retries. Frames saved so far are kept.")
        raise SystemExit(1)
    finally:
        r.close()


def sweep(a) -> None:
    s = session()
    n = len(json.loads((s / "views.json").read_text())["views"])
    visit(s, list(range(n)), a.frames)
    analyse(a)


def look(a) -> None:
    visit(session(), [a.view], a.frames)
    analyse(a)


# ---- analyse / check (no arm) -------------------------------------------------------------------------------------
def load_looks(s: Path, g, board, model):
    K, D, mount = W.load_calibration()
    looks = {}
    for js in sorted(s.glob("look_??.json")):
        j = int(js.stem.split("_")[1])
        st = json.loads(js.read_text())["status"]
        fr = [cv2.imread(str(p)) for p in sorted(s.glob(f"look_{j:02d}_f*.png"))]
        if fr:
            looks[j] = LT.analyse(fr, [st] * len(fr), board, g, K, D, mount, model["markers"])
    return looks


def analyse(a) -> None:
    s = session()
    model, g, board, _ = context(getattr(a, "depth", None))
    looks = load_looks(s, g, board, model)
    rows = {}
    for j, lk in looks.items():
        cv2.imwrite(str(s / f"look_{j:02d}.png"), LT.annotate(lk, g, {}, f"view {j}, depth {g.depth_mm:g} mm"))
        rows[j] = lk.metrics
        m = lk.metrics
        print(f"  view {j}: glare {m['glare_frac_of_screen']:.0%}, usable {m['usable_frac']:.0%}, native "
              f"{m['native_px_per_mm']} px/mm, tilt {m['tilt_deg']}, placed by {m['placed_by']} {m['markers']} "
              f"({m['pnp_rms_px']} px)")
    best = sorted(rows, key=lambda j: -rows[j]["usable_frac"])[:2]
    (s / "looks.json").write_text(json.dumps({"depth_mm": g.depth_mm, "looks": rows, "best": best}, indent=1))
    print(f"best views (most usable screen): {best}; annotated looks in {s.relative_to(ROOT)}/")


def parse_corners(txt: str) -> dict:
    out = {}
    for part in txt.split():
        k, v = part.split("=")
        x, y = (float(t) for t in v.split(","))
        out[k.upper()] = (x, y)
    return out


def check(a) -> None:
    truth = parse_corners(a.corners)
    s = session()
    model, g, board, _ = context(a.depth)
    for j, lk in load_looks(s, g, board, model).items():
        found = LT.rectangle_corners(lk.response * lk.lines, g)
        if found is None:
            print(f"  view {j}: rectangle not found (glare {lk.metrics['glare_frac_of_screen']:.0%})")
            continue
        errs = {k: float(np.hypot(found[k][0] - truth[k][0], found[k][1] - truth[k][1])) for k in truth if k in found}
        print(f"  view {j}: " + "  ".join(f"{k} ({found[k][0]:.1f}, {found[k][1]:.1f}) err {e:.1f} mm" for k, e in errs.items())
              + f"   max {max(errs.values()):.1f} mm")
        marks = {f"{k} ruler": truth[k] for k in truth}
        cv2.imwrite(str(s / f"check_{j:02d}.png"), LT.annotate(lk, g, marks, f"view {j}: red = ruler corners"))


def replay(a) -> None:
    d = Path(a.dir)
    model = B.load_model()
    g = LT.ScreenGeom.from_model(model, a.depth if a.depth is not None else LT.DRAW_DEPTH_MM)
    board = LT.board_pose(json.loads((d / "result.json").read_text()), g.marker_z_m)
    K, D, mount = W.load_calibration()
    out = d / "replay"
    out.mkdir(exist_ok=True)
    for p in sorted(d.glob("view_*.png")):
        st = json.loads(p.with_suffix(".json").read_text())["status"]
        lk = LT.analyse([cv2.imread(str(p))], [st], board, g, K, D, mount, model["markers"])
        cv2.imwrite(str(out / p.name), LT.annotate(lk, g, {}, f"{d.name} {p.stem}"))
        print(f"  {p.stem}: {lk.metrics}")
    print(f"annotated in {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


# ---- 3.2: tagged looks, guarded turns, diff, report ------------------------------------------------------------------
def state_path(s: Path) -> Path:
    return s / "state.json"


def load_state(s: Path) -> dict:
    p = state_path(s)
    if not p.exists():
        raise SystemExit(f"no locate state in {s.relative_to(ROOT)}: run `locate.py start` first")
    return json.loads(p.read_text())


def save_state(s: Path, st: dict) -> None:
    state_path(s).write_text(json.dumps(st, indent=1))


def start(a) -> None:
    """New 3.2 session: the views of the newest sweep plus a pen estimate (window mm) and its uncertainty."""
    s0 = session()
    if not (s0 / "views.json").exists():
        raise SystemExit("plan views first (locate.py plan)")
    x, y = (float(v) for v in a.pen_window.split(","))
    tx, ty = x + WINDOW_TO_TRAVEL_MM[0], y + WINDOW_TO_TRAVEL_MM[1]
    st = {"pen_travel_mm": [tx, ty], "unc_mm": [a.unc, a.unc], "last_dir": {"x": 0.0, "y": 0.0},
          "window_to_travel_mm": list(WINDOW_TO_TRAVEL_MM), "readings": [], "log": [],
          "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_state(s0, st)
    print(f"session {s0.relative_to(ROOT)}: pen ~ window ({x}, {y}) = travel ({tx:.1f}, {ty:.1f}) +- {a.unc} mm")


def wait_ready(timeout_s: float = 20.0) -> str:
    """The arm reads SERVOING_MANUALLY_CONTROLLED for a moment after commands (MEMORY: harmless); wait for READY through
    the motion server (a `kinova` CLI call would itself set that state again)."""
    from etch_sim.real import ArmClient
    c = ArmClient()
    try:
        t0 = time.time()
        while True:
            st = c.call("status")["state"].get("arm_state")
            if st == "ARMSTATE_SERVOING_READY" or time.time() - t0 > timeout_s:
                return st
            time.sleep(1.0)
    finally:
        c.close()


def snap(a) -> None:
    s = session()
    from etch_sim.real.backend import ArmRefused
    from etch_sim.real.view_run import ViewRunner
    wait_ready()
    env = json.loads(ENV_FILE.read_text())
    views = json.loads((s / "views.json").read_text())["views"]
    r = ViewRunner()
    try:
        cur = W.tool_pose(r.status())
        for p in LT.route(cur, pose_of(views[a.view]["pose"]), env):
            r.move(V.kortex_pose(p), f"view {a.view}")
        time.sleep(0.8)
        fr, info = LT.settled_frames(r.grab, a.frames)
        stt = r.status()
    except ArmRefused as e:
        print(f"REFUSED: {e}\nThe routine has ended; nothing retries.")
        raise SystemExit(1)
    finally:
        r.close()
    for k, f in enumerate(fr):
        cv2.imwrite(str(s / f"snap_{a.tag}_f{k}.png"), f)
    (s / f"snap_{a.tag}.json").write_text(json.dumps({"status": stt, "view": a.view, "t": time.time(), "settle": info}, indent=1))
    model, g, board, _ = context()
    lk = load_snap(s, a.tag, g, board, model)
    cv2.imwrite(str(s / f"snap_{a.tag}.png"), LT.annotate(lk, g, {}, f"snap {a.tag} (view {a.view})"))
    m = lk.metrics
    print(f"snap {a.tag}: view {a.view}, glare {m['glare_frac_of_screen']:.0%}, placed by {m['placed_by']} {m['markers']}, "
          f"exposure {'settled' if info['settled'] else 'NOT settled'}")


def load_snap(s: Path, tag: str, g, board, model) -> LT.Look:
    K, D, mount = W.load_calibration()
    st = json.loads((s / f"snap_{tag}.json").read_text())["status"]
    fr = [cv2.imread(str(p)) for p in sorted(s.glob(f"snap_{tag}_f*.png"))]
    if not fr:
        raise SystemExit(f"no frames for snap {tag}")
    return LT.analyse(fr, [st] * len(fr), board, g, K, D, mount, model["markers"])


def turn(a) -> None:
    """One guarded knob move: safe route to the knob's approach pose, grasp (close fully, ease 0.010), turn through the
    end-stop guard (15 deg steps at 5 deg/s near an edge), release, back up. Backlash is NOT compensated: the camera
    measures what was drawn."""
    from etch_sim.draw import Calib
    from etch_sim.endstop import EndStopRisk, GuardedDrawer, GuardParams, TravelGuard
    from etch_sim.kernel import ToyParams
    from etch_sim.real import ArmClient, ArmRefused, RealBackend
    s = session()
    stt = load_state(s)
    env = json.loads(ENV_FILE.read_text())
    poses = json.loads(LIVE.read_text())
    toy = ToyParams()
    calib = Calib({ax: toy.axis(ax).k_mm_per_deg for ax in "xy"}, {ax: toy.axis(ax).delta_deg for ax in "xy"})
    guard = TravelGuard(GuardParams(travel_mm={"x": toy.x.travel_mm, "y": toy.y.travel_mm}, margin_mm=5.0))
    for i, ax in enumerate("xy"):
        guard.anchor(ax, stt["pen_travel_mm"][i], stt["unc_mm"][i])
        guard.last_dir[ax] = stt["last_dir"][ax]
    try:
        guard.check(a.axis, a.mm)                                  # refuse before anything moves
    except EndStopRisk as e:
        raise SystemExit(f"refused by the end-stop guard: {e}. Nothing moved.")
    if abs(a.mm) > a.max_mm:
        raise SystemExit(f"refused: {a.mm} mm > --max-mm {a.max_mm}. Nothing moved.")
    c = ArmClient()
    try:
        cur = W.tool_pose(c.call("status")["state"])
        above = poses["knobs"][a.axis]["above"]
        for p in LT.route(cur, pose_of(above), env):
            q = V.kortex_pose(p)
            print(f"  move to the {a.axis} knob: {q}", flush=True)
            c.call("move_pose", x=q[0], y=q[1], z=q[2], theta_x=q[3], theta_y=q[4], theta_z=q[5])
        b = RealBackend(c, poses)
        d = GuardedDrawer(b, calib, guard, slow_dps=a.slow_dps, compensate_backlash=False)
        t0 = time.time()
        d.move(a.axis, a.mm)
        b.release()
    except ArmRefused as e:
        print(f"REFUSED: {e}\nThe routine has ended; nothing retries.")
        raise SystemExit(1)
    finally:
        c.close()
    i = 0 if a.axis == "x" else 1
    stt["pen_travel_mm"][i], stt["unc_mm"][i] = guard.pos[a.axis], guard.unc[a.axis]
    stt["last_dir"][a.axis] = 1.0 if a.mm > 0 else -1.0
    stt["log"].append({"turn": f"{a.axis}:{a.mm:+g}", "slow_steps": d.slow_steps, "s": round(time.time() - t0, 1),
                       "grasps": [e for e in b.log if e.get("skill") == "grasp_knob"]})
    save_state(s, stt)
    print(f"turned {a.axis} {a.mm:+g} mm ({d.slow_steps} slow steps) in {time.time() - t0:.0f} s; pen estimate travel "
          f"({stt['pen_travel_mm'][0]:.1f}, {stt['pen_travel_mm'][1]:.1f}) +- ({stt['unc_mm'][0]:.1f}, {stt['unc_mm'][1]:.1f}) mm")


def diff_cmd(a) -> None:
    s = session()
    stt = load_state(s)
    model, g, board, _ = context()
    A, Bk = load_snap(s, a.before, g, board, model), load_snap(s, a.after, g, board, model)
    d = LT.diff(A, Bk, g, border_mm=a.border if a.border is not None else LT.BORDER_MM)
    print(f"diff {a.before} -> {a.after}: residual shift {d['shift_mm']} mm, {len(d['segments'])} new segment(s)")
    for i, sg in enumerate(d["segments"][:6], 1):
        print(f"  {i}: {sg.axis} {tuple(float(v) for v in sg.p0)} -> {tuple(float(v) for v in sg.p1)}  {sg.length_mm} mm  "
              f"{sg.strength_sigma} sigma")
    marks = {}
    if a.move:
        ax, mm = a.move.split(":")
        mm = float(mm)
        pen_w = np.array(stt["pen_travel_mm"]) - np.array(stt["window_to_travel_mm"])   # estimate, window mm
        # a turn's estimate went through the PLACEHOLDER window->travel offset (+-5); a hand move's estimate is the
        # last accepted camera reading itself (window mm), so the offset cancels
        unc = max(stt["unc_mm"]) + (0.0 if a.hand else 5.0)

        def start_of(sg):                                   # where this line would have started for the move
            return np.array(sg.p0 if mm > 0 else sg.p1, float)
        # the pen estimate is from BEFORE the turn here only if diff runs right after it; the moved-by amount is known
        before_est = pen_w if a.hand else pen_w - (np.array([mm, 0.0]) if ax == "x" else np.array([0.0, mm]))
        found = LT.find_move_line(d, g, ax, before_est, mm, search_mm=unc + 3)
        cand = [found] if found is not None else []
        if found is not None:
            print(f"  targeted search: {ax} line {tuple(float(v) for v in found.p0)} -> {tuple(float(v) for v in found.p1)}, "
                  f"{found.length_mm} mm, {found.strength_sigma} sigma"
                  + ("   FAR END HIDDEN (frame lip / edge band / glare): a lower bound" if found.end_hidden else ""))
        if not cand:
            print(f"  no {ax} line starting within {unc + 3:.0f} mm of the pen estimate {np.round(before_est, 1)} "
                  f"(glare? retraced an old line? slack?)")
        else:
            sg = cand[0]
            rd = LT.readings_from_move(sg, ax, mm, f"{a.before}->{a.after}")
            chk = LT.add_move_readings(stt["readings"], rd)
            print(f"  move {ax} {mm:+g} mm drew {sg.length_mm} mm; readings: " +
                  ", ".join(f"{r['axis']} = {r['value']:.1f}" for r in rd))
            if chk:
                print(f"  chain check: the {ax} line starts at {chk['line_start']:.1f}, previous {ax} reading "
                      f"{chk['prior']:.1f} -> {chk['diff_mm']} mm {'OK' if chk['ok'] else 'MISMATCH'}")
            start_w = sg.p0 if mm > 0 else sg.p1
            print(f"  visible share of the drawn path in both looks: "
                  f"{LT.visible_fraction(d['valid'], g, start_w, ax, mm):.0%}")
            marks = {f"{r['axis']} reading": ((r["value"], sg.across_mm) if r["axis"] == ax else (sg.across_mm, sg.p1[1]))
                     for r in rd[:1]}
            if a.hand:                                      # the camera now knows where the pen is: carry it forward
                for r in rd:
                    i = 0 if r["axis"] == "x" else 1
                    stt["pen_travel_mm"][i] = r["value"] + stt["window_to_travel_mm"][i]
                    stt["unc_mm"][i] = 2.0
            if a.stop:
                far = (sg.p1 if mm > 0 else sg.p0)[0 if ax == "x" else 1]
                stt.setdefault("stops", {})[a.stop] = {"window_mm": float(far), "hidden": bool(sg.end_hidden),
                                                       "sigma": sg.strength_sigma, "across_mm": sg.across_mm,
                                                       "line": [list(map(float, sg.p0)), list(map(float, sg.p1))],
                                                       "looks": [a.before, a.after]}
                print(f"  stop {a.stop}: window {far:.1f} mm" + ("  (HIDDEN: at or beyond the visible edge)" if sg.end_hidden else ""))
        save_state(s, stt)
    cv2.imwrite(str(s / f"diff_{a.before}_{a.after}.png"), LT.annotate_diff(A, Bk, d, g, marks, f"{a.before} -> {a.after}"))
    print(f"  picture: {(s / f'diff_{a.before}_{a.after}.png').relative_to(ROOT)}")


def stops(a) -> None:
    """The end stops found so far (window mm), the pen's travel range and the window->travel offset."""
    s = session()
    st = load_state(s).get("stops", {})
    if not st:
        raise SystemExit("no stops recorded: diff --stop xmin|xmax|ymin|ymax")
    for k, v in sorted(st.items()):
        print(f"  {k}: window {v['window_mm']:.1f} mm, line at {v['across_mm']:.1f}, {v['sigma']} sigma"
              + ("  HIDDEN (lower bound)" if v["hidden"] else ""))
    out = {"stops_window_mm": st}
    model = B.load_model()
    w, h = LT.ScreenGeom.from_model(model).size_mm
    for ax, lo, hi, nominal in (("x", "xmin", "xmax", 152.6), ("y", "ymin", "ymax", 101.7)):
        if lo in st and hi in st:
            span = st[hi]["window_mm"] - st[lo]["window_mm"]
            hid = st[lo]["hidden"] or st[hi]["hidden"]
            print(f"  travel {ax}: {span:.1f} mm stop to stop{' (at least: a stop is hidden)' if hid else ''}; "
                  f"code uses {nominal:g} (2026-11-29)")
            out[f"travel_{ax}_mm"] = round(span, 2)
        if lo in st:
            print(f"  window -> travel offset {ax}: {-st[lo]['window_mm']:+.1f} mm (code uses "
                  f"{WINDOW_TO_TRAVEL_MM[0 if ax == 'x' else 1]:+.1f})")
            out[f"window_to_travel_{ax}_mm"] = round(-st[lo]["window_mm"], 2)
    reps = [v for k, v in st.items() if k.startswith("xmin_")]
    if "xmin" in st and reps:
        print(f"  repeat left stop: {', '.join(f'{r['window_mm']:.1f}' for r in reps)} vs {st['xmin']['window_mm']:.1f}")
    (s / "stops.json").write_text(json.dumps(out, indent=1))
    print(f"  wrote {(s / 'stops.json').relative_to(ROOT)}  (window: {w:.1f} x {h:.1f} mm)")


def report(a) -> None:
    s = session()
    stt = load_state(s)
    r = LT.accept_cursor(stt["readings"], a.tol)
    for q in stt["readings"]:
        print(f"  {q['axis']} = {q['value']:.2f}  ({q['source']}){'' if q.get('current', True) else '  [before a later move]'}")
    if r["ok"]:
        tx, ty = r["x"] + stt["window_to_travel_mm"][0], r["y"] + stt["window_to_travel_mm"][1]
        print(f"ACCEPTED: cursor at window ({r['x']:.1f}, {r['y']:.1f}) mm (spread {r['x_spread_mm']}, {r['y_spread_mm']}); "
              f"travel ~({tx:.1f}, {ty:.1f}) with the PLACEHOLDER frame offset")
        (s / "cursor.json").write_text(json.dumps({"window_mm": [r["x"], r["y"]], "travel_mm_estimate": [tx, ty],
                                                     "readings": stt["readings"], "t": time.time()}, indent=1))
        stt["pen_travel_mm"], stt["unc_mm"] = [tx, ty], [2.0, 2.0]     # the camera's fix replaces the dead reckoning
        save_state(s, stt)
    else:
        print(f"NOT accepted: {r['why']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--n", type=int, default=6)
    for name in ("sweep", "look"):
        p = sub.add_parser(name)
        p.add_argument("--frames", type=int, default=5)
        p.add_argument("--depth", type=float)
        if name == "look":
            p.add_argument("--view", type=int, required=True)
    p = sub.add_parser("analyse")
    p.add_argument("--depth", type=float)
    p = sub.add_parser("check")
    p.add_argument("--corners", required=True, help='ruler corners, screen mm: "TL=x,y TR=x,y BR=x,y BL=x,y"')
    p.add_argument("--depth", type=float)
    p = sub.add_parser("replay")
    p.add_argument("dir")
    p.add_argument("--depth", type=float)
    p = sub.add_parser("start")
    p.add_argument("--pen-window", required=True, help="pen estimate 'x,y' in window mm")
    p.add_argument("--unc", type=float, default=6.0)
    p = sub.add_parser("snap")
    p.add_argument("--view", type=int, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--frames", type=int, default=5)
    p = sub.add_parser("turn")
    p.add_argument("--axis", choices=["x", "y"], required=True)
    p.add_argument("--mm", type=float, required=True)
    p.add_argument("--max-mm", type=float, default=10.0)
    p.add_argument("--slow-dps", type=float, default=5.0)
    p = sub.add_parser("diff")
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--move", help="axis:mm of the knob move between the two looks, e.g. y:5 (an upper bound with --hand)")
    p.add_argument("--hand", action="store_true", help="the move was made by hand: the pen estimate is from BEFORE it")
    p.add_argument("--stop", choices=["xmin", "xmax", "ymin", "ymax", "xmin_repeat"], help="this line ends at that end stop")
    p.add_argument("--border", type=float, help="mm inside the window edge to ignore (default BORDER_MM)")
    p = sub.add_parser("stops")
    p = sub.add_parser("report")
    p.add_argument("--tol", type=float, default=1.5)
    a = ap.parse_args()
    {"plan": plan, "sweep": sweep, "look": look, "analyse": analyse, "check": check, "replay": replay, "start": start,
     "snap": snap, "turn": turn, "diff": diff_cmd, "report": report, "stops": stops}[a.cmd](a)


if __name__ == "__main__":
    main()
