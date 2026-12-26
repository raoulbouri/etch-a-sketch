"""Cursor-locate tools, stage 3.1 (look): screen geometry, marker-placed straightening, rectangle check, safe routes.
No arm, no camera: a synthetic wrist-camera image of the toy (markers on their plane, a drawn rectangle on the
drawing plane below it) checks the whole chain."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from etch_sim.real import board_model as B
from etch_sim.real import locate_tools as LT
from etch_sim.real import view_plan as V
from etch_sim.real import wrist_camera as W

K = np.array([[1285.0, 0, 640.0], [0, 1290.0, 360.0], [0, 0, 1]])
D = np.zeros(5)
LAYOUT = {0: [-85.0, 62.0, 0.0], 1: [85.0, 62.0, 0.0], 2: [80.0, -62.0, 0.0], 3: [-80.0, -62.0, 0.0]}   # board mm, on the frame
G = LT.ScreenGeom(-60.0, 60.0, -40.0, 40.0, marker_z_m=0.02, depth_mm=12.0, px_per_mm=3.0)
RECT = {"TL": (25.0, 65.0), "TR": (95.0, 65.0), "BR": (95.0, 15.0), "BL": (25.0, 15.0)}       # screen mm
ENV = {"box_min": [0.067, -0.182, 0.039], "box_max": [0.421, 0.329, 0.612], "max_tilt_deg": 38.0,
       "low_zone_z_m": 0.188, "low_zone_max_tilt_deg": 5.0}


def render(cam_in_board: W.Pose, extra_lines=()) -> np.ndarray:
    """1280x720 BGR image: light screen with a dark rectangle at the drawing depth, black ArUco markers on the
    marker plane (z = 0 in the board frame), each plane warped by its own homography."""
    img = np.full((720, 1280, 3), 90, np.uint8)
    w, h = G.size_mm
    frame = np.full((40, 40, 3), (40, 40, 175), np.uint8)       # the red plastic frame around the screen (BGR)
    fw = 30.0
    cfb = cam_in_board.inv()

    def warp(tex, corners_board):                    # tex corners TL, TR, BR, BL -> board points
        uv, _ = cv2.projectPoints(cfb.apply(corners_board), np.zeros(3), np.zeros(3), K, D)
        h, w = tex.shape[:2]
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), uv.reshape(4, 2).astype(np.float32))
        out = cv2.warpPerspective(tex, H, (1280, 720), flags=cv2.INTER_LINEAR)
        m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (1280, 720)) > 0
        img[m] = out[m]

    warp(frame, np.array([[G.x_min / 1000 - fw / 1000, G.y_max / 1000 + fw / 1000, 0], [G.x_max / 1000 + fw / 1000, G.y_max / 1000 + fw / 1000, 0],
                          [G.x_max / 1000 + fw / 1000, G.y_min / 1000 - fw / 1000, 0], [G.x_min / 1000 - fw / 1000, G.y_min / 1000 - fw / 1000, 0]]))
    s = 8                                             # texture px per mm
    screen = np.full((int(h * s), int(w * s), 3), 225, np.uint8)
    pts = [(int(RECT[k][0] * s), int((h - RECT[k][1]) * s)) for k in ("TL", "TR", "BR", "BL")]
    cv2.polylines(screen, [np.array(pts)], True, (120, 120, 120), int(0.8 * s))
    for (x0, y0), (x1, y1) in extra_lines:                    # screen mm
        cv2.line(screen, (int(x0 * s), int((h - y0) * s)), (int(x1 * s), int((h - y1) * s)), (120, 120, 120), int(0.8 * s))
    warp(screen, G.to_board_m(np.array([0, w, w, 0]), np.array([h, h, 0, 0])))
    d = cv2.aruco.getPredefinedDictionary(B.DICTIONARY)
    for i, (x, y, yaw) in LAYOUT.items():
        tex = cv2.cvtColor(cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, i, 120), 0, 0, 0, 0, cv2.BORDER_CONSTANT),
                           cv2.COLOR_GRAY2BGR)
        c = B.flat_pose(x / 1000, y / 1000, 0.0, np.radians(yaw)).apply(B.LOCAL)    # TL, TR, BR, BL (marker y up)
        quiet = cv2.copyMakeBorder(tex, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        k = 30 / 120 * B.MARKER_M
        cq = B.flat_pose(x / 1000, y / 1000, 0.0, np.radians(yaw)).apply(
            np.array([[-B._H - k, B._H + k, 0], [B._H + k, B._H + k, 0], [B._H + k, -B._H - k, 0], [-B._H - k, -B._H - k, 0]]))
        warp(quiet, cq)
        warp(tex, c)
    noise = np.random.default_rng(int(abs(cam_in_board.t).sum() * 1e4)).normal(0, 2.0, img.shape)   # sensor noise
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def oblique_camera(tilt_deg=25.0, az_deg=200.0, dist=0.38) -> W.Pose:
    aim = G.to_board_m(np.array(G.size_mm[0] / 2), np.array(G.size_mm[1] / 2))
    d = np.array([np.sin(np.radians(tilt_deg)) * np.cos(np.radians(az_deg)),
                  np.sin(np.radians(tilt_deg)) * np.sin(np.radians(az_deg)), np.cos(np.radians(tilt_deg))])
    pos = aim + dist * d
    return W.Pose(V.look_at(pos, aim, 0.0), pos)


def test_screen_mm_pixel_round_trip():
    x, y = np.array([0.0, 12.3, 120.0]), np.array([0.0, 40.0, 79.9])
    c, r = G.mm_to_px(x, y)
    x2, y2 = G.px_to_mm(c, r)
    assert np.allclose(x, x2) and np.allclose(y, y2)
    assert np.allclose(G.to_board_m(np.array(0.0), np.array(0.0)), [-0.06, -0.04, -0.012])


def test_markers_place_the_camera_and_the_rectangle_comes_back():
    for tilt, az in ((0.0, 0.0), (25.0, 200.0), (30.0, 330.0)):
        cam = oblique_camera(tilt, az)
        img = render(cam)
        cib, info = LT.camera_in_board(img, LAYOUT, K, D)
        assert cib is not None and len(info["markers"]) >= 3 and info["pnp_rms_px"] < 1.0   # real views see 3-4
        assert np.linalg.norm(cib.t - cam.t) < 0.003
        board = W.Pose(Rotation.identity(), np.zeros(3))                 # unused when the markers place the camera
        rect, inview = LT.rectify(img, {}, board, G, K, D, None, cib)
        assert inview.mean() > 0.95
        lk = LT.Look(rect, inview, np.zeros_like(inview), *_lines(rect), metrics={})
        found = LT.rectangle_corners(lk.response * lk.lines, G)
        assert found is not None
        for k, (x, y) in RECT.items():
            assert np.hypot(found[k][0] - x, found[k][1] - y) < 0.3, (tilt, az, k, found[k])


def _lines(rect):
    from etch_sim import sketch_extract as SX
    ex = SX.extract(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB), None, SX.ExtractParams(px_per_mm=G.px_per_mm))
    return ex.mask, ex.response


def test_wrong_depth_shifts_the_drawing_with_the_view():
    """Straightened on the marker plane instead of the drawing plane, an oblique view moves the drawing (parallax):
    why the drawing depth must be right, and why two views from different sides can fit it."""
    img = render(oblique_camera(30.0, 200.0))
    cib, _ = LT.camera_in_board(img, LAYOUT, K, D)
    g0 = LT.ScreenGeom(**{**G.__dict__, "depth_mm": 0.0})
    rect, inview = LT.rectify(img, {}, None, g0, K, D, None, cib)
    mask, resp = _lines(rect)
    found = LT.rectangle_corners(resp * mask, g0)
    shift = np.hypot(found["TL"][0] - RECT["TL"][0], found["TL"][1] - RECT["TL"][1])
    assert shift > 4.0                                                   # 12 mm * tan(30 deg) ~ 7 mm


def test_route_keeps_tilted_moves_out_of_the_low_zone():
    view = W.Pose(V.look_at(np.array([0.22, 0.05, 0.40]), np.array([0.33, 0.12, 0.0]), 0.0), np.array([0.22, 0.05, 0.40]))
    tool_view = V.tool_from_camera(view)
    knob = W.Pose(Rotation.from_euler("xyz", [180.0, 0.0, 117.0], degrees=True), np.array([0.1955, 0.1965, 0.0538]))
    assert V.tilt_deg(tool_view) > 10
    for a, b in ((knob, tool_view), (tool_view, knob)):
        steps = [a] + LT.route(a, b, ENV)
        assert np.allclose(steps[-1].t, b.t)
        for p, q in zip(steps, steps[1:]):
            low = min(p.t[2], q.t[2]) <= ENV["low_zone_z_m"]
            if low:                                                     # the server's rule: upright at both ends
                assert V.tilt_deg(p) <= 5.0 and V.tilt_deg(q) <= 5.0
            assert np.linalg.norm(q.t - p.t) <= 0.22 + 1e-9


def test_planned_views_are_above_the_line_and_see_the_screen():
    board = B.flat_pose(0.33, 0.12, 0.02, np.radians(-60.0))
    g = LT.ScreenGeom(-75.2, 77.3, -51.9, 51.4, 0.02)
    start = W.Pose(Rotation.from_euler("xyz", [180.0, 0.0, 57.0], degrees=True), np.array([0.244, 0.017, 0.224]))
    views = LT.plan_screen_views(board, g, ENV, K, start, n=6)
    assert len(views) >= 3
    for v in views:
        assert LT.zone_ok(v.tool, ENV) and v.tool.t[2] > ENV["low_zone_z_m"]
        pc = v.cam.inv().apply(LT.screen_points(board, g))
        uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)
        assert (pc[:, 2] > 0).all() and (uv[:, 0, 0] > 0).all() and (uv[:, 0, 0] < 1280).all()
    assert max(V.tilt_deg(v.tool) for v in views) > 10                  # oblique views are on offer (glare)


def _look(img):
    cib, _ = LT.camera_in_board(img, LAYOUT, K, D)
    rect, inview = LT.rectify(img, {}, None, G, K, D, None, cib)
    mask, resp = _lines(rect)
    return LT.Look(rect, inview, np.zeros_like(inview), mask, resp, metrics={})


def test_diff_finds_the_new_line_across_views_and_gives_two_readings():
    """Before: the rectangle, seen from one side. After: a 5 mm move up from its top-left corner, seen from another.
    Both are straightened into the screen frame by their own markers, so the views need not match."""
    before = _look(render(oblique_camera(25.0, 200.0)))
    up = ((25.0, 65.0), (25.0, 70.0))
    after = _look(render(oblique_camera(30.0, 330.0), [up]))
    d = LT.diff(before, after, G)
    ys = [s for s in d["segments"] if s.axis == "y"]
    assert ys, d["segments"]
    s = ys[0]
    assert abs(s.across_mm - 25.0) < 0.5 and abs(s.p1[1] - 70.0) < 0.8 and 3.5 < s.length_mm < 6.0
    rd = LT.readings_from_move(s, "y", 5.0, "b0->a1")
    assert {r["axis"] for r in rd} == {"x", "y"}
    assert not [x for x in d["segments"] if x.length_mm > 3 and x is not s]      # the old rectangle is not "new"


def test_accept_cursor_needs_two_sources_per_axis():
    r = [{"axis": "y", "value": 70.1, "source": "a"}, {"axis": "x", "value": 25.2, "source": "a"},
         {"axis": "x", "value": 24.6, "source": "b"}]
    out = LT.accept_cursor(r)
    assert not out["ok"] and out["x"] == 24.9 and out["y"] is None and "y: 1 reading" in out["why"]
    out = LT.accept_cursor(r + [{"axis": "y", "value": 69.4, "source": "b"}])
    assert out["ok"] and abs(out["y"] - 69.75) < 1e-6
    far = LT.accept_cursor(r + [{"axis": "y", "value": 66.0, "source": "b"}])
    assert not far["ok"]                                                         # 4 mm apart: not accepted


def test_a_move_retires_the_old_readings_of_its_axis_and_chains():
    """y move then x move (stage 3.2, 2026-11-29): the y line's x (where the cursor WAS) is retired by the x move;
    the x line's start must match it, and then its end alone fixes x."""
    rs = []
    y_line = LT.Segment("y", (45.6, 94.0), (45.6, 99.1), 5.1, 14.0, 45.6)
    LT.add_move_readings(rs, LT.readings_from_move(y_line, "y", 5.0, "b0->a1"))
    x_line = LT.Segment("x", (41.6, 99.5), (45.9, 99.5), 4.3, 17.0, 99.5)
    chk = LT.add_move_readings(rs, LT.readings_from_move(x_line, "x", -5.0, "a1->a2"))
    assert chk["ok"] and abs(chk["diff_mm"] - 0.3) < 1e-6
    out = LT.accept_cursor(rs)
    assert out["ok"] and out["x"] == 41.6 and out["x_by"] == "chain" and abs(out["y"] - 99.3) < 1e-6
    bad = []
    LT.add_move_readings(bad, LT.readings_from_move(y_line, "y", 5.0, "b0->a1"))
    far = LT.Segment("x", (35.0, 99.5), (40.0, 99.5), 5.0, 17.0, 99.5)          # starts 5.6 mm from where x was
    assert not LT.add_move_readings(bad, LT.readings_from_move(far, "x", -5.0, "a1->a2"))["ok"]
    assert not LT.accept_cursor(bad)["ok"]


def test_stop_line_end_is_measured_or_flagged_hidden_at_the_edge():
    """End-stop mapping by hand: a long move of unknown length (an upper bound, -60 mm). A line that stops on the
    screen gives the stop; a line that runs into the frame only gives a lower bound (end_hidden)."""
    before = _look(render(oblique_camera(25.0, 200.0)))
    start = (25.0, 72.0)
    for end_x, hidden in ((12.0, False), (-3.0, True)):                    # -3: past the window's left edge (x = 0)
        after = _look(render(oblique_camera(30.0, 330.0), [(start, (end_x, start[1]))]))
        d = LT.diff(before, after, G, border_mm=1.5)
        s = LT.find_move_line(d, G, "x", start, -60.0, search_mm=5.0)
        assert s is not None and abs(s.across_mm - 72.0) < 0.5
        assert s.end_hidden == hidden, (end_x, s)
        if not hidden:
            assert abs(s.p0[0] - end_x) < 1.0                              # the stop, within the line's round cap
        else:
            assert s.p0[0] < 4.0                                           # runs to the edge band


def test_move_line_is_followed_past_a_crossing():
    """2026-11-29: stop lines that crossed an older line read 2-7 mm short (the line response collapses for ~1 mm at a
    crossing). The targeted search bridges such a gap and follows the line to its real end."""
    old = ((5.0, 20.0), (60.0, 20.0))                                    # an older horizontal line
    before = _look(render(oblique_camera(25.0, 200.0), [old]))
    new = ((30.0, 8.0), (30.0, 35.0))                                     # a move up that crosses it at y = 20
    after = _look(render(oblique_camera(30.0, 330.0), [old, new]))
    d = LT.diff(before, after, G, border_mm=1.5)
    s = LT.find_move_line(d, G, "y", (30.0, 8.0), 60.0, search_mm=5.0)
    assert s is not None and abs(s.across_mm - 30.0) < 0.5
    assert abs(s.p1[1] - 35.0) < 1.0, s                                    # past the crossing, to the real end
