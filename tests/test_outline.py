"""Photo pipeline (etch_sim.outline): snapped outline, straight lines, mode choice, budget, tolerance cap.

Synthetic masks and images only, so these run without SAM 3, a GPU or network access.
"""
import cv2
import numpy as np
import pytest

from etch_sim.outline import (draw_segments, has_subject, mask_stats, outline_from_mask, plan_photo, snap_polygon,
                              straight_segments)
from etch_sim.planner import PlanParams, plan_for_budget

H, W = 300, 450


def rect_mask(y0, y1, x0, x1, shape=(H, W)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_snap_polygon_makes_a_tilted_quad_rectangular():
    P = np.array([[100, 50], [300, 55], [297, 200], [102, 196]], float)      # edges 1-2 deg off the axes
    Q = snap_polygon(P)
    for a, b in zip(Q, np.roll(Q, -1, axis=0)):
        assert a[0] == pytest.approx(b[0]) or a[1] == pytest.approx(b[1])    # every edge exactly H or V


def test_snap_polygon_keeps_a_real_diagonal():
    P = np.array([[0, 0], [100, 0], [100, 100]], float)                      # the hypotenuse is 45 deg
    Q = snap_polygon(P)
    diag = [(a, b) for a, b in zip(Q, np.roll(Q, -1, axis=0)) if a[0] != b[0] and a[1] != b[1]]
    assert len(diag) == 1


def test_outline_of_a_rectangle_is_one_axis_aligned_loop():
    lines = outline_from_mask(rect_mask(60, 240, 80, 330))
    ys, xs = np.nonzero(lines)
    on_edge = np.isin(ys, [60, 239]) | np.isin(xs, [80, 329])
    assert on_edge.all()
    assert abs(int(lines.sum()) - 2 * (250 + 180)) <= 8


def test_outline_drops_lines_on_the_photo_border():
    lines = outline_from_mask(rect_mask(0, H, 0, 200))                      # subject cut off on 3 sides
    assert not lines[:2].any() and not lines[-2:].any() and not lines[:, :2].any()
    assert lines[:, 197:201].any()                                         # its own edge is kept


def test_outline_ignores_specks():
    m = np.zeros((H, W), bool)
    m[10:14, 10:14] = True                                                 # 16 px, far below 2 % of the photo
    assert not outline_from_mask(m).any()


@pytest.mark.parametrize("mask, subject", [
    (rect_mask(100, 200, 150, 300), True),                                 # small subject
    (rect_mask(60, H, 120, W), True),                                      # big, cut off at bottom and right
    (rect_mask(5, H - 5, 5, W - 5), False),                                # close-up: outline is the frame
    (np.zeros((H, W), bool), False),                                       # nothing found
    (None, False),                                                         # no mask
])
def test_has_subject(mask, subject):
    assert has_subject(mask) is subject


def test_mask_stats_border_share():
    assert mask_stats(rect_mask(100, 200, 150, 300))["border_share"] == 0.0
    assert mask_stats(rect_mask(5, H - 5, 5, W - 5))["border_share"] == 1.0


def grid_image(dashed=True):
    img = np.full((H, W, 3), 255, np.uint8)
    for y in (60, 150, 240):                                               # three horizontal lines
        for x in range(40, 410, 40 if dashed else 400):
            cv2.line(img, (x, y), (min(x + (30 if dashed else 370), 410), y), (0, 0, 0), 3)
    for x in (40, 225, 410):                                               # three vertical lines
        cv2.line(img, (x, 60), (x, 240), (0, 0, 0), 3)
    return img


def test_straight_segments_merge_dashes_into_full_lines():
    segs = straight_segments(grid_image(dashed=True))
    for x1, y1, x2, y2 in segs:
        assert x1 == x2 or y1 == y2                                        # axis-aligned
    horiz = [s for s in segs if s[1] == s[3]]
    assert 3 <= len(horiz) <= 6                                            # not ~30 dashes
    assert max(s[2] - s[0] for s in horiz) >= 0.9 * 370                    # a dash run became one long line
    lengths = [abs(s[2] - s[0]) + abs(s[3] - s[1]) for s in segs]
    assert lengths == sorted(lengths, reverse=True)                        # longest first


def test_straight_segments_close_corners():
    segs = straight_segments(grid_image(dashed=False))
    lines = draw_segments(segs, (H, W))
    from scipy import ndimage
    assert ndimage.label(lines, np.ones((3, 3)))[1] == 1                   # the grid is one connected piece


def test_plan_for_budget_max_tol_caps_coarsening():
    img = np.full((200, 300), 255, np.uint8)
    cv2.circle(img, (150, 100), 80, 0, 3)
    capped = plan_for_budget(img, 1.0, PlanParams(), max_tol_mm=3.0)      # impossible budget
    assert capped.stats["tol_mm"] <= 3.0
    uncapped = plan_for_budget(img, 1.0, PlanParams())                     # old behaviour: coarsest in the list
    assert uncapped.stats["tol_mm"] == 15.0


def test_plan_photo_auto_modes():
    img = grid_image(dashed=False)
    _, info = plan_photo(img, None, 1500, pen_mm=(20, 20))
    assert info["mode"] == "lines" and not info["outline"]
    _, info = plan_photo(img, rect_mask(40, 260, 20, 430), 1500, pen_mm=(20, 20))
    assert info["mode"] == "both" and info["outline"]
    _, info = plan_photo(img, rect_mask(2, H - 2, 2, W - 2), 1500, pen_mm=(20, 20))
    assert info["mode"] == "lines"                                         # close-up mask -> lines


def test_plan_photo_draws_less_instead_of_coarser():
    img = grid_image(dashed=False)
    full, info_full = plan_photo(img, None, 1500, pen_mm=(20, 20))
    small, info_small = plan_photo(img, None, 0.6 * full.stats["est_time_s"], pen_mm=(20, 20))
    assert info_small["fits"] and small.stats["tol_mm"] <= 3.0
    assert info_small["lines_used"] < info_full["lines_used"]


def test_plan_photo_rejects_a_mask_of_the_wrong_size():
    with pytest.raises(ValueError):
        plan_photo(grid_image(), np.zeros((10, 10), bool))
