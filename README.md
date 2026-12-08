# Etch-a-Sketch robot artist

A Kinova Gen3 arm (6-DoF, Robotiq 2F-85 gripper) draws on a classic Etch A Sketch by turning its knobs one at a
time, watched by a scene camera (Intel RealSense D435) and the arm's wrist camera. An LLM agent will plan the
drawings and correct them from what the camera sees.

This repository holds the simulation and the code that runs unchanged on the real arm. Everything is written
against one skill interface (`src/etch_sim/interface.py`) with three backends:

| Backend | Status | Use |
|---|---|---|
| Toy kernel (`kernel.py`, `kernel_backend.py`) | done | planner and agent tests in milliseconds, with fault injection |
| MuJoCo (`src/etch_sim/mj/`) | done, except erase | grasping, reach, cameras, timing |
| Real arm (`src/etch_sim/real/`) | base test passed on the blue arm (2026-11-22): both knobs grasped and turned, 30 mm square drawn open loop | hardware |

## Simulation

The arm grasps a knob, turns it, releases, switches to the other knob, and the scene camera measures the line:

![Simulated arm drawing a spiral](media/sim_spiral.gif)

## Sketch extraction from the real camera

The scene camera sees a faint grey line on a reflective grey screen. `sketch_extract.py` finds it through glare
and uneven light. Panels: front-on screen, lighting flattened, line strength, detected line (red):

![Sketch extraction on a real capture](media/sketch_extraction.png)

How it works: rectify the screen from its four corners, take the median of a 10-frame burst, keep only pixels
darker than the screen on *both* sides of a short line segment (so glare edges do not count), divide by local
brightness, mark saturated glare as unknown, then threshold with hysteresis and drop short, weak pieces.
Thresholds are tuned on two hand-drawn captures so far.

## Install

```bash
uv sync
uv run pytest -q
```

Python 3.12, dependencies in `pyproject.toml`. MuJoCo renders offscreen; no GPU needed.

## Run

Simulation (writes to `out/`, which git ignores):

```bash
uv run python scripts/s0_demo.py      # toy kernel: calibrate, erase, draw
uv run python scripts/s1_demo.py      # MuJoCo scene: cameras, markers, live screen
uv run python scripts/s2_demo.py      # arm turns the knobs, camera calibration, open-loop square (~30 s)
uv run python scripts/s3_demo.py      # image -> route planner, drawn on the toy kernel; --image my.png --budget 600
uv run python scripts/make_video.py   # video of the arm drawing; --shape square|staircase|spiral (~90 s)
uv run python scripts/fit_hand_measurements.py hardware/x_sweep.csv   # fit mm/deg and backlash from hand data
```

Real scene camera (Intel RealSense D435; read-only, no arm). Captures and results go to `test_images/`,
which git ignores. **Use a Linux laptop for the camera.** On macOS librealsense can only open the D435 after
killing macOS's camera services (with `sudo`), and that froze the whole Mac three times; `rs_capture.sh`
therefore refuses to run on macOS. Everything else (sim, tests, `--replay`) runs on any OS.

One-time setup on the Linux laptop:

```bash
git clone -b dev https://github.com/raoulbouri/etch-a-sketch.git && cd etch-a-sketch
uv sync --group realsense                 # adds pyrealsense2 (Linux wheels, Python 3.12)
uv run pytest -q                          # everything should pass
```

MuJoCo renders offscreen; on a Linux machine without a display, set `MUJOCO_GL=egl` (or `osmesa`) for the sim tests.

If the camera is not found or access is denied, install Intel's udev rules
([99-realsense-libusb.rules](https://github.com/IntelRealSense/librealsense/blob/master/config/99-realsense-libusb.rules)
into `/etc/udev/rules.d/`, then `sudo udevadm control --reload-rules && sudo udevadm trigger`) and replug.

Camera commands:

```bash
sh scripts/rs_capture.sh grab                    # one-off: 10 colour frames -> test_images/rs/<time>/
uv run python scripts/analyze_sketch.py --pick   # newest capture: click the 4 screen corners (once per camera position)
uv run python scripts/analyze_sketch.py          # newest capture -> test_images/analysis/<capture>_rgb/panel.png
sh scripts/rs_capture.sh serve                   # camera server for a session: own terminal, leave running
sh scripts/rs_capture.sh --all                   # colour + aligned depth + infrared (not yet run on the camera)
```

Click the corners as seen from the knob side: bottom-left (nearest the left knob), bottom-right, top-right,
top-left. That order fixes the toy's orientation whichever way the camera sees it.

### Knob calibration by hand (mm per degree, backlash, knob directions)

Needs only a tape mark on each knob, so full turns can be counted. You turn rows of full turns, reversing
each row, with one turn of the other knob between rows; after every turn the camera takes a burst and the
new piece of line is measured.

1. Mount the D435 on its tripod looking at the screen. Do one `grab` and `analyze_sketch.py --pick` (above).
2. Terminal 1: `sh scripts/rs_capture.sh serve`, wait for `camera streaming`, leave it running.
3. Erase the screen. Put the pen about 1.5 cm in from the bottom-left corner (seen from the knob side).
4. Terminal 2: `uv run python scripts/hand_calibrate.py x --save`. It prints each turn; make it, press Enter.
5. Erase, back to the bottom-left start, then `uv run python scripts/hand_calibrate.py y --save`.
6. Ctrl-C the server. Results: `hardware/phase0_measurements.yaml`, and each session's captures and
   `fit.json` in `test_images/calib/<session>/` (re-measure later with `--replay <session>`).

Turn order. Left knob (`x`), 11 turns: left cw x3, right cw x1, left ccw x3, right cw x1, left cw x3.
Right knob (`y`), 11 turns: right cw x2, left cw, right ccw x2, left cw, right cw x2, left cw, right ccw x2.
("cw" = clockwise looking down at the knob; one turn = tape mark back to its start.)
The plan assumes clockwise moves the pen right (left knob) and up (right knob), true on Raoul's toy; for a
knob that goes the other way add `--flip x` or `--flip y`. If the first turn barely moves the pen, the script
says so: press `q`, erase, fix the start or the flip, rerun.

During each capture keep hands and shadows off the screen and do not bump the toy or tripod.
Expected accuracy (from simulated camera sessions): mm per degree to about 1%; backlash to about 5-8 deg,
because a hand turn rarely ends exactly on the mark. Precise backlash will come from the arm later.

### Real arm

All motion goes through the motion server in the aims-kinova repo (branch `etch-bounded-routine`), inside a
motion envelope that a person approves when starting it. A refused or failed motion raises `ArmRefused` and ends the
routine; nothing retries. Restart the server to start a new routine.

Setup used for the blue arm (192.168.2.9, laptop on Ethernet at 192.168.2.20/24):
- The server ran natively on Windows (Python 3.10 venv in aims-kinova; see MEMORY.md for the install), with the
  envelope `hardware/envelopes/etch_draw_blue_20261122.json` (box from `scripts/knob_poses.py`, valid only while the toy stays taped where it is).
- aims-kinova needs one fix, waiting for Raoul's review (PR from the fork HBMatic/aims-kinova, branch
  `harish/rotate-fixes`): `rotate` uses a duration constraint (the arm refuses the speed constraint). The same branch
  has the gripper send a Stop after stalling, a precaution not shown to be needed.
- One controller at a time: close the Web App's admittance panel and leave the Xbox pad alone; scripts refuse to start
  unless the arm reports `ARMSTATE_SERVOING_READY`.

Knob poses: taught with `scripts/teach_pose.py`, or computed from two readings taken with the gripper closed on each
knob in Cartesian admittance: `uv run python scripts/knob_poses.py x.json y.json [--write]` -> `hardware/taught_poses.json`
(approach and grasp poses, gripper positions, knob direction signs, knob speed).

Commands (from this folder, server running in another window):

```bash
uv run python scripts/knob_dry_run.py x:30 --pause     # grasp, turn, release one knob; + = clockwise from above
uv run python scripts/draw_shapes.py square --size 30 --start 14,14 --plan    # knob degrees and time, no arm
uv run python scripts/draw_shapes.py square --size 30 --start 14,14 --pause   # draw; Enter before each line
```

`--start` is the pen's position in mm from the screen's left and bottom edges (by eye); shapes that would come within
5 mm of an end stop are refused, because driving into a stop can snap the string. Shapes: square, rectangle, triangle
(staircase), circle (staircase through a circle), and `picture --image house|circle|heart|pieces|file.png --budget 600`
for a route from the S3 planner. Each run's log goes to `hardware/draw_runs/`.

Base test, 2026-11-22: the pen was moved off the bottom-left corner (`knob_dry_run.py x:170 y:160`), then a 30 mm
square was drawn open loop. It closes, and the sides measure about 27-30 mm from this angled photo (the toy is turned
sideways: screen right is down in the photo):

![30 mm square drawn by the arm](hardware/draw_runs/20261122_square30.jpg)

Measured on the arm: the wrist turns the knobs at up to 15 deg/s (30 deg in 1 s is refused), a knob switch (release and
grasp) takes about 10 s, 180 deg of knob moved the pen about 15-16 mm on both axes (as the hand calibration predicts).

Not yet run on the arm: triangle, circle, planner pictures, erase, and any camera feedback. Size errors are by eye so
far; a square-on photo or a D435 frame is needed for a real number.

### Find the board and its knobs with the wrist camera (green arm)

After the toy is moved or shaken, the arm finds it again with its wrist camera and computes both knob grasps, with
no hand-guiding. The toy carries 4 ArUco markers (DICT_4X4_50, ids 0 top-left, 1 top-right, 2 bottom-right, 3
bottom-left seen from the knob side; print `hardware/aruco_markers_30mm_*.pdf` at 100 %). It lies flat on the table,
so only its x, y and rotation change; knob grasps are stored relative to the markers and follow them.

| When | Command | What it does |
|---|---|---|
| once per arm | `scripts/wrist_calib.py plan / run / solve --save` | wrist camera lens + mount from a ChArUco chart on the table -> `hardware/wrist_camera_calib.json` |
| once per toy | `scripts/teach_knobs.py knob x`, `knob y`, `plan`, `run`, `solve --save` | you close the gripper on each knob by hand (read-only), 5 wrist views -> `hardware/board_model.json` |
| once per session | `scripts/relocate.py workspace` | survey poses + one envelope for where the board may sit -> `hardware/envelopes/relocate_workspace_*.json` |
| after every shake | `scripts/relocate.py auto` | look; if not all 4 markers are seen, survey poses; 5 views; board pose; both knob grasp + approach poses |
| optional | `scripts/relocate.py taught x` / `compare` / `learn` | record a hand-corrected grasp, compare with the prediction, add it to the model (averaged per knob) |

`plan`, `workspace` and `solve` move nothing. `run` and `auto` move the arm only through the motion server, started
with the envelope the planner wrote, which a person approves. Views keep the tool within 0.25 m of the base axis.

Results on 2026-11-24 (green arm): after the toy moved 8.4 cm / 7 deg, both predicted grasps matched hand grasps to
0.0 mm sideways (heights within the 4 mm spread of hand grasps). After a 5 cm / 33 deg move with one marker in view,
`auto` found the board through the survey poses (96 s), and the arm drove to each predicted knob and gripped it
(gripper stalled at 0.630, as on taught grasps). The wrist calibration is provisional (4.4 px): see MEMORY.md.

### Draw after a re-locate, without snapping the string

When the stylus reaches the edge of the screen the knob can still turn, but it winds the drive string against the
stop; a few more turns can snap it. Layers, from first to last line of defence:

| Layer | Where | Status |
|---|---|---|
| End-stop guard: pen position + growing uncertainty per axis; refuses any move that could end within 5 mm (+ uncertainty) of an edge, the whole drawing checked before anything moves; after a torque stop only backing off | `endstop.py`, `draw_shapes.py` | built, tested on the toy kernel |
| Slow near edges: within 15 mm of an edge the knob turns in 15 deg steps at 5 deg/s | `endstop.GuardedDrawer`, `RealBackend.speed_dps_override` | built, tested on the toy kernel |
| Light grip: close to 0.610 (stops at 0.606) instead of squeezing to 1.0, so the fingers can slip first | `gripper.light` in `taught_poses.json` | turns both knobs (2026-11-24); slip point not found yet |
| Torque backstop: joint 6 stopped above 0.7 Nm | aims-kinova `rotate-torque-guard`, envelope `max_joint_torque_nm` | built; never tripped on the arm, trip untested |
| Pen measured by the D435 | plan below | not built |

The torque on joint 6 is mostly its own friction (+-0.2 Nm, the same with or without a knob), so the backstop only
trips at roughly 100 N of string tension: it is a last resort. What protects the string is the guard, and the guard
is only as good as its pen position. Open loop it starts from a by-eye `--start` (+-5 mm) and grows ~2 % of every mm
drawn, so it refuses large drawings: a centre-out spiral 60 mm wide is allowed, 84 mm is refused.

**Using the D435 to protect the board and to locate the stylus** (planned): the D435 runs on a Linux laptop (rule 15)
with `sh scripts/rs_capture.sh serve`; on the Mac `ssh -N -L 8766:127.0.0.1:8766 <user>@<laptop>` makes it reachable
at localhost:8766 for `real/camera.py` (Harish's PR #1). Screen corners are clicked once per tripod position. After
each line the drawer grabs a burst; `run_tracker` places the stylus at the tip of the new line (0.2-0.8 mm rms on real
D435 frames, hand calibration 2026-11-22) and the guard is re-anchored to +-1.5 mm, so the whole screen becomes usable.
A line that did not grow as the knob turn predicts means the fingers slipped or the stylus is at a stop: the drawer
then stops like after a torque stop. The wrist camera cannot do this: it saturates on the screen (35-94 % of pixels).

Drawing commands (motion server running with `hardware/envelopes/etch_draw_workspace_10.json`):

```bash
uv run python scripts/relocate.py auto                       # board + hardware/knob_poses_live.json
uv run python scripts/draw_shapes.py spiral --size 60 --steps 6 --start 76,52 --poses hardware/knob_poses_live.json --plan
uv run python scripts/draw_shapes.py spiral --size 60 --steps 6 --start 76,52 --poses hardware/knob_poses_live.json
```

`spiral` is the centre-out rectangular spiral (`draw.spiral_out`): 6 loops, 60 x 45 mm, 24 lines. Each grasp closes
fully first (a stall at ~0.63 means the knob is there, a full close means it is not) and then eases to the light grip;
any failed grasp or turn stops the drawing. Re-locate after every erase or bump: shaking moves the toy.

### Demo: re-locate and draw in one command

```bash
uv run python scripts/demo.py spiral --size 60 --steps 6 --start 86,52 --dry-run   # checks only, no motion
uv run python scripts/demo.py spiral --size 60 --steps 6 --start 86,52             # the demo
```

Run it in an interactive terminal on the Mac, with the arm parked inside the re-locate envelope (where the demo also
ends) and the Xbox pad unplugged. It starts the motion server twice and **you type `yes` to each envelope**:
`relocate_workspace_10` (look, survey if needed, 5 views, knob poses), then a handover pose above the left knob at
z 0.20 m that lies inside both envelopes, then `etch_draw_workspace_10` with knobs at 30 deg/s
(`KINOVA_ROTATE_MAX_DPS`, green arm) for `draw_shapes.py`, then park at z 0.20 m. `--start` is the pen's position by
eye; shaking does not move it. Green arm, 2026-11-24: a 60 mm spiral after a 4 cm / 13 deg shake drew all 24 lines in
10.5 min (306 commands, no refusals, peak joint-6 torque 0.64 Nm against the 0.70 Nm backstop).

### Find the cursor with the wrist camera (green arm)

The wrist camera finds where the pen is. It photographs the screen, the knobs make short lines, and the camera measures
them. All motion goes through the aims-kinova motion server with `hardware/envelopes/cursor_locate_10.json` (tilted
camera views only above z 0.188 m; grasps and turns upright below it). That needs aims-kinova with `low_zone_z_m`
([raoulbouri/aims-kinova#5](https://github.com/raoulbouri/aims-kinova/pull/5), merged into `etch-bounded-routine`). Re-locate the board first
(`relocate.py auto`). Only `sweep`, `look`, `snap` and `turn` move the arm.

```bash
uv run python scripts/locate.py plan                                  # screen views for the last re-locate (no motion)
uv run python scripts/locate.py start --pen-window 45,96 --unc 6      # new session: pen estimate in window mm
uv run python scripts/locate.py snap --view 3 --tag b0                # look (pick the view with least glare)
uv run python scripts/locate.py turn --axis y --mm 5                  # guarded knob move, safe route there and back
uv run python scripts/locate.py snap --view 3 --tag a1
uv run python scripts/locate.py diff --before b0 --after a1 --move y:5   # the new line -> cursor readings
# then the same for the other knob: turn --axis x --mm -5, snap --tag a2, diff --before a1 --after a2 --move x:-5
uv run python scripts/locate.py report                                # accepted: two readings per axis within 1.5 mm
```

- **Two screen frames.** The camera reports the visible window (`board_model.json` `screen_in_board_mm`,
  159.8 x 113.3 mm, at the drawing plane 10 mm below the markers). The end-stop guard and the planner use the pen's
  travel (152.6 x 101.7 mm from stop to stop). travel = window + (-5.1, -3.8) mm (measured end stops, 2026-11-29).
- **Results so far (2026-11-29):**
  - The `look` pipeline puts a drawn rectangle's size within 1.2 mm of a ruler.
  - Two 5 mm moves fixed the cursor with readings agreeing to 0.3-0.4 mm. A cm-scale ruler differed by 1.6-1.7 mm:
    re-check with a mm ruler.
  - Glare is lowest from about 30 deg tilt on the near side.
- **Arm notes:**
  - The arm reads `SERVOING_MANUALLY_CONTROLLED` for a moment after commands; `snap` waits for READY through the
    server. A `kinova` CLI call sets that state again.
  - Keep views at least 0.20 m from the base axis: an arm abort happened at 0.195 m.
- **Diff rules:**
  - Line positions are more reliable than line ends. An end at a stop, or where the line crosses an older line,
    reads short. The diff bridges gaps of up to 1.5 mm.

## Photos: segmentation

Any photo can be drawn: a segmentation model finds the subject, its outline is made rectilinear (the toy draws only
horizontal and vertical lines), straight edges on the subject are added longest first, and the S3 planner turns the
result into one knob route. Andrew's branch `andrew/segment`, 2026-12-07.

| Step | Where | What |
|---|---|---|
| segment | `scripts/segment.py` (own Python env) | SAM 3 with a text prompt ("building", "box"), or ISNet (no prompt) -> `out/segment/<photo>_mask.png` + `_seg.json` |
| outline | `outline.outline_from_mask` | smooth the mask, keep large parts, trace, snap near-H/V edges onto the axes, drop lines on the photo border |
| lines | `outline.straight_segments` | Canny + Hough, near-H/V only, snapped; broken pieces and both edges of a stroke merged; corners closed |
| choose | `outline.plan_photo` | `auto`: outline + straight lines on the subject when the mask has one, else the photo's straight lines |
| plan | `planner.plan_for_budget(max_tol_mm=3)` | as many lines as fit the budget; never coarser than 3 mm (past that a picture turns into boxes) |

A mask is a subject (not a close-up) when it covers at most 85 % of the photo and at most 60 % of its outline lies
along the photo's frame (SAM 3: building.jpg 65 % coverage, 45 % on the frame -> subject; box.png 94 %, 90 % -> close-up).

SAM 3 setup, Linux with an NVIDIA GPU (RTX 5070 Laptop, 8 GB: 3.3 GB loaded, peak 3.9 GB, ~0.3 s per image after a
24 s load). Kept out of etch-sim's `uv.lock`: CUDA PyTorch from its own index and a 3.5 GB checkpoint would break
`uv sync` on macOS. Request access to `facebook/sam3` on Hugging Face first (a fine-grained token needs "read access
to public gated repos").

```bash
unset PYTHONPATH                                   # ROS Humble's Python 3.10 path breaks pytest and mixes packages
mkdir -p ~/sam3-test && cd ~/sam3-test && uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # Blackwell needs CUDA 12.8+
git clone https://github.com/facebookresearch/sam3.git sam3-repo                     # not "sam3": it would shadow the package
uv pip install -e ./sam3-repo huggingface_hub einops timm ftfy regex iopath psutil pycocotools
hf auth login && deactivate
```

Run (from this folder; inference runs under bfloat16 autocast, which SAM 3 needs):

```bash
~/sam3-test/.venv/bin/python scripts/segment.py photo.jpg --prompt "building"      # --pick all: every match
uv run python scripts/s3_demo.py --photo photo.jpg --mask out/segment/photo_mask.png --budget 1500   # toy kernel
uv run python scripts/draw_shapes.py picture --photo photo.jpg --mask out/segment/photo_mask.png --start 76,50 --margin 30 --plan
```

Each run writes `out/photo/<photo>_panel.png` (photo | mask | lines | route). Without `--mask` the photo's straight
lines are drawn. Results 2026-12-07 (1500 s budget, plan only): home.jpg 12.3 min, 0.5 mm picture->route;
building.jpg 22.9 min, 1.2 mm; chessboard (no mask) 16.5 min, 0.5 mm; toy kernel drew home.jpg within 0.12 mm of
its plan.

On the arm: `--photo` defaults to a 1200 s budget (draw_shapes refuses more than 80 % of the 30 min routine). The
open-loop end-stop guard refuses full-screen photos (pen uncertainty reaches +-15-19 mm by the end): they passed at
`--margin` 20-35 mm. Re-anchoring the guard from the wrist-camera cursor locate during a drawing would lift this.
Not yet drawn on the arm.

## Open work (handoff, 2026-11-29)

State of the branches and PRs:

| Repo | Branch / PR | State |
|---|---|---|
| etch-sim | `dev` | PRs #1-#5 merged (re-locate, drawing with end-stop protection, Harish's camera client, Andrew's planner) |
| etch-sim | `cursor-locate-agent` (draft PR into `dev`) | on top of `dev`: picture demo + stall-relative grip, cursor locate stages 3.1-3.2, end-stop mapping and the measured pen travel, this plan |
| etch-sim | [#6](https://github.com/raoulbouri/etch-a-sketch/pull/6) `cursor-locate-envelope` | open: the proposed `cursor_locate_10` envelope (also contained in `cursor-locate-agent`) |
| aims-kinova | [#5](https://github.com/raoulbouri/aims-kinova/pull/5) `envelope-tilt-by-height` -> `etch-bounded-routine` | merged 2026-11-29: envelope height zone, needed by `cursor_locate_10`; 44 offline tests, and the live sessions (3.1, 3.2, end stops) had no refusals from it |
| both | `main` | behind: etch-sim via `scripts/promote_main.sh`; aims-kinova `main` has only the first commit |

The tasks are in a suggested order. Each says where to start and when it is done. Arm work follows CLAUDE.md rules 4
and 9 and aims-kinova's CLAUDE.md: every envelope is approved by a person at server start, and nothing retries after a
refusal.

1. **Merge the open PRs.**
   - aims-kinova #5 is merged. Merge etch-sim #6 (or close it: `cursor-locate-agent` contains it), then the
     `cursor-locate-agent` PR into `dev`.
   - Then run `promote_main.sh`.
   - *Done when:* `dev` has `scripts/locate.py` and all tests pass (`uv run pytest -q`, 92 on 2026-11-29).
2. **Keep the pen's last known position across runs.**
   - After every drawing (`draw_shapes.py`), every accepted `locate.py report` and every hand note, write
     `hardware/pen_state.json` with the window mm, the uncertainty, the time and the source.
   - Read it in `locate.py start`, `draw_shapes.py` and `demo.py` instead of `--start` by eye.
   - Shaking does not move the pen; any knob turn by hand makes the state unknown.
   - *Done when:* a demo can run twice in a row with no `--start`.
3. **Drive the pen to a drawing's start, then draw (`demo.py`).** After the re-locate: locate the cursor (2 moves),
   plan the picture from the located pen, then draw. Two variants:
   - **(b) quick:** `plan_route(..., pen_mm=cursor)` makes the line from the cursor part of the drawing.
   - **(a) clean:** drive to the start with guarded moves, prompt "shake the board and put it back" (the robot shake
     comes later), re-locate, then draw.
   - Remember the picture now fits 152.6 x 101.7 mm (about 4 % smaller than before).
   - *Done when:* a recorded demo needs no `--start` and the drawing starts within 1.5 mm of where it should.
4. **Agent loop (cursor locate by Claude).**
   - Tools from `real/locate_tools.py` + `scripts/locate.py`: `look`, `turn_knob` (guarded, at most 10 mm), `diff`,
     `report_cursor` (accept only with `accept_cursor`), `ask_human`.
   - Model `claude-opus-5-5` with images, Messages API run locally. API key in the untracked `.env`.
   - Hard caps: 25 tool calls, 10 min, 40 mm of knob travel per axis.
   - Log every call and image to `test_images/locate/<time>/`.
   - The agent never talks to the motion server except through these tools.
   - Test on the arm first in the cases that already work by hand (mid-screen, near an edge), then a corner and
     after a manual shake.
   - Compare with the scripted two-move locate: success, error against a mm ruler, time and tool calls.
   - *Done when:* 4 of 4 cases are accepted, each within 1.5 mm of a mm ruler.
5. **Probe mode (optional, a safety net).** Knob moves when the pen's position is unknown, in small slow steps with
   wrist torque logged and a camera check after.
   - The motion server already returns `peak_torque_nm`; `RealBackend.rotate` does not log it yet.
   - A separate, approved test can measure what an end stop feels like: from the known top stop, 5 deg steps, under
     a 0.5 Nm envelope.
   - By hand, the first firm resistance comes 2-3 mm before the hard stop.
6. **Erase.**
   - The robot flip-and-shake from the original plan (`interface.erase`), then re-locate.
   - Until then, a "please shake the board" prompt (UI or terminal).
7. **Image to drawing.** A vector line extractor (straight segments and diagonals as chosen staircases, SVG input),
   then a planner cost based on measured robot time: about 4 s per knob switch, the slack per reversal, and the slow
   zone near the edges.
8. **Upload page.** Upload a PNG/SVG or sketch, preview the route over the screen with time and switch count and the
   end-stop guard's verdict, then hand the plan to `demo.py`. The envelope approval stays in the terminal.
9. **Loose ends.**
   - Re-measure the cursor with a mm ruler (task 4 needs it).
   - The wrist camera calibration is still PROVISIONAL (`hardware/wrist_camera_calib.json`).
   - The knobs stall at ~0.70 now (0.63 on 2026-11-24): check after a gripper power cycle.
   - The rectangle drew 81.8 x 66.3 for 80 x 68 commanded (x +2 %, y -2.5 %): re-fit mm per degree from camera-measured
     lines.

## Code layout

| Module | What it does |
|---|---|
| `interface.py` | `Skills`: grasp a knob, rotate, release, observe the pen, photo, locate the board, erase |
| `kernel.py` | The toy: knob angle to stylus with backlash, end stops, string strain, strokes, erase |
| `kernel_backend.py` | Skills on the kernel, with slip, missed grasps, pen noise, timing; ground truth kept apart |
| `calibration.py`, `draw.py`, `scoring.py` | Back-and-forth calibration sweep and fit; open-loop drawer; chamfer score |
| `perception.py` | ArUco board localisation, rectification, line mask and pen tracking (simulation) |
| `sketch_extract.py` | Line extraction for real camera images |
| `planner.py` | Image to one continuous knob route: grid, joined pieces, retrace, straight-first Euler path, time budget |
| `outline.py` | Photo to planner lines: rectilinear subject outline from a mask, merged straight edges, mode choice and budget fill (`plan_photo`) |
| `turn_measure.py` | Full-turn calibration plan and fit; line-end helpers |
| `run_tracker.py` | Pen tracking over a whole run (real camera): ignores lines from before the run, lines that later disappear, and lines where the pen cannot be |
| `mj/` | 6-DoF Gen3 generated from Kinova's xacro, toy model, scene, IK, MuJoCo skills backend |
| `real/backend.py` | Client of the aims-kinova motion server; scene camera through clicked corners or ArUco |
| `real/camera.py` | Client of the RealSense camera server (`scripts/rs_server.py`): a burst of frames per capture |
| `real/knob_poses.py` | Knob approach/grasp poses from two hand-guided arm readings; safety, envelope and IK checks |
| `real/wrist_camera.py` | Frame chain base -> tool -> flange -> camera, live wrist frames (RTSP), ChArUco, calibration fits |
| `real/view_plan.py` | Wrist views of a flat target: safe, reachable, varied, short moves; envelope proposals |
| `real/view_run.py` | Visit views through the motion server and save frame + arm status |
| `endstop.py` | End-stop guard (pen position + uncertainty, refuses risky moves) and GuardedDrawer (slow 15 deg steps near edges) |
| `real/board_model.py` | Toy marker layout, board pose fits, knob grasps relative to the board (learned from hand corrections) |
| `real/locate_tools.py` | Cursor locate with the wrist camera: screen looks placed by the markers, glare and line maps, diff of two looks, targeted move-line search, cursor readings and acceptance, safe routes for the envelope's height zone |

`hardware/` holds the measurements, the taught knob poses (`taught_poses.json`) and the arm readings they came from
(`arm_readings/`), the scene camera's screen corners, photos of real-arm drawings (`draw_runs/`; run logs stay local),
the wrist camera calibration, the board model, the re-locate workspace and the motion envelopes people approved
(`envelopes/`).

## Placeholders

Some toy and timing numbers are still guesses: string snap, the erase model, toy dimensions, camera field of view
and mounts. Mm per knob degree and backlash are measured by hand (`kernel.ToyParams`); knob speed and switch time are
measured on the arm but the planner and toy backend still use their placeholders. They are marked
`PLACEHOLDER` in the code; measurements go in `hardware/phase0_measurements.yaml`.

## Branches

`main` is the stable branch. Development happens on `dev`, and `scripts/promote_main.sh` brings `main` up to date.
Work in progress lives on feature branches off `dev` (see "Open work" above for the current ones).

## Vendored models

- `models/vendor/kinova_gen3_6dof`: xacro and meshes from Kinovarobotics/ros_kortex (noetic-devel, c3280d8), BSD-3-Clause.
- `models/vendor/robotiq_2f85`: google-deepmind/mujoco_menagerie (98a70c5), BSD-2-Clause.

Licences are kept beside the files. These files are not edited; changes go in the scene builder code.
