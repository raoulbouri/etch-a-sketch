# Etch A Sketch robot artist

A Kinova Gen3 arm draws pictures on an unmodified Etch A Sketch by gripping and turning its two knobs, one at a time.
Final project for CMU 16-662 Robot Autonomy.

[![The whole arm turning one knob, then the other (3x speed)](media/arm.gif)](media/arm.mp4)

| Time-lapse of the arm drawing (faint line enhanced) | The finished drawing, not enhanced |
|---|---|
| [![The arm drawing a heart](media/heart.gif)](media/heart.mp4) | ![Photo of the finished heart](media/heart_photo.jpg) |
| [![The arm drawing a house](media/house.gif)](media/house.mp4) | ![Photo of the finished house](media/house_photo.jpg) |

**Videos:** [full arm](media/arm.mp4) · [heart](media/heart.mp4) · [house](media/house.mp4)<br>
**Try it:** [live simulation in your browser](https://raoulbouri.github.io/etch-a-sketch/) (about 20 MB)<br>
**Read more:** [project page](https://raoulbouri.github.io/projects/etch-a-sketch-robot)

## How it works

1. **Plan.** A picture becomes one unbroken route of horizontal and vertical strokes, as detailed as the time budget allows.
2. **Locate.** The wrist camera finds four ArUco markers on the toy, which give the position of both knobs. This is
   repeated after every shake, because shaking moves the toy.
3. **Check.** An end-stop guard refuses the whole drawing if any stroke could push the pen into the edge of the screen,
   which can snap the toy's internal string.
4. **Draw.** The arm grasps, turns and releases the knobs, and adds extra rotation after each reversal to take up backlash.

![Input pictures and the routes the planner made from them](media/planner.jpg)

Everything is written against one skills interface (`src/etch_sim/interface.py`) with three backends, so the same drawing
code runs on each:

| Backend | Use |
|---|---|
| Toy kernel | A millisecond model of the toy, with backlash, end stops and fault injection |
| MuJoCo | The simulated arm really grips and turns the knobs |
| Real arm | Sends the same calls to the [aims-kinova](https://github.com/raoulbouri/aims-kinova) motion server |

## Kinematics and control

**Finding the knobs.** Four transforms give the gripper pose for each knob: joint encoders, camera calibration, ArUco tag
pose, and a grasp taught once by hand.

$$T_{base}^{knob} = T_{base}^{tool} \; T_{tool}^{cam} \; T_{cam}^{toy} \; T_{toy}^{knob}$$

A damped least-squares solver, $\Delta q = J^T (J J^T + \lambda I)^{-1} e$, drives the simulated arm and picks camera views
the real arm can reach. On the real arm, Kinova's onboard controller does the final step to joint angles.

**Turning the knobs.** A stroke of $d$ mm in direction $s = \pm 1$ becomes a turn of the last wrist joint:

$$\Delta\theta = \frac{d}{k} + s \cdot 2\delta$$

The gain $k$ is about 0.1 mm per degree. The backlash $2\delta$ (21° left knob, 17° right) is added only when reversing. The
arm stops if the joint ends more than 1.5° from its target or the wrist torque passes 0.70 Nm.

## Results on the real arm

| Drawing | Strokes | Time |
|---|---|---|
| Heart | 28 | 7.8 min |
| House | 22 | 8.8 min |
| 60 mm spiral, after a shake and a re-locate | 24 | 10.5 min |

Drawing is open loop. A person sets the pen's starting point and shakes the toy to erase it.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The simulation needs no GPU.

```bash
git clone https://github.com/raoulbouri/etch-a-sketch.git
cd etch-a-sketch
uv sync
uv run pytest -q
```

On Linux without a display, set `MUJOCO_GL=egl`.

Run the simulation (results go to `out/`):

```bash
uv run python scripts/s0_demo.py      # toy model: calibrate, erase, draw
uv run python scripts/s2_demo.py      # MuJoCo: the arm grips and turns the knobs
uv run python scripts/s3_demo.py      # picture to route; add --image my.png --budget 600 for your own
uv run python scripts/make_video.py   # video of the simulated arm drawing
```

**Real arm and cameras:** calibration, marker setup, motion limits and drawing commands are in the
[full guide on the `dev` branch](https://github.com/raoulbouri/etch-a-sketch/blob/dev/README.md). Every motion runs inside
limits that a person approves when starting the motion server.

## Team

- **Raoul Bouri:** architecture and skills interface, kinematics and camera-based re-locate, knob controller and
  motion server, end-stop guard, simulation
- **Andrew Haggstrom:** picture-to-route planner, photo pipeline
- **Harish Bhamitipadi Magesh:** arm bring-up, knob poses, first drawing on the arm
- **Yashasvi Sorapalli:** knob calibration, pen tracking
