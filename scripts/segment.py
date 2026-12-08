"""Segment the subject of a photo -> mask PNG + JSON, for `draw_shapes.py picture --photo ... --mask ...`.

Runs in its OWN Python environment, not etch-sim's (SAM 3 needs CUDA PyTorch, a 3.5 GB checkpoint and packages that
would break the team's uv.lock on macOS). It imports nothing from etch_sim.

  ~/sam3-test/.venv/bin/python scripts/segment.py photo.jpg --prompt "building"           # SAM 3, best match
  ~/sam3-test/.venv/bin/python scripts/segment.py photo.jpg --prompt "box" --pick all     # every match, merged
  python scripts/segment.py photo.jpg --model isnet                                        # no prompt, needs rembg

Writes <out>/<stem>_mask.png (white = subject) and <stem>_seg.json (model, prompt, scores, coverage).
SAM 3 setup (Linux + NVIDIA GPU): README "Photos: segmentation".
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


def sam3_masks(img: Image.Image, prompt: str):
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    proc = Sam3Processor(build_sam3_image_model())
    # SAM 3 runs parts of the network in bfloat16; without autocast the float32 layers refuse bf16 inputs
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = proc.set_text_prompt(state=proc.set_image(img), prompt=prompt)
    masks = out["masks"].detach().float().cpu().numpy()
    scores = out["scores"].detach().float().cpu().numpy().reshape(-1)
    masks = masks.reshape(-1, *masks.shape[-2:]) > 0.5 if masks.size else np.zeros((0, img.height, img.width), bool)
    return masks, scores


def isnet_masks(img: Image.Image):
    from rembg import new_session, remove

    m = np.asarray(remove(img, session=new_session("isnet-general-use"), only_mask=True)) > 127
    return m[None], np.array([1.0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("--model", choices=["sam3", "isnet"], default="sam3")
    ap.add_argument("--prompt", help="sam3: what to draw, a short noun phrase (\"building\", \"red mug\")")
    ap.add_argument("--pick", choices=["best", "all"], default="best", help="sam3: highest-scoring match, or all merged")
    ap.add_argument("--min-score", type=float, default=0.5, help="sam3: ignore matches scoring below this")
    ap.add_argument("--out", default="out/segment", help="output folder")
    a = ap.parse_args()
    if a.model == "sam3" and not a.prompt:
        ap.error("--model sam3 needs --prompt")

    img = Image.open(a.photo).convert("RGB")
    t = time.time()
    masks, scores = sam3_masks(img, a.prompt) if a.model == "sam3" else isnet_masks(img)
    keep = np.flatnonzero(scores >= a.min_score)
    if a.pick == "best" and len(keep):
        keep = keep[[int(np.argmax(scores[keep]))]]
    mask = masks[keep].any(0) if len(keep) else np.zeros((img.height, img.width), bool)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.photo).stem
    Image.fromarray((mask * 255).astype(np.uint8)).save(out / f"{stem}_mask.png")
    info = {"photo": str(a.photo), "model": a.model, "prompt": a.prompt, "pick": a.pick,
            "scores": [round(float(s), 3) for s in scores], "kept": [int(k) for k in keep],
            "coverage": round(float(mask.mean()), 3), "seconds": round(time.time() - t, 1)}
    (out / f"{stem}_seg.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))
    if not mask.any():
        print(f"no match at or above score {a.min_score}: try another prompt, --min-score, or the straight-line mode")


if __name__ == "__main__":
    main()
