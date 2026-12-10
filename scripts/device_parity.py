#!/usr/bin/env python3
"""Do the detectors and students give the same answers on MPS as on CPU?

  .venv/bin/python scripts/device_parity.py --video web/uploads/video_X.mp4
  .venv/bin/python scripts/device_parity.py --images data/bumper_hardneg_equipment/test/images

Without a CUDA machine this is the like-for-like check that porting to Apple
Silicon didn't change what the models see: each model runs on the same frames
on CPU (the reference; fp32, deterministic) and on MPS, and the outputs are
compared. Expect float-level differences, not different detections.

Per detector: boxes matched greedily at IoU >= --iou; reports the share of CPU
boxes with an MPS partner, the share of MPS boxes with no CPU partner, mean and
max |conf delta|, and timing. Digit reader: share of crops whose top team
agrees, and max log-prob delta. Robot embedders (S4, DINOv3): cosine similarity
of each robot's CPU and MPS embedding (fails below 0.999). Exit status 1 if any model falls below
--min-match, so the check can gate a run.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Same checkpoints web/app.py prefers (det_v5 when present, else det_v4).
def _first(*cands: str) -> Path:
    for c in cands:
        p = REPO / c
        if p.exists():
            return p
    return REPO / cands[-1]


DETECTORS = {
    "main": (_first("runs/train/det_v5_yolo26l_1280/weights/best.pt",
                    "runs/train/det_v4_yolo26l_synth/weights/best.pt"), 960),
    "corner": (_first("runs/train/det_v5_rtdetrl_1024/weights/best.pt",
                      "runs/train/det_v4_rtdetrl_1024/weights/best.pt"), 1024),
    "bumper": (REPO / "runs/train/frc_bumpers_equipment_hardneg/weights/best.pt", None),
    "person": (REPO / "yolo26n.pt", None),
}
CONF = 0.35  # DET_CONF_THRESHOLD in web/app.py


def load_frames(args) -> list[np.ndarray]:
    if args.video:
        cap = cv2.VideoCapture(str(args.video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or args.n
        frames = []
        for idx in np.linspace(0, total - 1, args.n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if ok:
                frames.append(f)
        return frames
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    return [cv2.imread(str(p)) for p in paths[: args.n]]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def run_detector(path: Path, imgsz, frames, device: str):
    from ultralytics import YOLO
    model = YOLO(str(path))
    kw = {"conf": CONF, "verbose": False, "device": device}
    if imgsz:
        kw["imgsz"] = imgsz
    model(frames[0], **kw)  # warm-up (MPS kernels compile on first call)
    out, t0 = [], time.perf_counter()
    for f in frames:
        r = model(f, **kw)[0]
        b = r.boxes
        out.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)))
    return out, (time.perf_counter() - t0) / len(frames)


def compare_dets(ref, test, thr: float) -> dict:
    n_ref = n_test = matched = 0
    deltas = []
    for (rb, rc, rk), (tb, tc, tk) in zip(ref, test):
        n_ref += len(rb)
        n_test += len(tb)
        used = set()
        for i in np.argsort(-rc):
            best, bj = thr, None
            for j in range(len(tb)):
                if j in used or tk[j] != rk[i]:
                    continue
                v = iou(rb[i], tb[j])
                if v >= best:
                    best, bj = v, j
            if bj is not None:
                used.add(bj)
                matched += 1
                deltas.append(abs(float(rc[i]) - float(tc[bj])))
    return {
        "cpu_boxes": n_ref, "mps_boxes": n_test,
        "match": matched / n_ref if n_ref else 1.0,
        "extra": (n_test - matched) / n_test if n_test else 0.0,
        "conf_mean": float(np.mean(deltas)) if deltas else 0.0,
        "conf_max": float(np.max(deltas)) if deltas else 0.0,
    }


def digit_parity(frames, bumper_dets, devices) -> dict | None:
    """Digit reader on the CPU run's bumper crops, scored against a dummy roster."""
    ckpt = REPO / "data/teacher/models/s1_digits.pt"
    if not ckpt.exists() or ckpt.stat().st_size < 1024:
        return None
    from web.students.digit_reader import DigitReader
    crops = []
    for f, (boxes, _, _) in zip(frames, bumper_dets):
        for x1, y1, x2, y2 in boxes.astype(int):
            if x2 - x1 >= 8 and y2 - y1 >= 4:
                crops.append(f[max(0, y1):y2, max(0, x1):x2])
    if not crops:
        return None
    roster = [["254", "1678", "2102", "3128", "4414", "9066"]] * len(crops)
    res = {}
    for dev in devices:
        teams, lp = DigitReader(device=dev).scores(crops, roster)[:2]
        res[dev] = (teams, np.asarray(lp, dtype=float))
    (t_ref, lp_ref), (t_mps, lp_mps) = res[devices[0]], res[devices[1]]
    agree = np.mean([np.argmax(a) == np.argmax(b) for a, b in zip(lp_ref, lp_mps)])
    return {"crops": len(crops), "top_team_agree": float(agree),
            "logprob_max_delta": float(np.nanmax(np.abs(lp_ref - lp_mps)))}


def embedder_parity(frames, dets, devices, max_frames: int = 60) -> dict:
    """Cosine similarity of each robot embedding, CPU vs MPS, for both backends."""
    import os
    from web.embedder import RobotEmbedder
    from web.students.s4_embedder import DEFAULT_CKPT, S4Embedder
    pairs = [(f, b) for f, (b, _, _) in zip(frames[:max_frames], dets[:max_frames]) if len(b)]
    out = {}
    for name in ("s4", "dinov3"):
        if name == "s4" and (not DEFAULT_CKPT.exists() or DEFAULT_CKPT.stat().st_size < 1024):
            continue
        embs = {}
        for dev in devices:
            if name == "s4":
                emb = S4Embedder(device=dev)
                embs[dev] = [e for f, b in pairs for e in emb.embed_boxes(f, b)]
            else:
                os.environ["FRC_DEVICE"] = dev  # RobotEmbedder picks web.device.torch_device()
                emb = RobotEmbedder()
                embs[dev] = [e for f, b in pairs for e in emb.embed_batch(f, b)]
        os.environ.pop("FRC_DEVICE", None)
        both = [(x, y) for x, y in zip(embs[devices[0]], embs[devices[1]])
                if x is not None and y is not None]
        if not both:
            out[name] = {"n": 0, "cos_min": float("nan"), "cos_mean": float("nan")}
            continue
        a = np.stack([x for x, _ in both])
        b = np.stack([y for _, y in both])
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        out[name] = {"n": len(cos), "cos_min": float(cos.min()), "cos_mean": float(cos.mean())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--images", type=Path)
    ap.add_argument("--n", type=int, default=200, help="frames to sample")
    ap.add_argument("--iou", type=float, default=0.98, help="IoU for a box to count as the same")
    ap.add_argument("--min-match", type=float, default=0.97, help="fail below this match share")
    ap.add_argument("--models", default=",".join(DETECTORS), help="comma list of detectors")
    args = ap.parse_args()

    import torch
    if not torch.backends.mps.is_available():
        print("MPS not available on this machine")
        return 2
    frames = load_frames(args)
    print(f"{len(frames)} frames, IoU >= {args.iou}, conf >= {CONF}\n")
    print(f"{'model':8} {'cpu':>6} {'mps':>6} {'match':>7} {'extra':>7} "
          f"{'dconf':>7} {'dmax':>7} {'cpu ms':>8} {'mps ms':>8}")

    failed, bumper_cpu, main_cpu = [], None, None
    for name in args.models.split(","):
        path, imgsz = DETECTORS[name]
        if not path.exists() or path.stat().st_size < 1024:
            print(f"{name:8} missing weights ({path.relative_to(REPO)}; git lfs pull?)")
            continue
        ref, t_cpu = run_detector(path, imgsz, frames, "cpu")
        test, t_mps = run_detector(path, imgsz, frames, "mps")
        s = compare_dets(ref, test, args.iou)
        if name == "bumper":
            bumper_cpu = ref
        if name == "main":
            main_cpu = ref
        print(f"{name:8} {s['cpu_boxes']:6d} {s['mps_boxes']:6d} {s['match']:7.1%} {s['extra']:7.1%} "
              f"{s['conf_mean']:7.4f} {s['conf_max']:7.4f} {t_cpu * 1000:8.0f} {t_mps * 1000:8.0f}")
        if s["match"] < args.min_match:
            failed.append(name)

    if bumper_cpu is not None:
        d = digit_parity(frames, bumper_cpu, ("cpu", "mps"))
        if d:
            print(f"\ndigits   {d['crops']} crops: top team agrees {d['top_team_agree']:.1%}, "
                  f"max log-prob delta {d['logprob_max_delta']:.4f}")
            if d["top_team_agree"] < args.min_match:
                failed.append("digits")

    if main_cpu is not None:
        for name, e in embedder_parity(frames, main_cpu, ("cpu", "mps")).items():
            print(f"{name:8} {e['n']} robot crops: cosine CPU vs MPS min {e['cos_min']:.5f}, "
                  f"mean {e['cos_mean']:.5f}")
            if e["cos_min"] < 0.999:
                failed.append(name)

    print(f"\n{'FAIL: ' + ', '.join(failed) if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
