# Running the pipeline on Apple Silicon (Dec 2026)

**Status:** works. The full pipeline runs on an M5 Pro (MPS) with SAM 3.1, and
on the 4 hand-tracked matches it scores 87% tracked / 74% right team / 1.1%
wrong team, level with the CUDA runs (see "Accuracy comparison"). A 3-camera
match takes 70-95 min, about 90% of it SAM 3.1 tracking; with
`tracking_backend=none` it is 13-15 min and about 4 pts less tracked.

## What changed

| Area | Before | Now |
|---|---|---|
| Device choice | `"cuda" if available else "cpu"` in each loader | `web/device.py torch_device()`: CUDA, else MPS, else CPU; `FRC_DEVICE` overrides |
| Ultralytics (main, corner RT-DETR, bumper, person, fuel) | no `device=`, so CPU on a Mac | explicit `device=` on every call (`_det_device()` in `web/app.py`) |
| S4 robot embedder (default) | refused without CUDA, fell back to DINOv3 | runs on MPS |
| Window-label student (default `student_only`) | raised "CUDA unavailable", fell back to Jev | runs on MPS |
| Digit reader | `.double()` on the GPU: crashes on MPS (no float64) | casts on the CPU (identical result on CUDA) |
| SAM 3 | `Sam3FieldTracker` refused any non-CUDA device, job degraded to Kalman | base SAM 3 still CUDA-only; SAM 3.1 multiplex allowed on MPS, and an MPS job switches to it (logged, recorded in the replay's `config`) |
| SAM autocast | non-CUDA devices got a CPU autocast | autocast follows the tensors' device type |
| SAM-off arm | only reachable by a failed build | `tracking_backend=none` |
| Install | Linux + CUDA only | `deploy/mac/setup.sh`, `deploy/mac/requirements-mac*.txt` (torch 2.15, sam3 at PR #627 head `c5a0282`) |
| `web/start_all.sh` | `JEV_URL=""` was replaced by the local-judge URL (`:-`) | `JEV_URL=` selects hosted Jev as documented |

Half precision stays CUDA-only; MPS runs fp32.

## CPU vs MPS parity (`scripts/device_parity.py`)

200 frames from `data/bumper_hardneg_equipment/train/images` (640x640
broadcast crops), M5 Pro, torch 2.15. Boxes matched at IoU >= 0.98, same class.

| Model | Boxes (CPU / MPS) | Matched | Max conf delta | CPU ms/frame | MPS ms/frame |
|---|---|---|---|---|---|
| main (det_v4 YOLO26l @960) | 2946 / 2946 | 100% | 0.0000 | 256 | 44 |
| corner (det_v4 RT-DETR-l @1024) | 3305 / 3305 | 100% | 0.0003 | 634 | 55 |
| bumper (equipment hard-neg) | 1427 / 1427 | 100% | 0.0000 | 109 | 17 |
| person (yolo26n) | 629 / 629 | 100% | 0.0001 | 25 | 8 |

- Digit reader (S1) on the 1427 bumper crops: top team agrees on 100%, max log-prob delta 0.0001.
- Robot embedders on 60 frames of robot boxes: S4 cosine min 1.00000 (866 crops), DINOv3 min 1.00000 (840 crops).

So moving the models to MPS does not change what they see. Any accuracy gap
in the end-to-end comparison comes from the tracker (SAM 3.1 instead of base
SAM 3) or from code changes since the published numbers, not from MPS maths.

## SAM 3.1 on MPS (random weights, this session's probe)

Repo-style prompts (box corners as points labelled 2/3, stable obj_ids,
`start_frame_index`), 1280x720 synthetic frames:

| Objects | Frames | ms/frame | MPS memory |
|---|---|---|---|
| 1 | 40 | 723 | 7.2 GB |
| 3 | 40 | 1062 | 8.3 GB |
| 3 | 200 | 1133 | 11.6 GB |

About 3.5x the 3090's ~315 ms/frame (`docs/default-on-ab-2026-07-20.md`).

### Real weights, real match

`facebook/sam3.1` weights, 2026cur_qm8 (TBA's video, same frame count and
size as the GT's to within 52 bytes of container metadata), 20 s of auto from
`match_t0_frame` 420 at 10 fps, main view (top 700 px). Prompts: the 3 robots
the production main detector finds on frame 0.

- **Upstream predictor alone:** every prompted mask is good on frame 0 and gone
  from frame 1. That is not MPS: it's the multiplex `_build_sam2_output`
  dropping propagated masks on uncached frames, already found on CUDA and
  fixed by the repo's `_shim_build_output_keep_refined` (`a783947`).
- **With the repo's multiplex shims** (what `Sam3FieldTracker` installs):
  200 frames, 1173 ms/frame, 8.6 GB, no error. Masks stay on all three robots
  through motion and partial occlusion (one drops in the last ~1 s). The July
  prompted-object `KeyError` (hit by frame 76 with 3 prompts) does not occur.

| Object | Frames with a mask | Mask box overlaps a YOLO robot box (IoU >= 0.3) |
|---|---|---|
| 1 (red) | 188 / 200 | 128 |
| 2 (blue) | 200 / 200 | 192 |
| 3 (red) | 200 / 200 | 108 |

The YOLO-overlap column is a floor, not an error rate: YOLO misses robots that
SAM keeps through occlusion. The hand-tracked GT comparison is the real test.

## Tests on the Mac

`pytest`: 4,400+ pass. 18 fail on this Mac **with and without** the port
changes (Linux-only `/proc`/ptrace profiling tests, the runpod deploy manifest
tests, HUD golden-image and timing tests, and a few environment-dependent
ones). The port adds no failures.

## Eval videos and calibration on this Mac

The four GT videos were re-downloaded from each match's TBA YouTube link
(`scripts/download_match.py`). Every one has the GT's frame count and fps and
the same byte size to within 52 bytes (container metadata), so the sweep
scores them by `match_t0_frame` alignment.

The original calibration versions the GT names (Nov 2026) were never in the
repo, so each event was calibrated again with the app's auto-calibration on
the GT match itself:

| Event | main | corner_left | corner_right |
|---|---|---|---|
| 2026cur | auto, 0.55 px, val 0.6 cm | auto, val 1.9 cm | auto, val 1.4 cm |
| 2026hop | auto with false tags 1/2/11 excluded (3-frame decodes, 100s of px off), val 1.7 cm | auto (lens from corner_right), val 3.2 cm | auto, val 1.4 cm |
| 2026casnd | auto, 0.49 px, val 0.8 cm (adopted by hand: only failed the moved-camera flag, a 338 px move at 172.6 s, 2 s after the buzzer) | **none** | **none** |
| 2025hop | auto, 2.6 px, val 5.7 cm | **none** | **none** |

San Diego's corner tags all sit on one hub (no usable lens; borrowed lenses from
Hopper/Curie are 35-50 px off). 2025hop's corners see one tag each. These four
need the manual editor at `/calibrate`; until then those matches run main-only.

## First full match on the Mac (2026cur_qm8, SAM 3.1 on MPS, R1 settings)

The first attempt segfaulted in the Metal driver about a minute into SAM
tracking: the analysis prefetch thread was running a detector on MPS while SAM
ran on the main thread, and MPS is not safe to drive from two threads. GPU
prefetch is CUDA-only again (`web/analysis_prefetch.py`); the rerun finished.

| | tracked | right | wrong | no team | mis-ID |
|---|---|---|---|---|---|
| Published (Nov 15, CUDA) | 81% | 67% | 1.8% | 12% | 13.8 s |
| Mac, score shift 0.475 (published setting) | 82% | 64% | 2% | 17% | 16.8 s |
| Mac, current scorer default | 85% | 66% | 2% | 17% | 14.2 s |

One run, so inside the +-5 pt run-to-run noise. Calibration is new too (see
above).

Time: 70 min wall, of which SAM tracking 63 min (main 854 frames at 1.6 s/frame,
corners 489 frames each at about 2.8 s/frame; corners track more objects). Everything
else is about 6 min. Jev cost 1.9 cents.

## Accuracy comparison (Dec 10 2026 sweep)

`deploy/mac/sweep_mac_port.json`, run locally with `swarm sweep run --name
mac-port --local --restart-each` (12 jobs, 0 failed, about 8 h: 7.6 h of jobs plus server restarts). Base = R1
(`sam3_track_fps` 5, `corner_track_stride` 2, full match). Arms: **S** = SAM 3.1
multiplex on MPS, run twice (S0a, S0b); **N** = `tracking_backend=none`, once.
Scored with `scripts/score_ground_truth.py` at score shift 0: the replays carry
the pipeline's 0.35 m output push, the same rule `scripts/showcase_accuracy.py`
uses. 2026casnd and 2025hop ran main-only (no corner calibration, above).

Mean over the 4 hand-GT matches:

| | tracked | right | wrong | no team | mis-ID s/match | pos err med |
|---|---|---|---|---|---|---|
| **Mac, SAM 3.1 (S0a / S0b)** | 87.1 / 87.1% | 74.2 / 74.0% | 1.1 / 1.1% | 11.9 / 12.0% | 8.9 / 9.1 | 0.35 m |
| Mac, no SAM (N0a) | 82.8% | 71.5% | 0.8% | 10.7% | 6.6 | 0.38 m |
| CUDA, Dec 5 default runs (`showcase/DATA.md`) | 90.3% | 73.4% | 1.0% | 15.9% | 8.4 | 0.26 m |
| CUDA, mid-Nov runs re-scored the same way | 88.8% | 76.6% | 0.8% | 11.4% | 6.7 | 0.29 m |
| Blog (Nov 15, older scorer) | 86% | 75% | 1.1% | 10% | 8.9 | - |

Per match (Mac, mean of S0a/S0b vs N0a):

| match | cameras | S tracked | S right | S wrong | N tracked | N right | N wrong | S job min | N job min |
|---|---|---|---|---|---|---|---|---|---|
| 2025hop_qm2 | main | 86.6% | 77.9% | 0.5% | 83.3% | 78.2% | 0.3% | 23 | 2.3 |
| 2026casnd_qm14 | main | 98.8% | 95.4% | 0.6% | 89.0% | 85.1% | 0.1% | 21 | 7.0 |
| 2026cur_qm8 | 3 | 85.0% | 64.7% | 1.8% | 83.8% | 69.0% | 1.0% | 70 | 12.9 |
| 2026hop_qm45 | 3 | 78.0% | 58.3% | 1.6% | 75.2% | 53.7% | 1.8% | 96 | 15.2 |

Against the plan's pass criteria (tracked >= 81%, right >= 70%, wrong <= 2%):
**pass** (87.1 / 74.1 / 1.1). Right team and wrong team match CUDA; tracked is
3 pts under the Dec 5 CUDA runs and 1.7 under mid-Nov, inside CUDA's +-5 pt
run-to-run spread. Qm8, the one match with published per-run CUDA numbers in
`showcase/DATA.md` (86.4 / 65.4 / 1.4%), is 85.0 / 64.7 / 1.8% here.

What this does and does not show:

- **MPS runs are close to deterministic.** S0a and S0b differ by at most 0.5
  pt on any match (CUDA repeats swing +-5), so one Mac run is a fair sample.
- **SAM 3.1 earns its time on the Mac**: +4.3 pts tracked, +2.6 right, +0.3
  wrong vs no SAM. San Diego gains 10 pts; Curie is the exception (right -4.3,
  more unlabelled time). No SAM is 5-6x faster (9 vs 53 min mean).
- Not separable: MPS vs the new calibrations vs code changes since the CUDA
  runs vs base SAM 3 -> SAM 3.1, and the CUDA defaults are not R1
  (different `sam3_track_fps`). The parity test (CPU vs MPS, identical
  detections and embeddings) says MPS arithmetic is not a factor.
- Two matches ran main-only on the Mac, yet scored at or above CUDA, so the
  missing corners did not pull the mean down.

Not done: the Jev wrong-team audit against `data/eval/audit/` (planned, a few
cents); optional.
