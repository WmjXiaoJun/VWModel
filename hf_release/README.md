---
license: apache-2.0
library_name: pytorch
tags:
  - world-model
  - mujoco
  - entity-centric
  - structured-prediction
  - research-preview
---

# ENTIA-3s2 · Entity-native structured world model (research preview)

> **Status: research preview · Apache-2.0 · code: https://github.com/WmjXiaoJun/VWModel**
> This is a **research preview**, not a general-purpose physics engine. Read
> [Scope and limitations](#scope-and-limitations) before using it.

ENTIA (Entity-native structured world model) takes a scene as a set of **entities with explicit
physical state** and predicts the next state: position, orientation, linear/angular velocity and
contact logits. It does **not** take pixels; it is not a JEPA-style latent prediction model.
This checkpoint (`ENTIA-3s2`, internal name `best_v12`) advances **2 physics frames per call**
(1/30 s), so 30 calls = 1 second at 60 Hz.

**Current best — v0.2 (2026-12-21): `entia_3s2_soup.pt`** (internal `best_v13`). Equal-weight model
soup of four near-best checkpoints: `best_v12`, `p5_acted4_stageB`, `post_v11_h30_s1`, `post_v11_h30_p0_s1`.
It improves frozen h60 to **9.814 cm** (−0.67% vs best_v12, paired 95% CI [−1.08, −0.27]%, 54 wins / 18 losses),
frozen h120 early to 10.573/22.820, audit102 to 13.327/29.953; **15/15 hard contracts PASS**.
This is a small improvement (<1%); h24/v12/class slices roughly flat or slightly worse. `entia_3s2.pt`
(v0.1) is kept as the previous stable model. See `eval_results.json` → `soup_s4`.

| | |
|---|---:|
| parameters | 1,691,911 |
| hidden dim / layers / heads / inducing | 128 / 4 / 8 / 32 |
| stride | 2 (2 phys frames per model call) |
| schema | 1.1 (36-D per entity + 7-D glob) |
| checkpoint size | 6.8 MB |
| hard contracts | 14/14 PASS |
| sha256 | `9abc42ec6523021ed1f945133a222dc09efb33a93de439f11ba5fd9795b9683b` |

## Files

| file | description |
|---|---|
| `entia_3s2_soup.pt` | **current best v0.2** — equal-weight soup, sha256 `28ce0440…7b161` |
| `entia_3s2.pt` | previous v0.1 best (`best_v12`), sha256 `9abc42ec…b9683b` |
| `entia_3s2_classjoint.pt` | optional single-model class-joint variant, sha256 `664f64a0…3083f` |
| `config.json` | machine-readable model/schema summary |
| `eval_results.json` | evaluation numbers and protocol |
| `inference_example.py` | minimal end-to-end rollout example |
| `requirements.txt` | inference dependencies |
| `code/` | snapshot of the `vwmodel` package + `pyproject.toml` |
| `demo/` | static dashboard (open `demo/index.html`) |
| `docs/` | verification / heldout / routing / limitations reports |
| `UPLOAD_CHECKLIST.md` | what remains before public release |

## Input / output contract (schema 1.1)

Per entity (36-D): `static(15) + pos(3) + rot6(6) + linvel(3) + angvel(3) + action(6)`.
- static: `log1p(mass)/log1p(20)`, friction∈[0,1], restitution∈[0,0.95]/0.95, lin/ang damp/0.5,
  type one-hot (dynamic/static/kinematic), half extents/16 m, shape one-hot (box/sphere/cylinder/capsule).
- `pos` world-frame metres; `quat` wxyz; `linvel` world-frame m/s; **`angvel` body-frame rad/s**;
  `action` world-frame force (N) / torque (N·m); `glob` 7-D (dt, gravity, use-gravity, ...).
- Also `entity_mask [B,N]` and `time_mask [B,T]`; max 32 entities.
- Output: `pos, quat, linvel, angvel, contact_logit, dv, dw`. Static entities are locked.
- **There is no semantic class input or image input.** Class/material is not in the tensor.

## Usage

```python
import sys
sys.path.insert(0, "code")
from vwmodel.api import WorldModel

world = WorldModel.load("entia_3s2.pt")       # auto-switches schema to 1.1, stride=2
scene = world.new_scene([
    dict(type="dynamic", shape="box", half=(0.1, 0.1, 0.1), mass=0.5,
         friction=0.6, restitution=0.2, pos=(0.0, 0.0, 0.5)),
    dict(type="static",  shape="box", half=(2.0, 2.0, 0.05), pos=(0.0, 0.0, -0.05)),
])
out = world.rollout(scene, steps=30)           # 30 calls = 1 s at 60 Hz
print(out["pos"].shape)                        # [1, 30, 2, 3]
```

`pip install -r requirements.txt` (PyTorch + numpy; install a CUDA/CPU matching wheel yourself).
The `code/` snapshot can be imported directly (`sys.path.insert(0, "code")`) or installed with
`pip install -e code --no-deps`.

## Evaluation (all matched even-frame, stride=2)

**Main model `entia_3s2.pt`**:

| split | h6 | h24 | h60 | h120 |
|---|---:|---:|---:|---:|
| frozen 72 · horizon=60 full windows | 0.675 | 3.249 | **9.881** | — |
| frozen 72 · horizon=120 early | 0.345 | 2.481 | **10.636** | **22.968** |
| independent audit 102 · matched even | 0.491 | 3.432 | **13.453** | **30.304** |
| heldout v12 (168) · h60 | 0.625 | 4.429 | **16.643** | — |
| heldout class (111) · h60 | 0.590 | 3.050 | **10.711** | — |

Comparison to previous `ENTIA-3` (best_v11) on frozen:
- horizon60 h60: 10.793 → 9.881 = **−8.46%** (paired bootstrap 95% CI [−10.31, −6.63]%, 67 wins / 5 losses)
- horizon120 h60: 11.330 → 10.636 = −6.13% (CI [−9.58, −2.44]%)
- audit102 h60: 14.152 → 13.453 = −4.94% (CI [−9.29, −0.73]%); h120 32.099 → 30.304.

**Do not read 9.881 as expected error in general.** The frozen 72 are easier than the audit
(13.45) and heldout/OOD slices. `h6` (very short horizon) is slightly worse than v11
(0.675 vs 0.682; early-horizon 0.345 vs 0.321). No SOTA or JEPA head-to-head claim is made.

**Optional `entia_3s2_classjoint.pt`** (single model, trained with `v11 + 20×class` joint fine-tune):

| model | frozen h60 | frozen h120 | v12 heldout | class heldout |
|---|---:|---:|---:|---:|
| `entia_3s2.pt` (main) | **9.881** | **22.968** | **16.643** | 10.711 |
| `entia_3s2_classjoint.pt` | 9.989 | 23.227 | 16.734 | **9.102 (−15.0%)** |

This is a single checkpoint; no routing or adapter needed. It trades ~1.1% frozen h60 for class
improvement. Use it when your scenes look like the class-conditioned pilot; otherwise use the main
checkpoint. Class/material labels are **not** part of the input; they were used only to sample
training scenes.

## Training data and recipe

- `data/shards_v11`: **94,534** MuJoCo state trajectories (schema 1.1; 17 procedural families;
  4 primitive shapes; 60 fps; 128 frames; no images/cameras/classes). Ground-truth states/contact
  from MuJoCo + procedural scenes. Seeds ≤88M.
- Architecture/training: from best_v11 (stride1), two stride-2 stages:
  stageA 500 steps h4→16 calls, lr3e-5, gamma .98, teacher .9→.15;
  stageB 400 steps h8→30 calls, lr2e-5, teacher .85→.15.
  Other P5/long-horizon tuning attempts are documented in the repo.
- **Not trained on** the v12 variation pilot (9,804) or class pilot (1,257); mixing attempts did not
  improve the general model. `entia_3s2_classjoint.pt` is the only one that used the class pilot.
- Full eval splits, verifier and audit scripts are in the code snapshot and repo docs. `frozen72`
  seeds and audit keys are tracked; do not change them between model comparisons.

## Scope and limitations

- **State-only.** No image/video/point-cloud/3DGS front-end is included. YOLO/3DGS are future
  perception experiments, not part of this model.
- **Not a general physics engine.** Validated on the frozen and audit distributions above. OOD
  (new gravity/friction/action/shape/class scenarios) is much worse; e.g. v12 heldout h60 16.64
  and the hardest v12 axes are 27–45 cm (h60, small slices). Those data did **not** improve the
  general model (MIX1 and v12 LoRA were NO-GO).
- Damping is a dead channel in v1.1 data (never applied in the MuJoCo backend). Actions are sparse
  and mostly x-directed in v11. Glass/breakage, hollow-object inertia, deformation, articulated
  joints and fluids are not modelled.
- Contact logits are auxiliary (trained with pos_weight=10; contact_bias calibration is part of the
  checkpoint). Do not use them as calibrated probabilities without re-checking.
- `best_v12` is trained in a self-supervised-compatible state space but this checkpoint uses
  supervised state trajectories; there is no head-to-head JEPA baseline, so no “stronger than JEPA”
  claim.
- Vibration/uncertainty/per-horizon guarantees: single deterministic rollout; no ensemble or
  calibrated uncertainty included.
- The class pilot's priors (physics_priors.json) are **draft estimates**, not truth; see docs.

## License and citation

- **License: Apache-2.0** (code, model weights and bundled docs; see `LICENSE`).
- Citation text is TBD. Internal reference: `VWModel`, commit `f4f69bb`, 2026-12-20.

## Evidence

Bundled docs: `docs/VERIFICATION_STRIDE2.md`, `docs/VERIFICATION_SOUP_S4.md`, `docs/HELDOUT_AUDIT_2026-12-20.md`,
`docs/JOINT_SINGLEMODEL_2026-12-20.md`, `docs/ROUTING_2026-12-20.md`,
`docs/LORA_2026-12-20.md`, `docs/POSTTRAIN_2026-12-20.md`,
`docs/JEPA_VS_ENTIA.md`, `docs/3DGS_TO_ENTIA.md`, `docs/YOLO_TO_ENTIA.md`,
`docs/DATA_SOURCES_2026-12-20.md`, `docs/PHYSICS_PRIORS_2026-12-20.md`.
