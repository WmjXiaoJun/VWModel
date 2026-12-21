"""Assemble hf_release/ as a self-contained Hugging Face model repository draft."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hf_release"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    # weights
    shutil.copyfile(ROOT / "runs/loop/best_v12/ckpt_final.pt", OUT / "entia_3s2.pt")
    shutil.copyfile(ROOT / "runs/joint_class_v11_s2/ckpt_final.pt",
                    OUT / "entia_3s2_classjoint.pt")
    shutil.copyfile(ROOT / "runs/loop/best_v13/ckpt_final.pt",
                    OUT / "entia_3s2_soup.pt")
    # code snapshot
    if (OUT / "code/vwmodel").exists():
        shutil.rmtree(OUT / "code/vwmodel")
    shutil.copytree(ROOT / "vwmodel", OUT / "code/vwmodel",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(ROOT / "pyproject.toml", OUT / "code/pyproject.toml")
    shutil.copyfile(ROOT / "LICENSE", OUT / "LICENSE")
    shutil.copyfile(ROOT / "LICENSE", OUT / "code/LICENSE")
    # docs (also under runs/ because dashboard links to ../runs/…)
    docs = ["VERIFICATION_STRIDE2.md", "VERIFICATION_SOUP_S4.md", "HELDOUT_AUDIT_2026-12-20.md",
            "JOINT_SINGLEMODEL_2026-12-20.md", "ROUTING_2026-12-20.md",
            "LORA_2026-12-20.md", "POSTTRAIN_2026-12-20.md",
            "JEPA_VS_ENTIA.md", "3DGS_TO_ENTIA.md", "YOLO_TO_ENTIA.md",
            "DATA_SOURCES_2026-12-20.md", "PHYSICS_PRIORS_2026-12-20.md"]
    (OUT / "docs").mkdir(exist_ok=True)
    (OUT / "runs").mkdir(exist_ok=True)
    for name in docs:
        src = (ROOT / name) if (ROOT / name).exists() else (ROOT / "runs" / name)
        if src.exists():
            shutil.copyfile(src, OUT / "docs" / name)
            shutil.copyfile(src, OUT / "runs" / name)
    # dashboard
    if (OUT / "demo").exists():
        shutil.rmtree(OUT / "demo")
    shutil.copytree(ROOT / "demo", OUT / "demo")

    sc = json.loads((ROOT / "runs/loop/best_v12/score.json").read_text(encoding="utf-8"))
    h60 = json.loads((ROOT / "runs/bench_fast_joint_class_v11_s2_h60.json").read_text())[
        "runs/joint_class_v11_s2/ckpt_final.pt"]
    h120 = json.loads((ROOT / "runs/bench_fast_joint_class_v11_s2_h120.json").read_text())[
        "runs/joint_class_v11_s2/ckpt_final.pt"]
    c1 = json.loads((ROOT / "runs/bench_heldout_joint_class_v11_s2_class.json").read_text())
    v1 = json.loads((ROOT / "runs/bench_heldout_joint_class_v11_s2_v12.json").read_text())
    evalr = {
        "model": "ENTIA-3s2 (best_v12)",
        "version": "0.2.0",
        "current_best": "entia_3s2_soup.pt",
        "architecture": {"params": 1691911, "d": 128, "layers": 4, "heads": 8,
                         "inducing": 32, "stride": 2, "schema": "1.1"},
        "checkpoint": {"file": "entia_3s2.pt", "sha256": sha(OUT / "entia_3s2.pt")},
        "protocol": {
            "frozen72": "72 fixed MuJoCo episodes, 3 windows; matched even-frame grid (metric_stride=2); MSTJPE cm",
            "audit102": "102 held-out audit scenes, 17 families x 6; matched even-frame",
            "heldout": "crc32(family:seed)%100 >= 90 (val+test; not used for gradients)",
            "h6": "mean over predictions at physical frames 2,4,6; h24 over ..24; h60 over ..60",
        },
        "main": {
            "frozen_h60_full": sc["frozen_h60_full_windows"],
            "frozen_h120_early": sc["frozen_h120_early_matched_even_grid"],
            "audit102": sc["independent_audit_matched_even_grid_102_scenes"],
            "hard_contract": sc["hard_contract"],
            "heldout_v12_168": {"h6_cm": 0.625, "h24_cm": 4.429, "h60_cm": 16.643},
            "heldout_class_111": {"h6_cm": 0.59, "h24_cm": 3.05, "h60_cm": 10.711},
        },
        "classjoint": {
            "checkpoint": {"file": "entia_3s2_classjoint.pt",
                           "sha256": sha(OUT / "entia_3s2_classjoint.pt")},
            "frozen_h60_full": {"h6_cm": h60["h6_cm"], "h24_cm": h60["h24_cm"], "h60_cm": h60["h60_cm"]},
            "frozen_h120_early": {"h6_cm": h120["h6_cm"], "h24_cm": h120["h24_cm"],
                                   "h60_cm": h120["h60_cm"], "h120_cm": h120["h120_cm"]},
            "heldout_v12_168": {k: v1[k] for k in ("h6_cm", "h24_cm", "h60_cm")},
            "heldout_class_111": {k: c1[k] for k in ("h6_cm", "h24_cm", "h60_cm")},
        },
        "soup_s4": json.loads((ROOT / "runs/loop/best_v13/score.json").read_text(encoding="utf-8")),
        "caveats": ["frozen72 is easier than audit/OOD", "not SOTA", "no JEPA head-to-head",
                    "no image/pixel input", "v12/class pilots were not used for main checkpoint"],
    }
    (OUT / "eval_results.json").write_text(json.dumps(evalr, indent=1), encoding="utf-8")
    config = {
        "model_type": "entia_world_model", "name": "ENTIA-3s2", "next_frame_stride": 2,
        "physics_dt_seconds": 1 / 60, "seconds_per_call": 2 / 60,
        "schema_version": "1.1", "max_entities": 32, "hidden": 128, "layers": 4,
        "heads": 8, "inducing": 32,
        "input": {"static": 15, "pos": 3, "quat_wxyz": 4, "linvel": 3, "angvel_body": 3,
                  "action_force_torque": 6, "glob": 7},
        "output": ["pos", "quat", "linvel", "angvel", "contact_logit", "dv", "dw"],
        "requires_code_snapshot": True, "license": "Apache-2.0",
        "checkpoints": {"entia_3s2.pt": evalr["checkpoint"]["sha256"],
                        "entia_3s2_classjoint.pt": evalr["classjoint"]["checkpoint"]["sha256"],
                        "entia_3s2_soup.pt": sha(OUT / "entia_3s2_soup.pt")},
        "current_best": "entia_3s2_soup.pt",
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (OUT / "requirements.txt").write_text(
        "# Tested with Python 3.11 / torch 2.x / numpy 1.26+\n"
        "numpy>=1.26\ntorch>=2.0\nscipy>=1.11\npyyaml>=6.0\ntqdm>=4.66\n", encoding="utf-8")
    (OUT / "inference_example.py").write_text(
        '"""Minimal standalone example for the ENTIA-3s2 HF release."""\n'
        'import sys\nfrom pathlib import Path\n'
        'HERE = Path(__file__).resolve().parent\n'
        'sys.path.insert(0, str(HERE / "code"))\n'
        'import numpy as np\nfrom vwmodel.api import WorldModel\n\n'
        'def main():\n'
        '    world = WorldModel.load(str(HERE / "entia_3s2.pt"))\n'
        '    ents = [dict(type="static", shape="box", half=(2.0, 2.0, 0.05), pos=(0.0, 0.0, -0.05))]\n'
        '    for k in range(4):\n'
        '        ents.append(dict(type="dynamic", shape="box", half=(0.12, 0.12, 0.12),\n'
        '                         mass=0.5, friction=0.6, restitution=0.2,\n'
        '                         pos=(0.0, 0.0, 0.25 + 0.25 * k)))\n'
        '    scene = world.new_scene(ents)\n'
        '    out = world.rollout(scene, steps=30)  # 1 second at 60 Hz\n'
        '    print("pos shape:", out["pos"].shape)\n'
        '    print("final z:", np.round(out["pos"][0, -1, 1:, 2], 3))\n\n'
        'if __name__ == "__main__":\n    main()\n', encoding="utf-8")
    # checksums for files that matter
    man = {}
    for f in ["entia_3s2.pt", "entia_3s2_classjoint.pt", "entia_3s2_soup.pt",
              "config.json", "eval_results.json",
              "README.md", "requirements.txt", "inference_example.py"]:
        p = OUT / f
        if p.exists():
            man[f] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("wrote", OUT, "files", sum(1 for _ in OUT.rglob("*") if _.is_file()))


if __name__ == "__main__":
    main()
