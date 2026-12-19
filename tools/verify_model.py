"""End-to-end verification of the released ENTIA-3 checkpoint.

What can be verified (hard contract):
  * schema / checkpoint / public API contract;
  * static bodies stay locked, quaternions stay unit, outputs finite;
  * same input -> same output;
  * padding invariance and entity-order equivariance;
  * free rollout (teacher_prob=0) does not read future state ground truth;
  * teacher-forced rollout matches forward_window;
  * action changes the prediction;
  * frozen benchmark episodes are in the val split and disjoint from train;
  * fast JSON reader equals an actual .npz load;
  * metric implementation agrees with a manual computation;
  * benchmark numbers match the previously frozen JSON (cross-process reproducibility).

What can only be measured statistically (not proven):
  * accuracy on the frozen 72 scenes with 3 windows and bootstrap CIs;
  * accuracy on an independent held-out audit set (6 episodes x 17 families);
  * OOD behaviour (documented failure boundary, not a pass/fail).

Run:
  python tools/verify_model.py
Writes runs/verification_report.json + runs/VERIFICATION.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from datetime import date
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import bench_fast  # noqa: E402
from vwmodel import schema  # noqa: E402
from vwmodel.eval.metrics import mpjpe_m  # noqa: E402
from vwmodel.eval.report import load_model  # noqa: E402

CKPT = ROOT / "runs/loop/best_v11/ckpt_final.pt"
ROOT_DATA = ROOT / "data/shards_v11"
FROZEN = ROOT / "runs/core_bench_frozen.json"
BASELINE_JSON = ROOT / "runs/bench_fast_recheck.json"


def _arr(a):
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def _make_batch(data, idx, start=0, horizon=30, stride=1, device="cuda"):
    b = bench_fast.make_batch(data, idx, start, horizon, stride)
    return {k: v.to(device) for k, v in b.items()}


def _split_bucket(fam, seed):
    return zlib.crc32(f"{fam}:{seed}".encode("utf-8")) % 100


def _seed_for_key(key):
    # keys are [family, seed]
    return _split_bucket(key[0], int(key[1]))


def _load_episode_arrays(root, keys):
    """Read selected episode rows with the same zip-slice helper as bench_fast."""
    man = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    by = {}
    for ep in man["episodes"]:
        by[(str(ep.get("family")), int(ep.get("seed", 0)))] = ep
    data = {k: [] for k in bench_fast.ARRAYS}
    for fam, seed in keys:
        ep = by[(fam, int(seed))]
        p = Path(root) / f"shard_{int(ep['shard']):05d}.npz"
        for name in bench_fast.ARRAYS:
            data[name].append(bench_fast.read_row(p, name, int(ep["index"])))
    return {k: np.stack(v) for k, v in data.items()}


def _pick_audit_keys(man_path, n_per_family=6):
    man = json.loads(Path(man_path).read_text(encoding="utf-8"))
    frozen = {tuple(k) for k in json.loads(FROZEN.read_text(encoding="utf-8"))["episodes"]}
    groups = {}
    for ep in man["episodes"]:
        fam, seed = str(ep.get("family")), int(ep.get("seed", 0))
        if not (90 <= _split_bucket(fam, seed) < 95):
            continue
        if (fam, seed) in frozen:
            continue
        groups.setdefault(fam, []).append((fam, seed))
    keys = []
    for fam in sorted(groups):
        arr = sorted(groups[fam], key=lambda x: x[1])
        if len(arr) <= n_per_family:
            pick = arr
        else:
            step = len(arr) / n_per_family
            pick = [arr[int(k * step)] for k in range(n_per_family)]
        keys.extend(pick)
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--stride", type=int, default=1,
                    help="physical frames per model call (1 for ENTIA-3, 2 for stride-2)")
    ap.add_argument("--metric-stride", type=int, default=None,
                    help="scoring grid spacing (default = --stride)")
    ap.add_argument("--baseline", default=str(BASELINE_JSON),
                    help="frozen bench_fast JSON to reproduce")
    ap.add_argument("--audit", action="store_true", default=True)
    ap.add_argument("--no-audit", dest="audit", action="store_false")
    ap.add_argument("--json", default=str(ROOT / "runs/verification_report.json"))
    ap.add_argument("--md", default=str(ROOT / "runs/VERIFICATION.md"))
    a = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    STRIDE = int(a.stride)
    METRIC_STRIDE = int(a.metric_stride or STRIDE)
    checks = []
    metrics = {}

    def check(name, ok, detail=""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL",
                       "detail": str(detail)})
        print(("PASS " if ok else "FAIL ") + name + (": " + str(detail) if detail else ""))

    # ---- load checkpoint + dataset through the same public paths as users -----
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = load_model(a.ckpt, device).eval()
    data, fams, keys = bench_fast.load_frozen(ROOT_DATA)

    cfg = ck.get("cfg", {})
    n_params = sum(p.numel() for p in model.parameters())
    check("checkpoint_contract",
          int(cfg.get("d", 0)) == 128 and int(cfg.get("layers", 0)) == 4
          and schema.STATIC_DIM == 15 and n_params == 1691911
          and int(cfg.get("stride", 1)) == STRIDE,
          "d=%s layers=%s static_dim=%s params=%s stride=%s" % (
              cfg.get("d"), cfg.get("layers"), schema.STATIC_DIM, n_params,
              cfg.get("stride", 1)))

    # ---- frozen split: val only, no overlap with train ------------------------
    fz_keys = [tuple(k) for k in json.loads(FROZEN.read_text(encoding="utf-8"))["episodes"]]
    fz_val = all(90 <= _split_bucket(f, s) < 95 for f, s in fz_keys)
    unique = len(set(fz_keys)) == len(fz_keys) == 72
    check("frozen_split_is_held_out", bool(fz_val and unique),
          "n=%d, all val bucket 90-94 (train is 0-89): %s" % (len(fz_keys), fz_val))

    # ---- shapes, finiteness, static lock, unit quaternions --------------------
    idx = list(range(8))
    steps30 = 30 // STRIDE
    b30 = _make_batch(data, idx, 0, 30, STRIDE, device)
    with torch.no_grad():
        out30 = model.rollout(b30, steps30, teacher_prob=0.0)
    pos, quat = out30["pos"], out30["quat"]
    finite = all(bool(torch.isfinite(out30[k]).all()) for k in
                 ("pos", "quat", "linvel", "angvel", "dv", "contact_logit"))
    qn = quat.norm(dim=-1)
    valid = b30["entity_mask"]
    qn_err = float((qn[valid.unsqueeze(1).expand_as(qn)] - 1.0).abs().max())
    static = b30["static"][..., schema.S_TYPE.start + 1] > 0.5
    sm = static[:, None, :, None]
    static_pos_err = float(((pos - b30["pos"][:, 0, None]) .abs() * sm).max())
    static_quat_err = float(((quat - b30["quat"][:, 0, None]).abs() * sm).max())
    static_vel = float((out30["linvel"] * sm).abs().max())
    check("rollout_shapes_finite", finite and pos.shape == (8, steps30, 32, 3),
          "shape=%s finite=%s" % (tuple(pos.shape), finite))
    check("unit_quaternions", qn_err < 1e-4, "max |norm-1| = %.2e" % qn_err)
    check("static_bodies_locked",
          static_pos_err == 0.0 and static_quat_err == 0.0 and static_vel < 1e-6,
          "pos=%.1e quat=%.1e linvel=%.1e" % (static_pos_err, static_quat_err, static_vel))

    # ---- determinism ----------------------------------------------------------
    with torch.no_grad():
        out30b = model.rollout(b30, steps30, teacher_prob=0.0)
    same = all(torch.equal(out30[k], out30b[k]) for k in ("pos", "quat", "linvel", "angvel"))
    check("rollout_deterministic", same, "exact bitwise equality on repeated call")

    # ---- teacher-forced rollout must equal forward_window ---------------------
    steps10 = 10 // STRIDE
    b10 = _make_batch(data, list(range(4)), 0, 10, STRIDE, device)
    with torch.no_grad():
        fw = model.forward_window(b10)
        ro_tf = model.rollout(b10, steps10, teacher_prob=1.0, noise_std=0.0)
    tf_err = float((fw["pos"][:, :steps10] - ro_tf["pos"]).abs().max())
    check("teacher_forcing_equivalence", tf_err < 1e-4, "max pos diff %.2e" % tf_err)

    # ---- masked slots do not leak (padding invariance) ------------------------
    # NB: dropping a *valid* entity changes the physical scene itself and must
    # change the other bodies' predictions.  The right invariance is: changing
    # or adding masked padding slots must not change valid-entity outputs.
    b1 = _make_batch(data, list(range(4)), 0, STRIDE, STRIDE, device)
    keep = b1["entity_mask"].clone()
    b1b = {k: v.clone() for k, v in b1.items()}
    pad = ~keep
    for key in ("pos", "linvel", "angvel"):
        b1b[key][:, 0][pad] = 123.0
    b1b["quat"][:, 0][pad] = 0.0
    b1b["quat"][:, 0][pad, 0] = 1.0
    b1b["action"][:, 0][pad] = 999.0
    with torch.no_grad():
        o1 = model(b1["static"], b1["pos"][:, 0], b1["quat"][:, 0], b1["linvel"][:, 0],
                   b1["angvel"][:, 0], b1["action"][:, 0], b1["glob"][:, 0], b1["entity_mask"])
        o1b = model(b1b["static"], b1b["pos"][:, 0], b1b["quat"][:, 0], b1b["linvel"][:, 0],
                    b1b["angvel"][:, 0], b1b["action"][:, 0], b1b["glob"][:, 0], keep)
    pad_err = 0.0
    kk = keep[..., None]
    for key in ("pos", "quat", "linvel", "angvel", "dv", "dw"):
        pad_err = max(pad_err, float(((o1[key] - o1b[key]).abs() * kk).max()))
    check("masked_slots_do_not_leak", pad_err == 0.0,
          "max diff on valid entities after corrupting masked padding %.2e" % pad_err)

    # ---- permutation equivariance --------------------------------------------
    rng2 = np.random.default_rng(7)
    perm = torch.from_numpy(rng2.permutation(32)).to(device)
    inv = torch.argsort(perm)
    with torch.no_grad():
        o_perm = model(b1["static"][:, perm], b1["pos"][:, 0][:, perm], b1["quat"][:, 0][:, perm],
                       b1["linvel"][:, 0][:, perm], b1["angvel"][:, 0][:, perm],
                       b1["action"][:, 0][:, perm], b1["glob"][:, 0],
                       b1["entity_mask"][:, perm])
    perm_err = 0.0
    for key in ("pos", "quat", "linvel", "angvel", "dv", "dw"):
        # undo perm: result order is perm[0], perm[1], ... -> original order via inv
        perm_err = max(perm_err, float((o_perm[key][:, inv] - o1[key]).abs().max()))
    check("permutation_equivariance", perm_err < 2e-4, "max diff after unpermute %.2e" % perm_err)

    # ---- no future-state leakage in free rollout ------------------------------
    steps12 = 12 // STRIDE
    b12 = _make_batch(data, list(range(4)), 0, 12, STRIDE, device)
    b12_bad = {k: v.clone() for k, v in b12.items()}
    for key in ("pos", "quat", "linvel", "angvel"):
        b12_bad[key][:, 1:] = torch.randn_like(b12_bad[key][:, 1:]) * 0.5
    b12_bad["quat"][:, 1:] = b12_bad["quat"][:, 1:] / b12_bad["quat"][:, 1:].norm(
        dim=-1, keepdim=True).clamp_min(1e-6)
    with torch.no_grad():
        f_clean = model.rollout(b12, steps12, teacher_prob=0.0)
        f_bad = model.rollout(b12_bad, steps12, teacher_prob=0.0)
    leak_err = max(float((f_clean[k] - f_bad[k]).abs().max())
                   for k in ("pos", "quat", "linvel", "angvel"))
    check("free_rollout_future_state_independence", leak_err == 0.0,
          "max diff after corrupting future states %.2e" % leak_err)

    # ---- action sensitivity on an in-distribution acted episode ---------------
    ai = int(np.argmax([float(np.abs(data["action"][i, :30]).max()) for i in range(len(fams))]))
    ba = _make_batch(data, [ai], 0, 30, STRIDE, device)
    ba0 = {k: v.clone() for k, v in ba.items()}
    ba0["action"].zero_()
    with torch.no_grad():
        oa = model.rollout(ba, steps30, teacher_prob=0.0)
        oa0 = model.rollout(ba0, steps30, teacher_prob=0.0)
    adiff = float((oa["pos"] - oa0["pos"]).norm(dim=-1).max())
    check("action_changes_prediction", adiff > 1e-4,
          "episode=%d max action=%.1f N, max pos diff=%.4f m" % (
              ai, float(ba["action"].abs().max()), adiff))

    # ---- fast slice reader equals a real npz load -----------------------------
    ep = next(ep for ep in
              json.loads((ROOT_DATA / "manifest.json").read_text(encoding="utf-8"))["episodes"]
              if (str(ep.get("family")), int(ep.get("seed", 0))) == fz_keys[0])
    shard = ROOT_DATA / f"shard_{int(ep['shard']):05d}.npz"
    row_ok = True
    with np.load(shard, allow_pickle=False) as d:
        for name in ("pos", "quat", "action", "static", "entity_mask"):
            full = np.asarray(d[name][int(ep["index"])])
            row = bench_fast.read_row(shard, name, int(ep["index"]))
            row_ok = row_ok and np.array_equal(full.astype(np.float32), row.astype(np.float32))
    check("fast_reader_matches_npz", row_ok, "5 arrays compared on %s:%s" % fz_keys[0])

    # ---- metric implementation agrees with a manual calculation --------------
    n_metric = min(6, steps30)
    pred = _arr(out30["pos"][:4, :n_metric])
    gt = _arr(b30["pos"][:4, 1:1 + n_metric])
    msk = _arr(b30["entity_mask"][:4])
    got = mpjpe_m(pred, gt, msk)
    m3 = np.broadcast_to(msk[:, None, :], pred.shape[:3])
    e = np.linalg.norm(pred - gt, axis=-1)
    manual = float((e * m3).sum() / m3.sum())
    check("metric_manual_equivalence", abs(got - manual) < 1e-9,
          "mpjpe_m=%.8f manual=%.8f" % (got, manual))

    # ---- benchmark reproducibility against frozen JSON ------------------------
    bench = bench_fast.bench(a.ckpt, data, fams, keys, 120, 3, device,
                             model_stride=STRIDE, metric_stride=METRIC_STRIDE)
    stored_map = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
    stored = stored_map.get(str(a.ckpt)) or next(iter(stored_map.values()))
    bench_same = all(bench["h%d_cm" % h] == stored["h%d_cm" % h]
                     for h in (6, 24, 60, 120))
    per_same = all(
        all(bench["per_episode"][k]["h%d_cm" % h] == stored["per_episode"][k]["h%d_cm" % h]
            for h in (6, 24, 60, 120))
        for k in bench["per_episode"])
    check("benchmark_reproducible_from_frozen_json", bench_same and per_same,
          "all 72 per-episode values match stored JSON: %s" % per_same)
    metrics["benchmark"] = {
        "protocol": ("72 frozen episodes x 3 windows, horizon=120 early-window, "
                     f"model_stride={STRIDE}, metric_stride={METRIC_STRIDE}"),
        **{k: bench[k] for k in ("h6_cm", "h24_cm", "h60_cm", "h120_cm", "by_family")},
    }
    # bootstrap 95% CI for the headline h60 from per-episode means
    ep60 = np.array([v["h60_cm"] for v in bench["per_episode"].values()])
    rngb = np.random.default_rng(0)
    bs = ep60[rngb.integers(0, len(ep60), size=(10000, len(ep60)))].mean(axis=1)
    metrics["benchmark"]["h60_ci95_cm"] = [round(float(x), 3) for x in
                                           np.percentile(bs, [2.5, 97.5])]

    # ---- independent held-out audit set (val, excluding the frozen 72) -------
    audit = None
    if a.audit:
        audit_keys = _pick_audit_keys(ROOT_DATA / "manifest.json", n_per_family=6)
        audit_data = _load_episode_arrays(ROOT_DATA, audit_keys)
        audit_fams = [k[0] for k in audit_keys]
        audit = bench_fast.bench(a.ckpt, audit_data, audit_fams, audit_keys, 120, 3,
                                 device, model_stride=STRIDE, metric_stride=METRIC_STRIDE)
        (ROOT / "runs/heldout_audit.json").write_text(
            json.dumps({"ckpt": a.ckpt, "protocol": f"6 per family x 17 families, val, frozen-72 excluded; 3 windows, horizon=120; model_stride={STRIDE}, metric_stride={METRIC_STRIDE}",
                        **audit}, indent=1), encoding="utf-8")
        core6 = {"freefall", "collision", "stack", "scatter", "ramp", "pile"}
        core_eps = [v for k, v in audit["per_episode"].items() if v["family"] in core6]
        other_eps = [v for k, v in audit["per_episode"].items() if v["family"] not in core6]
        metrics["heldout_audit"] = {
            "protocol": f"6 new val episodes per family x 17 families (frozen 72 excluded); 3 windows, horizon=120; model_stride={STRIDE}, metric_stride={METRIC_STRIDE}",
            "n_scenes": audit["n_scenes"], "n_windows": audit["n_windows"],
            **{k: audit[k] for k in ("h6_cm", "h24_cm", "h60_cm", "h120_cm", "by_family")},
            "core6_h60_cm": round(float(np.mean([v["h60_cm"] for v in core_eps])), 3),
            "other11_h60_cm": round(float(np.mean([v["h60_cm"] for v in other_eps])), 3),
        }
        a_ep = np.array([v["h60_cm"] for v in audit["per_episode"].values()])
        a_bs = a_ep[rngb.integers(0, len(a_ep), size=(10000, len(a_ep)))].mean(axis=1)
        metrics["heldout_audit"]["h60_ci95_cm"] = [round(float(x), 3) for x in
                                                  np.percentile(a_bs, [2.5, 97.5])]
        check("heldout_audit_completed", audit["n_scenes"] > 72,
              "%d scenes, h60=%.3f cm (frozen=%.3f)" % (
                  audit["n_scenes"], audit["h60_cm"], bench["h60_cm"]))

    # ---- explicit OOD boundary probes (reported, NOT a pass/fail gate) --------
    ood = {}
    try:
        from vwmodel.api import WorldModel as ApiWorld
        w = ApiWorld.load(a.ckpt, device)
        steps_1s = 60 // STRIDE
        cases = []
        for z0 in (5.0, 20.0):
            scene = w.new_scene([
                dict(type="static", shape="box", half=(5.0, 5.0, 0.05), pos=(0.0, 0.0, -0.05)),
                dict(type="dynamic", shape="box", half=(0.1, 0.1, 0.1), mass=1.0,
                     friction=0.5, restitution=0.2, pos=(0.0, 0.0, z0)),
            ])
            oo = w.rollout(scene, steps=steps_1s)
            pred_z = float(oo["pos"][0][-1, 1, 2])
            analytic_z = z0 - 0.5 * 9.81 * 1.0      # free fall, before ground collision
            cases.append({"z0_m": z0, "predicted_z_m": round(pred_z, 3),
                          "analytic_freefall_z_m": round(analytic_z, 3),
                          "predicted_drop_m": round(z0 - pred_z, 3),
                          "analytic_drop_m": round(z0 - analytic_z, 3)})
        ood = {"probe": "single box free-fall in open space for 1 s (only 2 entities; outside the 10-30-object training distribution)",
               "cases": cases,
               "verdict": "These finite probes do not establish OOD correctness; the model is only validated inside the training distribution."}
    except Exception as exc:  # pragma: no cover
        ood = {"error": repr(exc)}

    # ---- assemble -------------------------------------------------------------
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    report = {
        "date": date.today().isoformat(), "ckpt": str(a.ckpt),
        "model_stride": STRIDE, "metric_stride": METRIC_STRIDE,
        "ckpt_sha256": hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest(),
        "params": n_params,
        "scope": "Verification is domain-scoped: hard contract checks + held-out statistical accuracy; "
                 "no finite test can prove universal correctness of a learned approximate simulator.",
        "checks": checks, "n_fail": n_fail, "all_pass": n_fail == 0,
        "metrics": metrics, "ood_probe": ood,
    }
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# ENTIA 模型验证报告", "",
        "> 结论先行：**没有“对任意场景都正确”的神经网络世界模型；不能证明这种意义下的‘完全正确’。**",
        "> 本报告把“正确”拆成可验证的三层：硬契约（必须全部通过）、独立留出集上的统计精度（带置信区间）、",
        "> 明确列出的分布外失效边界。下面所有数字都从当前 checkpoint 和本地数据重新算出。", "",
        f"- 日期：{report['date']}",
        f"- Checkpoint：`{a.ckpt}`",
        f"- SHA-256：`{report['ckpt_sha256']}`",
        f"- 参数：{n_params:,}",
        f"- 硬契约：**{len(checks) - n_fail}/{len(checks)} PASS**", "",
        "## 1. 硬契约（逐项通过/失败）", "",
        "| 检查 | 结果 | 说明 |", "|---|---|---|",
    ]
    for c in checks:
        lines.append(f"| {c['name']} | **{c['status']}** | {c['detail']} |")
    b = metrics["benchmark"]
    lines += ["", "## 2. 冻结基准的统计精度", "",
              f"72 个冻结场景（全部在 val 划分，且不在 train 划分） × 3 个固定窗口，horizon=120 early-window，"
              f"model_stride={STRIDE}、metric_stride={METRIC_STRIDE}：", "",
              "| h6 | h24 | h60 | h120 |", "|---:|---:|---:|---:|",
              f"| {b['h6_cm']} cm | {b['h24_cm']} cm | {b['h60_cm']} cm | {b['h120_cm']} cm |", "",
              f"h60 的 72 场景 bootstrap 95% CI：**{b.get('h60_ci95_cm')} cm**。", "",
              "分族 h60 / h120：", "",
              "| 族 | h60 | h120 |", "|---|---:|---:|"]
    for fam, row in b["by_family"].items():
        lines.append(f"| {fam} | {row['h60_cm']} | {row['h120_cm']} |")
    if "heldout_audit" in metrics:
        u = metrics["heldout_audit"]
        lines += ["", "## 3. 独立留出审计集（防止只对 72 个冻结场景过拟合）", "",
                  "从 val 中重新选 17 个家族各 6 集（102 集，排除冻结 72 集），同样 3 窗口、horizon=120：", "",
                  "| h6 | h24 | h60 | h120 |", "|---:|---:|---:|---:|",
                  f"| {u['h6_cm']} cm | {u['h24_cm']} cm | {u['h60_cm']} cm | {u['h120_cm']} cm |", "",
                  f"其中原 6 个核心族 h60 = **{u['core6_h60_cm']} cm**，其他 11 个族 h60 = **{u['other11_h60_cm']} cm**；"
                  f"h60 的 102 集 bootstrap 95% CI：**{u.get('h60_ci95_cm')} cm**。", "",
                  f"**重要：审计集误差（{u['h60_cm']} cm）与冻结 72 集（{b['h60_cm']} cm）不同。** 说明冻结基准只是特定子集；",
                  f"以后对外要同时报‘冻结基准 h60={b['h60_cm']}’与‘独立审计集 h60={u['h60_cm']}’，不能把冻结值当作所有场景的期望精度。"]
    lines += ["", "## 4. 分布外（OOD）边界探针（不是通过/失败门禁）", "",
              f"- 探针：{ood.get('probe', ood)}"]
    for c in ood.get("cases", []):
        lines.append(f"- 从 z={c['z0_m']} m 下落 1 s：预测 z={c['predicted_z_m']} m（下降 {c['predicted_drop_m']} m），"
                     f"解析自由落体 z={c['analytic_freefall_z_m']} m（下降 {c['analytic_drop_m']} m）")
    lines += [f"- 结论：{ood.get('verdict', 'NA')}", "",
              "### 适用范围（必须同时写进使用说明）", "",
              "- 只在训练分布内（10–30 个物体、常见场景族、60 Hz、训练动作范围）做 rollout 预测；",
              "- 不能当通用物理引擎；少数合成探针通过 ≠ OOD 正确，极端推力/速度/未见形状未经验证；",
              f"- 2 秒误差会因接触序列混沌而快速增长：本 checkpoint 冻结基准 h60={b['h60_cm']} cm、h120={b['h120_cm']} cm，"
              "不能用于高精度绝对落点，只适合短视界/相对分支排序。", "",
              "## 5. 如何复现", "", "```powershell",
              "$env:PYTHONPATH = (Get-Location).Path",
              f".venv\\Scripts\\python.exe tools\\verify_model.py --ckpt {a.ckpt} --stride {STRIDE}"
              + (f" --metric-stride {METRIC_STRIDE}" if METRIC_STRIDE != STRIDE else "")
              + (" --no-audit" if not a.audit else ""), "```", "",
              "同时运行：`.venv\\Scripts\\python.exe -m pytest -q`（29 项单元测试）。"]
    Path(a.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWROTE", a.json, "and", a.md, "| failures:", n_fail)


if __name__ == "__main__":
    main()
