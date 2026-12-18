"""Build the live results dashboard from the training-loop logs."""
from __future__ import annotations

import json
import os
from pathlib import Path

LOOP = Path("runs/loop")
OUT = Path("out/dashboard.html")

V10_START = 25_482      # corpus size when the v1.0 loop began
V11_START = 10_000      # v1.1 pipeline seed corpus

# ---------------------------------------------------------------- data ----


def load_cycles():
    recs = []
    seen = set()
    p = LOOP / "cycles.jsonl"
    if not p.exists():
        return recs
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        gates = r.get("gates") or {}
        if not gates:
            continue
        key = (r.get("cycle"), r.get("n_new"), gates.get("h60_mpjpe_cm"))
        if key in seen:
            continue
        seen.add(key)
        recs.append(r)
    return recs


def version_of(r):
    if r.get("schema"):
        return r["schema"]
    core = (r.get("core") or {}).get("h60_cm")
    # v1.1 cycles score ~16 cm on the frozen set, v1.0 cycles 13.5-15.2
    if core is not None and core > 15.5:
        return "1.1"
    return "1.0"


def annotate(recs):
    totals = {"1.0": V10_START, "1.1": V11_START}
    for r in recs:
        v = version_of(r)
        r["version"] = v
        totals[v] += int(r.get("n_new") or 0)
        r["data_total"] = totals[v]
    return recs


# --------------------------------------------------------------- charts ----


def line_chart(points, color, w=560, h=190, pad=(44, 14, 22, 34),
               y_label="", x_label="", target=None):
    """points: list of (x, y). Returns an SVG string."""
    if not points:
        return ""
    pl, pr, pt, pb = pad
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    span = y1 - y0
    y0 -= span * 0.12
    y1 += span * 0.12

    def px(v):
        return pl + (v - x0) / (x1 - x0) * (w - pl - pr)

    def py(v):
        return h - pb - (v - y0) / (y1 - y0) * (h - pt - pb)

    out = [f'<svg viewBox="0 0 {w} {h}" class="chart">']
    for i in range(4):
        gy = pt + i * (h - pt - pb) / 3
        gv = y1 - i * (y1 - y0) / 3
        out.append(f'<line x1="{pl}" y1="{gy:.1f}" x2="{w - pr}" y2="{gy:.1f}" stroke="#1c2740"/>')
        out.append(f'<text x="6" y="{gy + 4:.1f}" fill="#6f86ab" font-size="10">{gv:.1f}</text>')
    if target is not None:
        ty = py(target)
        out.append(f'<line x1="{pl}" y1="{ty:.1f}" x2="{w - pr}" y2="{ty:.1f}" '
                   'stroke="#7ddc9b" stroke-dasharray="5 4" opacity="0.7"/>')
    pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
    out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
    for x, y in points:
        out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3" fill="{color}"/>')
    out.append(f'<text x="{pl}" y="{h - 8}" fill="#6f86ab" font-size="10">{x_label}</text>')
    out.append(f'<text x="{pl}" y="{pt - 6}" fill="#8ba2c8" font-size="10">{y_label}</text>')
    out.append("</svg>")
    return "".join(out)


# ----------------------------------------------------------------- html ----

CSS = """
:root{--bg:#070a11;--card:#101725;--line:#1e2b42;--fg:#eaf0ff;--dim:#8ba2c8;
--accent:#5aa9ff;--good:#7ddc9b;--warn:#ffb86b;--bad:#ff7a7a}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1100px 520px at 12% -10%,#15223a 0%,var(--bg) 62%);
color:var(--fg);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{padding:38px 5vw 10px}
h1{margin:0;font-size:36px;letter-spacing:2px}
h1 span{color:var(--accent)}
.sub{color:var(--dim);font-size:13px;margin-top:8px}
.wrap{padding:14px 5vw 40px}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 18px;min-width:150px}
.card b{display:block;font-size:24px;color:var(--accent)}
.card span{color:var(--dim);font-size:12px}
h2{font-size:20px;margin:26px 0 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px}
.panel h3{margin:2px 0 8px;font-size:14px;color:var(--dim);font-weight:500}
svg.chart{width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin-top:6px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--dim);font-weight:500;text-align:right}
td:first-child,th:first-child{text-align:left}
.ok{color:var(--good)} .no{color:var(--bad)} .dim{color:var(--dim)}
.tag{display:inline-block;padding:1px 7px;border-radius:20px;font-size:11px;background:#1d2c45}
footer{padding:10px 5vw 60px;color:var(--dim);font-size:12.5px;line-height:1.9}
code{background:#0f1524;padding:1px 5px;border-radius:5px}
"""


def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def build():
    recs = annotate(load_cycles())
    v11 = [r for r in recs if r["version"] == "1.1"]
    v10 = [r for r in recs if r["version"] == "1.0"]

    def best_of(rs, key):
        rs = [r for r in rs if r.get("gates", {}).get(key) is not None]
        return min(rs, key=lambda r: r["gates"][key]) if key.endswith("_cm") else (
            max(rs, key=lambda r: r["gates"][key]) if rs else None)

    all_gates = [r for r in recs if r.get("gates")]
    best_h60 = min(all_gates, key=lambda r: r["gates"]["h60_mpjpe_cm"]) if all_gates else None
    best_sh = max(all_gates, key=lambda r: r["gates"]["stable_horizon"]) if all_gates else None

    cards = f"""
    <div class="card"><b>{len(recs)}</b><span>已跑训练轮次</span></div>
    <div class="card"><b>{best_h60["gates"]["h60_mpjpe_cm"]:.2f} cm</b><span>最好 h60（v{best_h60["version"]} 第 {best_h60["cycle"]} 轮）</span></div>
    <div class="card"><b>{int(best_sh["gates"]["stable_horizon"])}</b><span>最长稳定视界（帧）</span></div>
    <div class="card"><b>{recs[-1]["data_total"]:,}</b><span>最新累计语料（集）</span></div>
    """

    charts = []
    for label, key, color, target, better in (
            ("h60 滚动误差（越低越好）", "h60_mpjpe_cm", "#d9822b", 10.0, "low"),
            ("稳定视界（越高越好）", "stable_horizon", "#5aa9ff", 90.0, "high"),
            ("单步 MPJPE（mm）", "single_step_mpjpe_mm", "#7ddc9b", 5.0, "low")):
        pts10 = [(r["data_total"], r["gates"][key]) for r in v10
                 if r.get("gates", {}).get(key) is not None]
        pts11 = [(r["data_total"], r["gates"][key]) for r in v11
                 if r.get("gates", {}).get(key) is not None]
        if not pts10 and not pts11:
            continue
        merged = pts10 + pts11
        svg = line_chart(merged, color, y_label=label, x_label="累计语料（集）", target=target)
        charts.append(f'<div class="panel"><h3>{label}</h3>{svg}</div>')

    core_pts = [(r["data_total"], r["core"]["h60_cm"]) for r in recs
                if r.get("core", {}).get("h60_cm")]
    if core_pts:
        svg = line_chart(core_pts, "#c084fc", y_label="冻结基准 h60（cm）",
                         x_label="累计语料（集）")
        charts.append(f'<div class="panel"><h3>冻结基准 h60（72 个固定场景，跨轮可比的唯一指标）</h3>{svg}</div>')

    rows = []
    for r in recs:
        g = r.get("gates", {})
        ok = g.get("stable_horizon", 0) > 90 and g.get("h60_mpjpe_cm", 99) < 10
        cls = "ok" if r.get("all_pass") else "no"
        rows.append(
            f"<tr><td>v{r['version']} #{r.get('cycle')}</td>"
            f"<td>{int(r.get('n_new') or 0):,}</td><td>{r['data_total']:,}</td>"
            f"<td>{fmt(g.get('single_step_mpjpe_mm'))}</td>"
            f"<td>{fmt(g.get('h6_mpjpe_cm'),3)}</td>"
            f"<td>{fmt(g.get('h60_mpjpe_cm'),2)}</td>"
            f"<td>{int(g.get('stable_horizon') or 0)}</td>"
            f"<td>{fmt(g.get('contact_f1'),3)}</td>"
            f"<td>{fmt(g.get('counterfactual_rho'),3)}</td>"
            f"<td>{fmt((r.get('core') or {}).get('h60_cm'),2)}</td>"
            f'<td class="{cls}">{"PASS" if r.get("all_pass") else "FAIL"}</td></tr>')

    table = f"""
    <table><tr><th>版本/轮次</th><th>新增</th><th>累计</th><th>单步 mm</th><th>h6 cm</th>
    <th>h60 cm</th><th>稳定视界</th><th>接触 F1</th><th>反事实 ρ</th><th>冻结基准</th><th>结果</th></tr>
    {"".join(rows)}</table>"""

    html = f"""<!doctype html><meta charset="utf-8">
    <title>ENTIA — 训练看板</title><style>{CSS}</style>
    <header><h1>ENTIA<span>.</span> 训练看板</h1>
    <div class="sub">每一轮训练的验收数据、冻结基准与算法对比依据（自动生成，随训练更新）</div></header>
    <div class="wrap"><div class="cards">{cards}</div>
    <h2>趋势</h2><div class="grid">{"".join(charts)}</div>
    <h2>全部轮次</h2>{table}
    <h2>算法对比依据</h2>
    <div class="panel" style="margin-top:6px;line-height:1.9;font-size:13px">
      <b>1. 两个口径，缺一不可</b><br>
      <span class="dim">正式验收</span>：按设计文档 9.2 的七项指标，在当前全量 val 集上测。<br>
      <span class="dim">冻结基准</span>：72 个固定场景（只用最初 6 个场景族），跨轮次永远同一套题。<br>
      为什么需要两个：新场景族不断进入 val 集，正式验收的难度会漂移；只有冻结基准能回答"模型到底有没有进步"。
      <br><br><b>2. 七项指标怎么测</b><br>
      · 单步 MPJPE：teacher forcing 下一次前向的逐实体位置误差（mm）<br>
      · h6 / h60：自回归推演 6 / 60 帧后的平均位置误差（cm）<br>
      · 稳定视界：误差突破 10 cm 之前的帧数（越大越好，门槛 90）<br>
      · 接触 F1：预测接触矩阵与几何真值的 F1（门槛 0.85）<br>
      · 反事实 ρ：同初态改单参数（质量/摩擦/恢复系数/重力）后，预测差异与真值差异的 Spearman<br>
      · N 泛化：20–28 体场景相对 12–20 体的误差增幅（门槛 +30%）
      <br><br><b>3. 已知偏差（读表时必须考虑）</b><br>
      · <span class="warn">采样方差</span>：同一 checkpoint 在 n_batches=12 与 20 下，稳定视界可差 20 帧以上（84↔112 实测）<br>
      · <span class="warn">测试集漂移</span>：每加一个场景族，val 变难，h60 会"假性上升"<br>
      · <span class="warn">keep-best 策略</span>：只有综合分（稳定视界 − h60）超过历史最优才替换，FAIL 的轮次不会污染模型链<br>
      · 场景 1 秒内位移 &lt;0.3 m 时误差约 5 cm；&gt;3 m 时约 26 cm，绝对落点不可用于精确预测
      <br><br><b>4. 历史实验结论（负结果也保留）</b><br>
      · 加大模型 5.6M、EMA 单独、模型汤、重力先验、floor 投影 —— 均无收益<br>
      · stride 2/4：自回归步数是误差放大器，stride=4 使 h60 从 19.7 → 3.58 cm<br>
      · 解析力项 F/m 需配合正确质量解码与 dt 缩放，否则网络会反向抵消（曾预测出负速度）<br>
      · 接触冲量层原型：单元测试通过，真实堆叠场景发散（法线退化 + 无热启动），判定需重写求解器
    </div></div>
    <footer>数据来源：runs/loop/cycles.jsonl · runs/*_gate*.json · 每轮 core_bench。
    重新生成：<code>python examples/build_dashboard.py</code></footer>"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print("wrote", OUT, "%.0f KB" % (OUT.stat().st_size / 1024), "cycles", len(recs))


if __name__ == "__main__":
    build()
