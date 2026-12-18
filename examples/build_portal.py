"""One self-contained portal: demos, interactive branches, training board, method notes.

Everything is embedded (videos as base64, charts as inline SVG) so the file works
from any location with no server and no sibling files.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

OUT = Path("out/showcase2")
PORTAL = OUT / "entia-demo.html"
LOOP = Path("runs/loop")

V10_START = 25_482
V11_START = 10_000

BRANCHES = [
    dict(key="0.2", label="0.2x", true=1.28, pred=1.20, err=8.7, cap="轻推"),
    dict(key="0.5", label="0.5x", true=2.27, pred=2.16, err=11.1, cap="模型选中"),
    dict(key="1.0", label="1.0x", true=4.46, pred=3.91, err=55.9, cap="推过头"),
    dict(key="2.0", label="2.0x", true=8.86, pred=7.84, err=112.3, cap="发散"),
    dict(key="3.0", label="3.0x", true=13.31, pred=11.83, err=155.9, cap="超包线"),
]
TARGET = 2.5


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def videos() -> dict:
    """name -> data URI for every mp4 we have a HUD version of."""
    out = {}
    for p in sorted(OUT.glob("*_hud.mp4")):
        out[p.name[:-8]] = "data:video/mp4;base64," + b64(p)
    return out


def cycles() -> list:
    recs, seen = [], set()
    p = LOOP / "cycles.jsonl"
    if not p.exists():
        return recs
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        g = r.get("gates") or {}
        if not g:
            continue
        key = (r.get("cycle"), r.get("n_new"), g.get("h60_mpjpe_cm"))
        if key in seen:
            continue
        seen.add(key)
        core = (r.get("core") or {}).get("h60_cm")
        ver = r.get("schema") or ("1.1" if (core or 0) > 15.5 else "1.0")
        r["version"] = ver
        recs.append(r)
    totals = {"1.0": V10_START, "1.1": V11_START}
    for r in recs:
        totals[r["version"]] += int(r.get("n_new") or 0)
        r["data_total"] = totals[r["version"]]
    return recs


def line_svg(points, color, w=520, h=170, target=None, pad=(46, 10, 18, 30)):
    if not points:
        return ""
    pl, pr, pt, pb = pad
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    x1 = x1 if x1 > x0 else x0 + 1
    span = (y1 - y0) or 1.0
    y0 -= span * 0.15
    y1 += span * 0.15

    def px(v):
        return pl + (v - x0) / (x1 - x0) * (w - pl - pr)

    def py(v):
        return h - pb - (v - y0) / (y1 - y0) * (h - pt - pb)

    s = ['<svg viewBox="0 0 %d %d" class="chart">' % (w, h)]
    for i in range(4):
        gy = pt + i * (h - pt - pb) / 3
        gv = y1 - i * (y1 - y0) / 3
        s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#1c2740"/>'
                 % (pl, gy, w - pr, gy))
        s.append('<text x="4" y="%.1f" fill="#6f86ab" font-size="10">%.1f</text>'
                 % (gy + 4, gv))
    if target is not None:
        ty = py(target)
        s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#7ddc9b" '
                 'stroke-dasharray="5 4" opacity="0.65"/>' % (pl, ty, w - pr, ty))
    pts = " ".join("%.1f,%.1f" % (px(x), py(y)) for x, y in points)
    s.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"/>' % (pts, color))
    for x, y in points:
        s.append('<circle cx="%.1f" cy="%.1f" r="3" fill="%s"/>' % (px(x), py(y), color))
    s.append("</svg>")
    return "".join(s)


def main():
    vids = videos()
    recs = cycles()

    branch_js = []
    for b in BRANCHES:
        d = dict(b)
        d["video"] = vids.get("branch_" + b["key"], "")
        branch_js.append(d)

    gallery = []
    order = ("long_h30", "fam_stack", "fam_domino", "fam_billiards", "fam_furniture",
             "fam_scatter", "fam_pile", "branch_0.2", "branch_0.5", "branch_1.0",
             "branch_2.0", "branch_3.0")
    for name in order:
        if name in vids:
            gallery.append({"name": name, "src": vids[name]})
    for name in sorted(vids):
        if name not in order:
            gallery.append({"name": name, "src": vids[name]})

    def series(key, ver):
        out = []
        for r in recs:
            if r["version"] != ver:
                continue
            v = (r.get("gates") or {}).get(key)
            if v is not None:
                out.append((r["data_total"], v))
        return out

    charts = []
    for label, key, color, target in (
            ("h60 滚动误差（cm，越低越好）", "h60_mpjpe_cm", "#d9822b", 10.0),
            ("稳定视界（帧，越高越好）", "stable_horizon", "#5aa9ff", 90.0),
            ("单步 MPJPE（mm）", "single_step_mpjpe_mm", "#7ddc9b", 5.0)):
        pts = sorted(series(key, "1.0")) + sorted(series(key, "1.1"))
        if pts:
            charts.append((label, line_svg(pts, color, target=target)))
    core_pts = sorted((r["data_total"], r["core"]["h60_cm"]) for r in recs
                      if (r.get("core") or {}).get("h60_cm"))
    if core_pts:
        charts.append(("冻结基准 h60（72 个固定场景）",
                       line_svg(core_pts, "#c084fc")))

    rows = []
    for r in recs:
        g = r.get("gates") or {}
        cls = "ok" if r.get("all_pass") else "no"
        def num(key, spec):
            v = g.get(key)
            return "-" if v is None else spec % v

        core_h60 = (r.get("core") or {}).get("h60_cm")
        cells = [
            "v%s #%s" % (r["version"], r.get("cycle")),
            "{:,}".format(int(r.get("n_new") or 0)),
            "{:,}".format(r["data_total"]),
            num("single_step_mpjpe_mm", "%.2f"),
            num("h6_mpjpe_cm", "%.2f"),
            num("h60_mpjpe_cm", "%.2f"),
            num("stable_horizon", "%d"),
            num("contact_f1", "%.3f"),
            num("counterfactual_rho", "%.3f"),
            "-" if core_h60 is None else "%.2f" % core_h60,
        ]
        html_cells = "".join("<td>%s</td>" % c for c in cells)
        rows.append('<tr>%s<td class="%s">%s</td></tr>'
                    % (html_cells, cls, "PASS" if r.get("all_pass") else "FAIL"))

    best = min((r for r in recs if (r.get("gates") or {}).get("h60_mpjpe_cm")),
               key=lambda r: r["gates"]["h60_mpjpe_cm"], default=None)
    best_sh = max((r for r in recs if (r.get("gates") or {}).get("stable_horizon")),
                  key=lambda r: r["gates"]["stable_horizon"], default=None)

    CSS = """
:root{--bg:#070a11;--card:#101725;--line:#1e2b42;--fg:#eaf0ff;--dim:#8ba2c8;
--accent:#5aa9ff;--good:#7ddc9b;--warn:#ffb86b;--bad:#ff7a7a}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 560px at 14% -10%,#16233c 0%,var(--bg) 62%);
color:var(--fg);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{padding:34px 5vw 6px}
h1{margin:0;font-size:38px;letter-spacing:3px}
h1 span{color:var(--accent)}
.tagline{color:var(--dim);font-size:13px;margin-top:8px}
nav{display:flex;gap:8px;flex-wrap:wrap;padding:16px 5vw 0}
nav button{background:#131c2c;border:1px solid var(--line);color:var(--fg);
padding:9px 16px;border-radius:10px;cursor:pointer;font-size:14px}
nav button.on{background:#1d3355;border-color:var(--accent)}
main{padding:16px 5vw 50px}
section{display:none}
section.on{display:block}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin:4px 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;
padding:14px 18px;min-width:148px}
.card b{display:block;font-size:23px;color:var(--accent)}
.card span{color:var(--dim);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;
padding:12px 14px;margin-bottom:16px}
.panel h3{margin:2px 0 8px;font-size:13px;color:var(--dim);font-weight:500}
video{width:100%;display:block;border-radius:10px;background:#000}
.fig{margin:0}
.fig figcaption{padding:8px 2px 2px;color:var(--dim);font-size:12px}
.wide{display:grid;grid-template-columns:minmax(320px,1.3fr) minmax(300px,1fr);gap:18px}
@media(max-width:900px){.wide{grid-template-columns:1fr}}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.btns button{background:#16202f;border:1px solid var(--line);color:var(--fg);
padding:9px 13px;border-radius:9px;cursor:pointer;text-align:left;font-size:13px}
.btns button.on{background:#1d3355;border-color:var(--accent)}
.kv{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px dashed #1b263a;font-size:13px}
.kv:last-child{border-bottom:0}
svg.chart{width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:6px 7px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--dim);font-weight:500}
td:first-child,th:first-child{text-align:left}
.ok{color:var(--good)} .no{color:var(--bad)}
.note{color:var(--dim);font-size:12.5px;line-height:1.95}
.note b{color:var(--fg)}
code{background:#0f1524;padding:1px 5px;border-radius:5px}
"""

    JS = """
const VIDS = __VIDS__;
const BR = __BR__;
function tab(i){
  document.querySelectorAll('nav button').forEach((b,k)=>b.classList.toggle('on',k===i));
  document.querySelectorAll('section').forEach((s,k)=>s.classList.toggle('on',k===i));
  window.scrollTo({top:0,behavior:'smooth'});
}
function pick(i){
  const d = BR[i];
  const v = document.getElementById('pv');
  v.src = d.video; v.play();
  document.querySelectorAll('#bb button').forEach((b,k)=>b.classList.toggle('on',k===i));
  document.getElementById('t1').textContent = d.true.toFixed(2)+' m';
  document.getElementById('p1').textContent = d.pred.toFixed(2)+' m';
  document.getElementById('e1').textContent = d.err.toFixed(1)+' cm';
  const best = Math.abs(d.true-2.5) === Math.min.apply(null,BR.map(x=>Math.abs(x.true-2.5)));
  const el = document.getElementById('b1');
  el.textContent = best ? '✓ 最优解' : '非最优（最优 0.5x）';
  el.className = best ? 'ok' : '';
}
window.addEventListener('load', ()=>{
  document.querySelectorAll('video[data-v]').forEach(v=>{ v.src = VIDS[v.dataset.v]; });
  if (BR.length) pick(1);
});
"""

    js = (JS.replace("__VIDS__", json.dumps(vids))
            .replace("__BR__", json.dumps(branch_js, ensure_ascii=False)))

    buttons = "".join(
        '<button onclick="pick(%d)">%s<br><small>%s</small></button>' % (i, b["label"], b["cap"])
        for i, b in enumerate(BRANCHES))

    gallery_html = "".join(
        '<figure class="fig"><video data-v="%s" autoplay loop muted playsinline></video>'
        '<figcaption>%s</figcaption></figure>' % (g["name"], g["name"])
        for g in gallery)

    charts_html = "".join(
        '<h3>%s</h3>%s' % (label, svg) for label, svg in charts)

    table_html = (
        "<table><tr><th>版本/轮次</th><th>新增</th><th>累计</th><th>单步 mm</th>"
        "<th>h6 cm</th><th>h60 cm</th><th>稳定视界</th><th>接触 F1</th>"
        "<th>反事实 ρ</th><th>冻结基准</th><th>结果</th></tr>" + "".join(rows) + "</table>")

    cards = (
        '<div class="card"><b>%d</b><span>训练轮次</span></div>' % len(recs) +
        ('<div class="card"><b>%.2f cm</b><span>最好 h60（v%s #%s）</span></div>'
         % (best["gates"]["h60_mpjpe_cm"], best["version"], best["cycle"]) if best else "") +
        ('<div class="card"><b>%d</b><span>最长稳定视界</span></div>'
         % int(best_sh["gates"]["stable_horizon"]) if best_sh else "") +
        ('<div class="card"><b>%s</b><span>最新累计语料</span></div>'
         % "{:,}".format(recs[-1]["data_total"]) if recs else ""))

    html = (
        '<!doctype html><meta charset="utf-8"><title>ENTIA — 统一入口</title>'
        "<style>" + CSS + "</style>"
        "<header><h1>ENTIA<span>.</span></h1>"
        '<div class="tagline">实体向量世界模型 · 演示 / 交互 / 训练看板 统一入口</div></header>'
        '<nav><button class="on" onclick="tab(0)">概览</button>'
        '<button onclick="tab(1)">分支交互</button>'
        '<button onclick="tab(2)">场景演示</button>'
        '<button onclick="tab(3)">训练看板</button>'
        '<button onclick="tab(4)">方法与依据</button></nav>'
        "<main>"
        # ---- overview
        '<section class="on"><div class="cards">' + cards + "</div>"
        '<div class="panel note"><b>这个页面是什么</b><br>'
        "一个实体向量世界模型：把场景拆成一堆带质量/摩擦/形状的物件，"
        "预测它们下一秒去哪。输入是纯向量（无像素），输出也是纯向量，"
        "所以能反事实提问『如果这个箱子重一倍会怎样』。<br><br>"
        "<b>三个入口</b><br>"
        "· <b>分支交互</b>：同一个场景换不同推力，看模型会选哪个动作<br>"
        "· <b>场景演示</b>：堆叠、多米诺、密堆、长时推演的视频对照<br>"
        "· <b>训练看板</b>：每一轮的验收数据、冻结基准、算法对比依据</div>"
        '<div class="grid"><figure class="fig">'
        '<video data-v="long_h30" autoplay loop muted playsinline></video>'
        "<figcaption>2 秒自回归推演（蓝=MuJoCo 真值，橙=模型预测）</figcaption></figure>"
        '<figure class="fig">'
        '<video data-v="fam_stack" autoplay loop muted playsinline></video>'
        "<figcaption>堆叠塔被推倒：接触密集切换</figcaption></figure></div></section>"
        # ---- interactive
        '<section><div class="wide"><div>'
        '<video id="pv" controls autoplay loop muted playsinline></video></div>'
        '<div><div class="btns" id="bb">' + buttons + "</div>"
        '<div class="panel"><div class="kv"><span>真值终点</span><b id="t1">-</b></div>'
        '<div class="kv"><span>模型预测</span><b id="p1">-</b></div>'
        '<div class="kv"><span>终点误差</span><b id="e1">-</b></div>'
        '<div class="kv"><span>是否最优</span><b id="b1">-</b></div>'
        '<p class="note">目标是把箱子推到 2.5 m。蓝=真值，橙=预测。</p></div>'
        "</div></div></section>"
        # ---- gallery
        '<section><div class="grid">' + gallery_html + "</div></section>"
        # ---- board
        '<section><div class="cards">' + cards + "</div>"
        '<div class="panel">' + charts_html + "</div>"
        '<div class="panel"><h3>全部训练轮次</h3>' + table_html + "</div></section>"
        # ---- method
        '<section><div class="panel note">'
        "<b>1. 两个评测口径，缺一不可</b><br>"
        "<b>正式验收</b>：设计文档 9.2 的七项指标，在当前全量 val 集上测。<br>"
        "<b>冻结基准</b>：72 个固定场景（只用最初 6 个场景族），跨轮永远同一套题。<br>"
        "每加一个场景族，val 会变难，h60 会假性上升；只有冻结基准能回答"
        "『模型到底有没有进步』。<br><br>"
        "<b>2. 七项指标怎么测</b><br>"
        "· 单步 MPJPE：teacher forcing 下一次前向的逐实体位置误差（mm，门槛 5）<br>"
        "· h6 / h60：自回归 6 / 60 帧后的平均位置误差（cm，门槛 2 / 10）<br>"
        "· 稳定视界：误差突破 10 cm 之前的帧数（门槛 90）<br>"
        "· 接触 F1：预测接触矩阵 vs 几何真值（门槛 0.85）<br>"
        "· 反事实 ρ：同初态改单参数后，预测差异与真值差异的 Spearman（门槛 0.8）<br>"
        "· N 泛化：20–28 体相对 12–20 体的误差增幅（门槛 +30%）<br><br>"
        "<b>3. 读表必须考虑的偏差</b><br>"
        "· 采样方差：同一 checkpoint 在 n_batches=12 vs 20 下稳定视界可差 20 帧以上（实测 84↔112）<br>"
        "· 测试集漂移：每加场景族，h60 假性上升，不能跨版本直接比<br>"
        "· keep-best：只有综合分（稳定视界 − h60）超过历史最优才替换，FAIL 轮次不污染模型链<br>"
        "· 精度边界：场景 1 秒内位移 &lt;0.3 m 时误差约 5 cm，&gt;3 m 时约 26 cm<br><br>"
        "<b>4. 历史实验（负结果同样保留）</b><br>"
        "· 加大模型 5.6M / EMA 单独 / 模型汤 / 重力先验 / floor 投影 —— 均无收益<br>"
        "· stride=4：自回归步数是误差放大器，h60 19.7 → 3.58 cm<br>"
        "· 解析力项 F/m 需配合正确质量解码与 dt 缩放，否则网络反向抵消（曾预测出负速度）<br>"
        "· 接触冲量层原型：单元测试通过，真实堆叠发散（法线退化、无热启动），判定需重写求解器<br><br>"
        "<b>5. 数据保留说明</b><br>"
        "v1.0（3 形状）的原始轨迹与分片已清理以腾出磁盘（约 13 GB），"
        "其指标快照保留在 <code>runs/baseline_v10_snapshot.json</code>，模型权重仍在 <code>runs/loop/best</code>。<br>"
        "当前主线是 v1.1（4 形状：box / sphere / cylinder / capsule）。"
        "</div></section>"
        "</main>"
        "<script>" + js + "</script>")

    PORTAL.write_text(html, encoding="utf-8")
    print("wrote", PORTAL, "%.0f KB" % (PORTAL.stat().st_size / 1024),
          "| videos", len(vids), "| cycles", len(recs))


if __name__ == "__main__":
    main()
