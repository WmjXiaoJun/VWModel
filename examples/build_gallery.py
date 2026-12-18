"""Build a fully self-contained HTML gallery (videos embedded as base64)."""
from __future__ import annotations

import base64
import json
import os

OUT = "out/showcase2"
items = {i["name"]: i for i in json.load(open(os.path.join(OUT, "manifest.json"),
                                               encoding="utf-8"))}

RANK = [(0.2, 1.28, 1.20), (0.5, 2.27, 2.16), (1.0, 4.46, 3.91),
        (2.0, 8.86, 7.84), (3.0, 13.31, 11.83)]


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def card(name, title, desc, badge=""):
    vid = os.path.join(OUT, name + "_hud.mp4")
    frames = os.path.join(OUT, name + "_hud")
    poster = os.path.join(frames, sorted(os.listdir(frames))[0])
    src = "data:video/mp4;base64," + b64(vid)
    img = "data:image/png;base64," + b64(poster)
    err = items[name]["final_error_cm"]
    return (f"<figure class=\"card\">"
            f"<video src=\"{src}\" poster=\"{img}\" autoplay loop muted playsinline></video>"
            f"<figcaption><b>{title}</b><span class=\"badge\">{badge}</span>"
            f"<p>{desc}</p><code>终点误差 {err:.1f} cm</code></figcaption></figure>")


rows = "".join(
    f"<tr><td>{k:.1f}x</td><td>{t:.2f} m</td><td>{p:.2f} m</td>"
    f"<td>{abs(p-2.5):.2f}</td><td class=\"pick\">{abs(t-2.5):.2f}</td></tr>"
    for k, t, p in RANK)

CSS = """
:root{--bg:#080b12;--card:#111826;--line:#1f2c44;--fg:#eaf0ff;--dim:#8da3c9;
--blue:#4a7fd4;--orange:#d9822b;--accent:#5aa9ff}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1100px 560px at 18% -8%,#16233c 0%,var(--bg) 62%);
color:var(--fg);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{padding:54px 7vw 20px}
h1{font-size:52px;margin:0;letter-spacing:3px}
h1 span{color:var(--accent)}
.tag{color:var(--dim);font-size:17px;margin-top:10px}
.stats{display:flex;gap:14px;flex-wrap:wrap;padding:0 7vw 18px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;
padding:14px 20px;min-width:150px}
.stat b{display:block;font-size:28px;color:var(--accent)}
.stat span{color:var(--dim);font-size:12px}
section{padding:22px 7vw 8px}
h2{font-size:24px;margin:16px 0 4px}
.sub{color:var(--dim);margin:0 0 16px;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:18px}
.card{margin:0;background:var(--card);border:1px solid var(--line);border-radius:16px;
overflow:hidden}
.card video{width:100%;display:block;background:#000}
figcaption{padding:12px 15px 16px}
figcaption b{font-size:15px}
.badge{background:#1d2c45;color:var(--accent);font-size:11px;padding:2px 8px;
border-radius:20px;margin-left:6px}
figcaption p{color:var(--dim);font-size:12.5px;margin:7px 0;line-height:1.5}
code{color:#9fd0a0;font-size:12px}
table{border-collapse:collapse;width:100%;max-width:720px;margin:10px 0 22px}
th,td{text-align:left;padding:8px 11px;border-bottom:1px solid var(--line);font-size:13.5px}
th{color:var(--dim);font-weight:500}
.pick{color:#7ddc9b}
footer{padding:34px 7vw 64px;color:var(--dim);font-size:12.5px;line-height:1.9}
footer code{background:#0f1524;padding:2px 6px;border-radius:6px}
"""

html = f"""<!doctype html><meta charset="utf-8">
<title>ENTIA — 演示</title><style>{CSS}</style>
<header><h1>ENTIA<span>.</span></h1>
<div class="tag">实体向量世界模型 · 把场景拆成一堆物件，逐件推演它下一秒会去哪</div></header>
<div class="stats">
<div class="stat"><b>7/7</b><span>9.2 验收门槛</span></div>
<div class="stat"><b>1.01 mm</b><span>单步位置误差</span></div>
<div class="stat"><b>4.43 cm</b><span>1 秒推演误差</span></div>
<div class="stat"><b>92 帧</b><span>稳定视界</span></div>
<div class="stat"><b>0.963</b><span>反事实排序 ρ</span></div>
</div>
<section><h2>一、分支幻想：同一场景，不同推力</h2>
<p class="sub">蓝=MuJoCo 真值，橙=模型预测，同一相机同一时刻叠加。目标：把箱子停到 2.5 m。</p>
<table><tr><th>推力</th><th>真值终点</th><th>模型预测</th><th>模型误差</th><th>距目标</th></tr>
{rows}</table>
<div class="grid">
{card("branch_0.2", "弱推 0.2x", "轻推一下，几乎不动", "稳定区")}
{card("branch_0.5", "中推 0.5x", "模型选中这条：最接近 2.5 m", "★ 最优")}
{card("branch_1.0", "标准 1.0x", "推过头，模型开始低估", "边界")}
{card("branch_2.0", "猛推 2.0x", "大力出奇迹，轨迹发散", "超包线")}
</div></section>
<section><h2>二、长时推演与场景族</h2>
<p class="sub">2 秒自回归；堆叠、多米诺、密堆三种场景族。</p>
<div class="grid">
{card("long_h30", "2 秒推演", "30 步自回归，误差累积过程", "稳定区")}
{card("fam_stack", "堆叠塔", "被推倒的塔，接触密集切换", "稳定区")}
{card("fam_scatter", "多米诺", "链式碰撞，误差快速放大", "边界")}
{card("fam_pile", "密堆", "20 个物体挤在一起", "边界")}
</div></section>
<footer><b>能力边界</b><br>
场景 1 秒内位移 &lt;0.3 m：误差约 5 cm；0.3–1 m：11 cm；1–3 m：19 cm；&gt;3 m：26 cm。<br>
模型依赖训练分布，手工构造、与数据集差异过大的场景会明显偏慢。<br><br>
<b>复现</b><br><code>python examples/plan_demo.py</code> 分支排序对照<br>
<code>python examples/make_demos.py</code> 重新渲染<br>
<code>python examples/dress_videos.py</code> 叠加 HUD<br><br>
模型：Gewu-1F <code>runs/stage2_f</code>（分支）· Gewu-2 <code>runs/g2</code>（场景族）
</footer>"""

path = os.path.join(OUT, "entia-demo.html")
open(path, "w", encoding="utf-8").write(html)
print("wrote", path, "%.0f KB" % (os.path.getsize(path) / 1024))
