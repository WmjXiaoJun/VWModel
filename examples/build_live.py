"""Build the interactive demo page (self-contained, videos embedded)."""
import base64
import json
import os

OUT = "out/showcase2"

DATA = [
    dict(key="0.2", label="0.2x", true=1.28, pred=1.20, err=8.7, cap="轻推"),
    dict(key="0.5", label="0.5x", true=2.27, pred=2.16, err=11.1, cap="模型选中"),
    dict(key="1.0", label="1.0x", true=4.46, pred=3.91, err=55.9, cap="推过头"),
    dict(key="2.0", label="2.0x", true=8.86, pred=7.84, err=112.3, cap="发散"),
    dict(key="3.0", label="3.0x", true=13.31, pred=11.83, err=155.9, cap="超包线"),
]
TARGET = 2.5


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


for d in DATA:
    d["video"] = "data:video/mp4;base64," + b64(os.path.join(OUT, "branch_" + d["key"] + "_hud.mp4"))

payload = json.dumps(DATA, ensure_ascii=False)

CSS = """
:root{--bg:#070a11;--card:#101725;--line:#1e2b42;--fg:#eaf0ff;--dim:#8ba2c8;
--blue:#4a7fd4;--orange:#d9822b;--accent:#5aa9ff;--good:#7ddc9b}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1000px 520px at 15% -10%,#15223a 0%,var(--bg) 60%);
color:var(--fg);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{padding:40px 5vw 8px;display:flex;align-items:baseline;gap:18px;flex-wrap:wrap}
h1{margin:0;font-size:40px;letter-spacing:3px}
h1 span{color:var(--accent)}
.tag{color:var(--dim);font-size:14px}
.wrap{display:grid;grid-template-columns:minmax(360px,1.25fr) minmax(320px,1fr);
gap:22px;padding:18px 5vw 40px}
@media(max-width:900px){.wrap{grid-template-columns:1fr}}
.player{background:var(--card);border:1px solid var(--line);border-radius:16px;overflow:hidden}
.player video{width:100%;display:block}
.panel{display:flex;flex-direction:column;gap:14px}
.btns{display:flex;gap:8px;flex-wrap:wrap}
button{background:#16202f;color:var(--fg);border:1px solid var(--line);border-radius:10px;
padding:10px 14px;font-size:14px;cursor:pointer;transition:.15s;text-align:left}
button:hover{border-color:var(--accent)}
button.on{background:#1d3355;border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px}
.kv{display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px dashed #1b263a;font-size:14px}
.kv:last-child{border-bottom:0}
.kv b{font-variant-numeric:tabular-nums}
.hint{color:var(--dim);font-size:12.5px;line-height:1.6;margin-top:6px}
.good{color:var(--good)} .warn{color:#ffb86b}
svg{width:100%;height:auto;display:block}
footer{padding:0 5vw 50px;color:var(--dim);font-size:12.5px;line-height:1.8}
"""

JS = """
const DATA = __PAYLOAD__;
const W = 520, H = 250, PL = 54, PR = 18, PT = 20, PB = 30;
const xmax = Math.max.apply(null, DATA.map(d => d.true)) * 1.08;
function px(v) { return PL + v / xmax * (W - PL - PR); }
function py(i) { return PT + (i + 0.5) * (H - PT - PB) / DATA.length; }
function chart(sel) {
  let s = '<svg viewBox="0 0 ' + W + ' ' + H + '">';
  const tx = px(2.5);
  s += '<line x1="' + tx + '" y1="' + PT + '" x2="' + tx + '" y2="' + (H - PB) +
       '" stroke="#7ddc9b" stroke-dasharray="6 4" opacity="0.75"/>';
  s += '<text x="' + (tx + 4) + '" y="' + (PT + 10) + '" fill="#7ddc9b" font-size="11">目标 2.5 m</text>';
  DATA.forEach((d, i) => {
    const y = py(i);
    s += '<text x="6" y="' + (y + 4) + '" fill="#6f86ab" font-size="11">' + d.label + '</text>';
    const on = i === sel;
    s += '<line x1="' + px(d.true) + '" y1="' + y + '" x2="' + px(d.pred) + '" y2="' + y +
         '" stroke="#33445f" stroke-width="2"/>';
    s += '<circle cx="' + px(d.true) + '" cy="' + y + '" r="' + (on ? 6 : 4) +
         '" fill="#4a7fd4" stroke="' + (on ? "#ffffff" : "none") + '" stroke-width="1.5"/>';
    s += '<rect x="' + (px(d.pred) - 4) + '" y="' + (y - 4) + '" width="8" height="8" fill="#d9822b"/>';
  });
  s += '<text x="' + PL + '" y="' + (H - 8) + '" fill="#8ba2c8" font-size="11">final x (m) →</text>';
  s += '</svg>';
  document.getElementById('chart').innerHTML = s;
}
function select(i) {
  const d = DATA[i];
  const v = document.getElementById('vid');
  v.src = d.video;
  v.play();
  document.querySelectorAll('button').forEach((b, k) => b.classList.toggle('on', k === i));
  document.getElementById('tval').textContent = d.true.toFixed(2) + ' m';
  document.getElementById('pval').textContent = d.pred.toFixed(2) + ' m';
  document.getElementById('eval').textContent = d.err.toFixed(1) + ' cm';
  const best = Math.abs(d.true - 2.5) === Math.min.apply(null, DATA.map(x => Math.abs(x.true - 2.5)));
  const pick = document.getElementById('pick');
  pick.textContent = best ? '✓ 这是最优解' : '不是最优（最优是 0.5x）';
  pick.className = best ? 'good' : 'warn';
  chart(i);
}
window.addEventListener('load', function () { select(1); });
""".replace("__PAYLOAD__", payload)

buttons = "".join(
    '<button onclick="select(' + str(i) + ')">' + d['label'] + '<br><small>' + d['cap'] + '</small></button>'
    for i, d in enumerate(DATA))

html = (
    '<!doctype html><meta charset="utf-8"><title>ENTIA — 交互演示</title>'
    + '<style>' + CSS + '</style>'
    + '<header><h1>ENTIA<span>.</span></h1>'
    + '<div class="tag">同一个场景，换一个推力，看模型怎么预测未来</div></header>'
    + '<div class="wrap"><div class="player">'
    + '<video id="vid" controls autoplay loop muted playsinline></video></div>'
    + '<div class="panel"><div class="btns">' + buttons + '</div>'
    + '<div class="card" id="chart"></div>'
    + '<div class="card">'
    + '<div class="kv"><span>真值终点</span><b id="tval">-</b></div>'
    + '<div class="kv"><span>模型预测</span><b id="pval">-</b></div>'
    + '<div class="kv"><span>终点误差</span><b id="eval">-</b></div>'
    + '<div class="kv"><span>是否最优</span><b id="pick">-</b></div>'
    + '<p class="hint">蓝点=MuJoCo 真值，橙方=模型预测，横线是两者差距。目标是让箱子停在 2.5 m（绿虚线）。</p>'
    + '</div></div></div>'
    + '<footer>模型 Huntian-1F（runs/stage2_f）· 场景 collision/100418 · 15 步 = 1 秒<br>'
    + '0.2–0.5x 误差 12 cm 内；1x 以上进入外推区，3x 时真值已超出训练分布（数据最大 20.2 m/s）。</footer>'
    + '<script>' + JS + '</script>')

path = os.path.join(OUT, "entia-live.html")
open(path, "w", encoding="utf-8").write(html)
print("wrote", path, "%.0f KB" % (os.path.getsize(path) / 1024))
