"""
Henon-Heiles 카오스 vs 규칙 케이스 비교 애니메이션 (HTML)
설정 F 범위에서 선택
"""
import numpy as np
from scipy.integrate import solve_ivp
import json

def henon_heiles(t, state, wx, wy, lam):
    x, y, vx, vy = state
    ax = -wx**2 * x - 2*lam*x*y
    ay = -wy**2 * y - lam*(x**2 - y**2)
    return [vx, vy, ax, ay]

def escape_energy(wx, wy, lam):
    V1 = wy**6 / (6 * lam**2)
    V2 = wx**4 * (3*wy**2 + wx**2) / (24 * lam**2)
    return min(V1, V2)

def potential(x0, y0, wx, wy, lam):
    return 0.5*(wx**2*x0**2 + wy**2*y0**2) + lam*(x0**2*y0 - y0**3/3)

# 설정 F 범위에서 규칙/카오스 케이스
cases = [
    {"wx":1.0, "wy":1.0, "lam":0.8, "x0":0.10, "y0":0.05, "label":"Regular (Low E)"},
    {"wx":1.0, "wy":1.0, "lam":1.0, "x0":0.25, "y0":0.15, "label":"Quasi-periodic (Mid E)"},
    {"wx":1.0, "wy":1.0, "lam":1.2, "x0":0.30, "y0":-0.20, "label":"Chaotic (High E)"},
]

T = 50; dt = 0.05
t_eval = np.arange(0, T+dt, dt)

all_data = []
for c in cases:
    state0 = [c["x0"], c["y0"], 0.0, 0.0]
    sol = solve_ivp(henon_heiles, (0, T), state0,
                    args=(c["wx"], c["wy"], c["lam"]),
                    method='DOP853', t_eval=t_eval, rtol=1e-12, atol=1e-14)
    
    E = potential(c["x0"], c["y0"], c["wx"], c["wy"], c["lam"])
    Ee = escape_energy(c["wx"], c["wy"], c["lam"])
    
    all_data.append({
        "label": c["label"],
        "x": sol.y[0].tolist(),
        "y": sol.y[1].tolist(),
        "t": sol.t.tolist(),
        "E": round(E, 5),
        "E_esc": round(Ee, 5),
        "ratio": round(E/Ee, 3),
        "params": f"wx={c['wx']}, wy={c['wy']}, lam={c['lam']}, x0={c['x0']}, y0={c['y0']}"
    })
    print(f"{c['label']}: E={E:.5f}, E_esc={Ee:.5f}, E/E_esc={E/Ee:.3f}, max|x|={np.max(np.abs(sol.y[0])):.3f}, max|y|={np.max(np.abs(sol.y[1])):.3f}")

# HTML 생성
html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Henon-Heiles Animation</title>
<style>
body { margin: 0; background: #1a1a2e; color: #e0e0e0; font-family: 'Segoe UI', sans-serif; }
.container { display: flex; flex-wrap: wrap; justify-content: center; gap: 20px; padding: 20px; }
.panel { background: #16213e; border-radius: 12px; padding: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.5); }
h1 { text-align: center; color: #e94560; margin: 15px 0 5px; font-size: 22px; }
h3 { text-align: center; color: #aaa; margin: 0 0 10px; font-size: 13px; }
canvas { border-radius: 8px; background: #0f0f1a; }
.info { font-size: 11px; color: #888; margin-top: 8px; line-height: 1.5; }
.info span { color: #e94560; font-weight: bold; }
.controls { text-align: center; margin: 10px 0; }
button { background: #e94560; color: white; border: none; padding: 8px 20px; border-radius: 6px;
         cursor: pointer; font-size: 14px; margin: 0 5px; }
button:hover { background: #c73e54; }
.time-display { color: #e94560; font-size: 16px; font-weight: bold; text-align: center; margin: 5px; }
</style>
</head>
<body>
<h1>Henon-Heiles: Regular vs Chaotic</h1>
<h3>Setting F: wx[1.0-1.3], wy[1.0-1.3], lam[0.8-1.2] | No escape cases</h3>
<div class="controls">
  <button onclick="toggleAnim()">Play / Pause</button>
  <button onclick="resetAnim()">Reset</button>
  <button onclick="changeSpeed(-1)">Slower</button>
  <button onclick="changeSpeed(1)">Faster</button>
</div>
<div class="time-display" id="timeDisp">t = 0.00</div>
<div class="container" id="panels"></div>

<script>
const DATA = """ + json.dumps(all_data) + """;

const W = 400, H = 400;
const canvases = [];
const ctxs = [];
let frame = 0;
let playing = true;
let speed = 2;
const totalFrames = DATA[0].x.length;

const container = document.getElementById('panels');
DATA.forEach((d, i) => {
    const panel = document.createElement('div');
    panel.className = 'panel';
    
    const canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    canvases.push(canvas);
    ctxs.push(canvas.getContext('2d'));
    
    const title = document.createElement('div');
    title.style.cssText = 'font-size:14px; font-weight:bold; color:#e94560; margin-bottom:5px; text-align:center;';
    title.textContent = d.label;
    
    const info = document.createElement('div');
    info.className = 'info';
    info.innerHTML = d.params + '<br>E = <span>' + d.E + '</span>, E_esc = <span>' + d.E_esc + 
                     '</span>, E/E_esc = <span>' + d.ratio + '</span>';
    
    panel.appendChild(title);
    panel.appendChild(canvas);
    panel.appendChild(info);
    container.appendChild(panel);
});

function mapX(x, scale) { return W/2 + x * scale; }
function mapY(y, scale) { return H/2 - y * scale; }

function drawFrame() {
    DATA.forEach((d, i) => {
        const ctx = ctxs[i];
        const xs = d.x, ys = d.y;
        
        // Auto scale
        let maxR = 0;
        for(let j=0; j<=frame && j<xs.length; j++){
            maxR = Math.max(maxR, Math.abs(xs[j]), Math.abs(ys[j]));
        }
        maxR = Math.max(maxR, 0.15);
        const scale = (W/2 - 30) / (maxR * 1.2);
        
        // Clear
        ctx.fillStyle = '#0f0f1a';
        ctx.fillRect(0, 0, W, H);
        
        // Grid
        ctx.strokeStyle = '#1a2a4a';
        ctx.lineWidth = 0.5;
        for(let g = -5; g <= 5; g++) {
            const gx = mapX(g * maxR * 0.25, scale);
            const gy = mapY(g * maxR * 0.25, scale);
            ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
        }
        
        // Axes
        ctx.strokeStyle = '#334';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(0, H/2); ctx.lineTo(W, H/2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(W/2, 0); ctx.lineTo(W/2, H); ctx.stroke();
        
        // Trail (fade)
        const trailLen = Math.min(frame, 300);
        const start = Math.max(0, frame - trailLen);
        for(let j = start; j < frame && j < xs.length-1; j++) {
            const alpha = 0.1 + 0.9 * (j - start) / trailLen;
            const hue = i === 0 ? 200 : (i === 1 ? 140 : 0);
            ctx.strokeStyle = 'hsla(' + hue + ',80%,60%,' + alpha + ')';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(mapX(xs[j], scale), mapY(ys[j], scale));
            ctx.lineTo(mapX(xs[j+1], scale), mapY(ys[j+1], scale));
            ctx.stroke();
        }
        
        // Current position (ball)
        if(frame < xs.length) {
            const cx = mapX(xs[frame], scale);
            const cy = mapY(ys[frame], scale);
            
            // Glow
            const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, 15);
            const hue = i === 0 ? 200 : (i === 1 ? 140 : 0);
            grad.addColorStop(0, 'hsla(' + hue + ',100%,70%,0.8)');
            grad.addColorStop(1, 'hsla(' + hue + ',100%,50%,0)');
            ctx.fillStyle = grad;
            ctx.beginPath(); ctx.arc(cx, cy, 15, 0, Math.PI*2); ctx.fill();
            
            // Ball
            ctx.fillStyle = 'hsl(' + hue + ',80%,60%)';
            ctx.beginPath(); ctx.arc(cx, cy, 5, 0, Math.PI*2); ctx.fill();
        }
        
        // Start marker
        ctx.fillStyle = '#fff';
        ctx.beginPath();
        ctx.arc(mapX(xs[0], scale), mapY(ys[0], scale), 3, 0, Math.PI*2);
        ctx.fill();
    });
    
    document.getElementById('timeDisp').textContent = 
        't = ' + (frame * 0.05).toFixed(2) + ' / 50.00';
}

function animate() {
    if(playing && frame < totalFrames - 1) {
        frame = Math.min(frame + speed, totalFrames - 1);
    }
    drawFrame();
    requestAnimationFrame(animate);
}

function toggleAnim() { playing = !playing; }
function resetAnim() { frame = 0; }
function changeSpeed(d) { speed = Math.max(1, Math.min(10, speed + d)); }

drawFrame();
animate();
</script>
</body>
</html>"""

save_path = r"c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\henon_animation.html"
with open(save_path, 'w', encoding='utf-8') as f:
    f.write(html)
print(f"\nHTML saved: {save_path}")
