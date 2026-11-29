#!/usr/bin/env python3
"""训练实时网页监控：读 Gazebo 位姿，浏览器里看 BR/TR 实时轨迹。

在容器内启动：
    python3 tools/webview.py --port 8765
然后浏览器打开 http://<容器IP>:8765 。

它是只读的：不动 set_pose，不影响训练。
"""

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "br_sim"))
from br_sim import layout as L          # noqa: E402

STATE = {"t": 0.0, "br": [], "tr": [], "blue_br": [], "blue_tr": [],
         "b": {}, "score": 0, "counts": {}, "top_red": {}}
LOCK = threading.Lock()

PTS = {"L1": {0: 10, 1: 20, 2: 40}, "L2": {0: 20, 1: 40, 2: 80}}


def tower_state(blocks, top_red=None):
    top_red = top_red or {}
    counts = {}
    score = 0
    for t in L.TOWERS:
        tiers = set()
        for name, p in blocks.items():
            if name == "stone_ball":
                continue
            if math.hypot(p[0] - t["x"], p[1] - t["y"]) >= 0.32:
                continue
            if p[2] < L.LEVEL_Z[t["level"]] + 0.05:
                continue
            k = int(round((p[2] - L.LEVEL_Z[t["level"]] - 0.175) / 0.35))
            tiers.add(max(0, min(2, k)))
        counts[t["id"]] = len(tiers)
        for k in tiers:
            score += PTS[t["level"]][k]
        if 2 in tiers and not any(
                top_red.get(name, False) for name, p in blocks.items()
                if p[2] > L.LEVEL_Z[t["level"]] + 0.7
                and math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32):
            score -= PTS[t["level"]][2]
    q = blocks.get("stone_ball")
    if q and math.hypot(q[0], q[1]) < 0.9 and q[2] > 0.95:
        score += 250
    return counts, score


def reader():
    from br_sim.gzutil import GzBridge
    g = GzBridge("br_arena")
    # 每局仿真完全重启，耗时必须用仿真时间而不是进程墙钟：
    # 用 gz 位姿消息里的 header.stamp（sim time），重启后自动从 0 开始。
    t0 = None
    last = 0.0
    wall_t0 = time.monotonic()
    while True:
        p = g.poses()
        if p:
            sim_t = g.sim_time()
            b = {n: [round(v[0], 3), round(v[1], 3), round(v[2], 3)]
                 for n, v in p.items()
                 if L.is_game_block(n)
                 or n == "stone_ball"}
            top_red = {}
            for n, v in p.items():
                if L.is_top_block(n):
                    r33 = 1.0 - 2.0 * (v[3] * v[3] + v[4] * v[4])
                    top_red[n] = L.top_red_face_up(n, r33)
            counts, score = tower_state(b, top_red)
            if sim_t is None:
                sim_t = time.monotonic() - wall_t0
            elif t0 is None or sim_t < last - 0.5:
                t0 = sim_t                      # 新一局：仿真时间回到 0
            last = sim_t
            elapsed = sim_t - t0 if t0 is not None else sim_t
            with LOCK:
                STATE["t"] = round(max(0.0, elapsed), 2)
                STATE["br"] = [round(v, 3) for v in p.get("br_bot", [])[:3]]
                STATE["tr"] = [round(v, 3) for v in p.get("tr_actor", [])[:3]]
                STATE["blue_br"] = [
                    round(v, 3) for v in p.get("blue_br", [])[:3]]
                STATE["blue_tr"] = [
                    round(v, 3) for v in p.get("blue_tr", [])[:3]]
                STATE["b"] = b
                STATE["score"] = score
                STATE["counts"] = counts
                STATE["top_red"] = top_red
        time.sleep(0.1)


def layout_json():
    return {
        "field": 5.5, "l1": 3.0, "l2": 1.5,
        "ramp": L.RAMP, "ramp_blue": L.BLUE_RAMP,
        "transfer": L.TRANSFER_RECT,
        "transfer_blue": L.BLUE_TRANSFER_RECT,
        "stairs": [L.STAIRS_RED, L.STAIRS_BLUE],
        "storage": L.STORAGE_RED, "start": L.START_ZONES_RED,
        "storage_blue": L.STORAGE_BLUE, "start_blue": L.START_ZONES_BLUE,
        "divider": [[-5.5, -4.95], [-3.85, 3.75], [4.85, 5.5]],
        "public": L.L1_PUBLIC_RECTS,
        "center_ped": [L.CENTER_PEDESTAL["x"], L.CENTER_PEDESTAL["y"],
                       L.CENTER_PEDESTAL["r"]],
        "stone_ped": [L.STONE_PEDESTAL["x"], L.STONE_PEDESTAL["y"],
                      L.STONE_PEDESTAL["r"]],
        "towers": [{"id": t["id"], "x": t["x"], "y": t["y"],
                    "level": t["level"]} for t in L.TOWERS],
        "lift": [(L.L2_LIFT["x_lo"] + L.L2_LIFT["x_hi"]) / 2,
                 L.L2_LIFT["y"]],
        "lift_blue": [(L.BLUE_L2_LIFT["x_lo"] + L.BLUE_L2_LIFT["x_hi"]) / 2,
                      L.BLUE_L2_LIFT["y"]],
        "spawn_red": {
            "br": [L.BR_SPAWN["x"], L.BR_SPAWN["y"], L.BR_SPAWN["yaw"]],
            "tr": [L.TR_SPAWN["x"], L.TR_SPAWN["y"], L.TR_SPAWN["yaw"]]},
        "spawn_blue": {
            "br": [L.BLUE_BR_SPAWN["x"], L.BLUE_BR_SPAWN["y"],
                   L.BLUE_BR_SPAWN["yaw"]],
            "tr": [L.BLUE_TR_SPAWN["x"], L.BLUE_TR_SPAWN["y"],
                   L.BLUE_TR_SPAWN["yaw"]]},
    }


HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>BR / TR 训练实时监控</title>
<style>
body{margin:0;background:#f4f4f5;font-family:system-ui,'Noto Sans CJK SC',sans-serif;color:#18181b}
.wrap{max-width:860px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0 0 4px}
.sub{font-size:12px;color:#52525b;margin-bottom:10px}
.hud{display:flex;gap:24px;font-size:14px;margin-bottom:8px}
.hud b{font-variant-numeric:tabular-nums}
canvas{width:100%;height:auto;background:#fff;border:1px solid #d4d4d8;border-radius:8px}
.legend{font-size:12px;color:#52525b;margin-top:8px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px}
</style></head><body><div class="wrap">
<h1>BR / TR 训练实时监控</h1>
<div class="sub">只读 Gazebo 位姿 · 零通信 · 10 Hz 刷新</div>
<div class="hud"><div>时间 <b id="t">0.0</b> s</div>
<div>估算得分 <b id="s">0</b></div>
<div>红BR <b id="br">—</b></div><div>红TR <b id="tr">—</b></div>
<div>蓝BR <b id="blue_br">—</b></div></div>
<canvas id="cv" width="760" height="760"></canvas>
<div class="legend">红线=BR 蓝线=TR<span class="dot" style="background:#22c55e"></span>建塔处（数字=块数）
<span class="dot" style="background:#b39ddb;border-radius:0"></span>天空块
<span class="dot" style="background:#94a3b8;border-radius:0"></span>塔基/中段
<span class="dot" style="background:#facc15"></span>五色石
<span class="dot" style="background:#b3a086"></span>基座
<span class="dot" style="background:#8a6d3b;border-radius:0;width:3px"></span>红蓝隔板</div>
</div><script>
const M=34, cv=document.getElementById('cv'), ctx=cv.getContext('2d');
let LY=null, TR={br:[],tr:[],blue_br:[],blue_tr:[]};
const S=()=> (cv.width-2*M)/11;
const px=x=>M+(x+5.5)*S(), py=y=>M+(5.5-y)*S();
function rect(x0,y0,x1,y1,fill,stroke){const s=S();
  ctx.fillStyle=fill;ctx.fillRect(px(x0),py(y1),(x1-x0)*s,(y1-y0)*s);
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1;
  ctx.strokeRect(px(x0),py(y1),(x1-x0)*s,(y1-y0)*s);}}
async function boot(){LY=await (await fetch('/layout')).json();
  const tw=LY.towers; window.TW=tw; draw();}
function draw(){ if(!LY)return;
  ctx.fillStyle='#fff';ctx.fillRect(0,0,cv.width,cv.height);
  rect(-5.5,-5.5,5.5,5.5,'#fbfbfc','#d4d4d8');
  rect(-3,-3,3,3,'#eef3f6','#cbd5dd');
  rect(-3,-3,0,3,'#fbeceb'); rect(0,-3,3,3,'#eaf2fb');
  rect(-1.5,-1.5,1.5,1.5,'#dfe9ef','#c2d0da');
  const R=LY.ramp, rw=R.width/2;
  rect(R.x-rw,Math.min(R.y0,R.y1),R.x+rw,Math.max(R.y0,R.y1),'#d3dee6','#c2d0da');
  const RB=LY.ramp_blue;
  if(RB) rect(RB.x-rw,Math.min(RB.y0,RB.y1),RB.x+rw,Math.max(RB.y0,RB.y1),'#d7e6ee','#a8bfd0');
  if(LY.stairs) for(const stair of LY.stairs){const sw=stair.width/2;
    rect(stair.x-sw,stair.top_y-stair.landing_depth/2,
         stair.x+sw,stair.top_y+stair.landing_depth/2,'#ebe7df','#9f978b');
    for(let i=0;i<stair.steps;i++){
      const y0=stair.top_y-stair.landing_depth/2-(i+1)*stair.step_depth;
      const y1=stair.top_y-stair.landing_depth/2-i*stair.step_depth;
      rect(stair.x-sw,y0,stair.x+sw,y1,
           i%2?'#d7d1c6':'#e2ddd4','#9f978b');
    }}
  const T=LY.transfer; rect(T[0],T[1],T[2],T[3],'#fff4d6','#e3c66b');
  const TB=LY.transfer_blue;
  if(TB) rect(TB[0],TB[1],TB[2],TB[3],'#eef2ff','#9eb7eb');
  const St=LY.storage; rect(St[0],St[1],St[2],St[3],'#f7f3ed','#e1d5c6');
  const Sb=LY.storage_blue; rect(Sb[0],Sb[1],Sb[2],Sb[3],'#eef4ff','#b9c9e8');
  if(LY.public) for(const z of LY.public) rect(z[0],z[1],z[2],z[3],'#fbf3d3','#e3c66b');
  ctx.strokeStyle='#8a6d3b';
  for(const [a,b] of LY.divider){ctx.lineWidth=1.4;ctx.beginPath();
    ctx.moveTo(px(0),py(a));ctx.lineTo(px(0),py(b));ctx.stroke();}
  ctx.lineWidth=2.4;
  for(const [a,b] of [[-2.1,-1.5],[1.5,2.1]]){ctx.beginPath();
    ctx.moveTo(px(0),py(a));ctx.lineTo(px(0),py(b));ctx.stroke();}
  ctx.fillStyle='#fde8e8';ctx.strokeStyle='#e8b4b4';
  for(const z of LY.start){ctx.fillRect(px(z[0]),py(z[3]),(z[2]-z[0])*S(),(z[3]-z[1])*S());
    ctx.strokeRect(px(z[0]),py(z[3]),(z[2]-z[0])*S(),(z[3]-z[1])*S());}
  ctx.fillStyle='#e8efff';ctx.strokeStyle='#9eb7eb';
  for(const z of LY.start_blue){ctx.fillRect(px(z[0]),py(z[3]),(z[2]-z[0])*S(),(z[3]-z[1])*S());
    ctx.strokeRect(px(z[0]),py(z[3]),(z[2]-z[0])*S(),(z[3]-z[1])*S());}
  ctx.strokeStyle='#9aa5ad';ctx.fillStyle='#fff';
  for(const t of LY.towers){const n=(window.CN&&window.CN[t.id])||0;
    const c=['#fff','#d8f3e4','#a9e6c6','#5fd394'][Math.min(3,n)];
    const r=.18*S();ctx.fillStyle=c;ctx.fillRect(px(t.x)-r,py(t.y)-r,2*r,2*r);
    ctx.strokeRect(px(t.x)-r,py(t.y)-r,2*r,2*r);
    ctx.fillStyle='#3f3f46';ctx.font='11px sans-serif';ctx.textAlign='center';
    ctx.fillText(n,px(t.x),py(t.y)+4);}
  // 中央基座（L2 上，+250 目标点）与五色石基座
  for(const q of ['center_ped','stone_ped']){const v=LY[q];if(!v)continue;
    ctx.fillStyle='#b3a086';ctx.strokeStyle='#6b5744';ctx.lineWidth=1.4;
    ctx.beginPath();ctx.arc(px(v[0]),py(v[1]),v[2]*S()+2,0,7);ctx.fill();ctx.stroke();}
  if(window.BK){for(const n in window.BK){const p=window.BK[n];
    const X=px(p[0]),Y=py(p[1]);
    if(n==='stone_ball'){ctx.fillStyle='#facc15';ctx.strokeStyle='#a16207';
      ctx.lineWidth=1.6;ctx.beginPath();ctx.arc(X,Y,5,0,7);ctx.fill();ctx.stroke();}
    else if(n.startsWith('top_')){ctx.fillStyle='#b39ddb';
      ctx.fillRect(X-3.5,Y-3.5,7,7);ctx.strokeStyle='#6d28d9';
      ctx.lineWidth=1;ctx.strokeRect(X-3.5,Y-3.5,7,7);}
    else{ctx.fillStyle='#94a3b8';ctx.fillRect(X-3,Y-3,6,6);
      ctx.strokeStyle='#475569';ctx.lineWidth=1;ctx.strokeRect(X-3,Y-3,6,6);}}}
  for(const [k,c] of [['tr','#2563eb'],['br','#dc2626'],['blue_tr','#0ea5e9'],['blue_br','#1d4ed8']]){
    const a=TR[k]; if(a.length>1){ctx.strokeStyle=c;ctx.globalAlpha=.35;ctx.lineWidth=2;
      ctx.beginPath();a.forEach((p,i)=>i?ctx.lineTo(px(p[0]),py(p[1])):ctx.moveTo(px(p[0]),py(p[1])));ctx.stroke();
      ctx.globalAlpha=1;ctx.beginPath();const q=a.slice(-90);
      q.forEach((p,i)=>i?ctx.lineTo(px(p[0]),py(p[1])):ctx.moveTo(px(p[0]),py(p[1])));ctx.stroke();}}
  for(const [k,c] of [['br','#dc2626'],['tr','#2563eb'],['blue_br','#1d4ed8'],['blue_tr','#0ea5e9']]){
    const p=TR[k]; if(!p||p.length<2)continue;
    const X=px(p[p.length-1][0]),Y=py(p[p.length-1][1]);
    ctx.fillStyle=c;ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();
    ctx.arc(X,Y,7,0,7);ctx.fill();ctx.stroke();
    ctx.font='bold 12px sans-serif';ctx.textAlign='center';
    ctx.strokeStyle='#fff';ctx.lineWidth=3;
    ctx.strokeText(k.toUpperCase(),X,Y-11);
    ctx.fillStyle=c;ctx.fillText(k.toUpperCase(),X,Y-11);}
}
async function tick(){try{
  const s=await (await fetch('/state')).json();
  window.CN=s.counts; window.BK=s.b;
  for(const k of ['br','tr','blue_br','blue_tr']){ if(s[k]&&s[k].length===3){TR[k].push(s[k]); if(TR[k].length>3000)TR[k].shift();}}
  document.getElementById('t').textContent=s.t.toFixed(1);
  document.getElementById('s').textContent=s.score;
  for(const k of ['br','tr','blue_br']){const p=s[k];
    document.getElementById(k).textContent=(p&&p.length===3)?`(${p[0].toFixed(2)}, ${p[1].toFixed(2)}, ${p[2].toFixed(2)})`:'—';}
  draw();}catch(e){}
  setTimeout(tick,100);}
boot();tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        elif self.path == "/state":
            with LOCK:
                body = json.dumps(STATE).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
        elif self.path == "/layout":
            body = json.dumps(layout_json()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    threading.Thread(target=reader, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), H)
    srv.daemon_threads = True

    def stop_handler(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    print("WebUI: http://localhost:%d" % args.port, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
