#!/usr/bin/env python3
"""Unified replay catalog and player for every recorded adversarial episode."""

import argparse
import hashlib
import json
import os
import re
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent.parent
LAYOUT = None
RESULTS_ROOT = ROOT / "results"
EPISODES = {}


def _episode_id(path):
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def _read_last_json(path):
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            fh.seek(max(0, end - 8192))
            lines = fh.read().decode("utf-8", errors="ignore").splitlines()
        for line in reversed(lines):
            if line.strip():
                return json.loads(line)
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return None


def _candidate_logs(poses):
    names = (
        poses.with_name("episode.log"),
        poses.with_name(poses.name.replace(".poses.jsonl", ".log")),
    )
    return list(dict.fromkeys(path for path in names if path.exists()))


def _candidate_results(poses):
    names = (
        poses.with_name("result.json"),
        poses.with_name(poses.name.replace(".poses.jsonl", ".failure.json")),
        poses.with_name(poses.name.replace(".poses.jsonl", ".result.json")),
    )
    return list(dict.fromkeys(path for path in names if path.exists()))


def _load_report_index(root):
    """Index old flat reports by log basename and pose basename."""
    index = {}
    for report in root.rglob("report.json"):
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for row in payload.get("episodes", []):
            for key in (row.get("log"), row.get("poses")):
                if key:
                    index.setdefault(Path(key).name, row)
    for rows_file in root.rglob("episodes.jsonl"):
        try:
            lines = rows_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for key in (row.get("log"), row.get("poses")):
                if key:
                    index.setdefault(Path(key).name, row)
    return index


def _metadata_for(poses, report_index):
    metadata = {}
    for path in _candidate_results(poses):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                metadata.update(value)
                break
        except (OSError, json.JSONDecodeError):
            continue
    for name in (poses.name, poses.with_name(
            poses.name.replace(".poses.jsonl", ".log")).name):
        row = report_index.get(name)
        if row:
            metadata = {**row, **metadata}
            break
    if not metadata:
        logs = _candidate_logs(poses)
        if logs:
            text = logs[0].read_text(encoding="utf-8", errors="ignore")
            config = None
            blue_scores = []
            attacks = 0
            for line in text.splitlines():
                if "BLUE_CONFIG " in line:
                    try:
                        config = json.loads(
                            line.split("BLUE_CONFIG ", 1)[1])
                    except json.JSONDecodeError:
                        pass
                if "BLUE_EVENT " in line:
                    try:
                        event = json.loads(
                            line.split("BLUE_EVENT ", 1)[1])
                    except json.JSONDecodeError:
                        continue
                    blue_scores.append(int(event.get("score", 0)))
                    attacks += int(event.get("kind") == "attack_flip")
            totals = [
                int(v) for v in re.findall(r"总分 (\d+)", text)]
            metadata = {
                "red_score": max(totals) if totals else 0,
                "blue_score": max(blue_scores) if blue_scores else 0,
                "blue_attacks": attacks,
                "blue_config": config,
            }
    seed_match = re.search(r"seed[_-](\d+)", poses.as_posix())
    seed = metadata.get("seed")
    if seed is None and seed_match:
        seed = int(seed_match.group(1))
    last = _read_last_json(poses)
    return {
        "seed": seed,
        "red_score": int(metadata.get("red_score", 0) or 0),
        "blue_score": int(metadata.get("blue_score", 0) or 0),
        "blue_attacks": int(metadata.get("blue_attacks", 0) or 0),
        "anomalies": metadata.get("anomalies") or [],
        "blue_config": metadata.get("blue_config"),
        "duration": round(float((last or {}).get("t", 0.0)), 2),
    }


def _catalog_refresh():
    global EPISODES
    report_index = _load_report_index(RESULTS_ROOT)
    episodes = {}
    pose_paths = set(RESULTS_ROOT.rglob("*.poses.jsonl"))
    # Standard batch layout uses <episode>/poses.jsonl, while historical
    # runs used <episode>.poses.jsonl as a flat file.
    pose_paths.update(RESULTS_ROOT.rglob("poses.jsonl"))
    for poses in sorted(pose_paths):
        ident = _episode_id(poses)
        logs = _candidate_logs(poses)
        meta = _metadata_for(poses, report_index)
        try:
            rel = poses.relative_to(RESULTS_ROOT).as_posix()
        except ValueError:
            rel = str(poses)
        label_parts = []
        if meta["seed"] is not None:
            label_parts.append("seed %s" % meta["seed"])
        label_parts.append("red %d / blue %d" % (
            meta["red_score"], meta["blue_score"]))
        if meta["blue_attacks"]:
            label_parts.append("翻块 %d" % meta["blue_attacks"])
        if meta["anomalies"]:
            label_parts.append("异常")
        episodes[ident] = {
            "id": ident,
            "poses": str(poses.resolve()),
            "log": str(logs[0].resolve()) if logs else "",
            "relative": rel,
            "label": " · ".join(label_parts),
            **meta,
        }
    EPISODES = episodes
    return episodes


def _event_rows(text, frames):
    events = []
    for line in text.splitlines():
        if "BLUE_EVENT " in line:
            try:
                event = json.loads(line.split("BLUE_EVENT ", 1)[1])
                events.append({
                    "t": float(event.get("sim_t", 0.0)),
                    "side": "blue",
                    "kind": event.get("kind", "event"),
                    "detail": event,
                })
            except (ValueError, json.JSONDecodeError):
                pass
        match = re.search(
            r"\[([0-9]+\.[0-9]+)\].*指令 #\d+ \[[^]]+\] (\w+)", line)
        if match and frames:
            wall = float(match.group(1))
            nearest = min(
                frames, key=lambda row: abs(row.get("wall", wall) - wall))
            events.append({
                "t": nearest["t"],
                "side": "red",
                "kind": match.group(2),
                "detail": {"line": line.strip()},
            })
    events.sort(key=lambda row: row["t"])
    return events


def _load_episode(record):
    poses_path = Path(record["poses"])
    frames = []
    for line in poses_path.read_text(
            encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            frames.append(json.loads(line))
    frames.sort(key=lambda row: row["t"])
    log_path = Path(record["log"]) if record["log"] else None
    text = (log_path.read_text(encoding="utf-8", errors="ignore")
            if log_path and log_path.exists() else "")
    return {
        "frames": frames,
        "events": _event_rows(text, frames),
        "layout": LAYOUT,
        "meta": {
            **record,
            "poses": poses_path.name,
            "log": log_path.name if log_path else "",
            "duration": frames[-1]["t"] if frames else 0,
        },
    }


HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NUWA 对抗回放中心</title>
<style>
:root{--bg:#f4f4f5;--fg:#18181b;--muted:#52525b;--card:#fff;--line:#d4d4d8;
--red:#dc2626;--red2:#7f1d1d;--blue:#2563eb;--cyan:#0284c7;--accent:#ca8a04}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.45 system-ui,"Noto Sans CJK SC",sans-serif}.wrap{max-width:1120px;
margin:auto;padding:18px}h1{font-size:20px;margin:0 0 4px}.sub{color:var(--muted);
font-size:12px;margin-bottom:12px}.bar{display:flex;gap:10px;align-items:end;
flex-wrap:wrap;background:var(--card);border:1px solid var(--line);border-radius:8px;
padding:10px;margin-bottom:10px}.field{display:grid;gap:3px;min-width:220px;
flex:1}.field label{font-size:12px;color:var(--muted)}select,input,button{
font:inherit;min-height:36px;border:1px solid var(--line);border-radius:6px;
background:#fff;color:var(--fg);padding:6px 9px}button{cursor:pointer}
button.primary{background:#18181b;color:#fff;border-color:#18181b}
.status{font-size:12px;color:var(--muted);min-height:18px;width:100%}
.hud{display:flex;gap:18px;flex-wrap:wrap;margin:8px 0;font-variant-numeric:tabular-nums}
.player{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}
canvas{display:block;width:100%;height:auto;border-radius:5px;background:#fff}
.controls{display:flex;gap:10px;align-items:center;margin:8px 0}.controls input{flex:1}
#events{height:150px;overflow:auto;background:#fafafa;border:1px solid #e4e4e7;
border-radius:6px;padding:7px;font:12px/1.5 ui-monospace,monospace}
.ev{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.red{color:var(--red2)}
.blue{color:#1e40af}.empty{color:var(--muted);padding:20px;text-align:center}
@media(max-width:640px){.wrap{padding:10px}.bar{align-items:stretch}.field{min-width:100%}
.controls{flex-wrap:wrap}.controls input{min-width:100%}.hud{gap:8px 14px}}
</style></head><body><div class="wrap">
<h1>NUWA 对抗回放中心</h1>
<div class="sub">一个播放器查看全部实验；也可导入任意位姿 JSONL 和日志。服务端只读实验日志，上传文件集中保存在 results/imports。</div>
<div class="bar">
  <div class="field"><label for="episodes">实验</label>
    <select id="episodes"><option value="">正在加载…</option></select></div>
  <div class="field"><label for="files">导入回放（位姿 JSONL，可选日志）</label>
    <input id="files" type="file" accept=".jsonl,.log" multiple></div>
  <button id="import" class="primary" type="button">导入并打开</button>
  <div id="status" class="status" aria-live="polite"></div>
</div>
<div class="player">
  <div id="meta" class="hud"><span>选择一局实验</span></div>
  <div class="controls"><button id="play" type="button">播放</button>
    <input id="seek" type="range" min="0" max="1" step="1" value="0">
    <select id="speed" aria-label="播放速度"><option value=".5">0.5×</option>
      <option value="1" selected>1×</option><option value="2">2×</option>
      <option value="4">4×</option></select><span id="clock">0.0 s</span></div>
  <canvas id="cv" width="860" height="760" aria-label="对抗场地回放"></canvas>
  <div id="events" aria-live="polite"></div>
</div></div><script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
const seek=document.getElementById('seek'),episodesEl=document.getElementById('episodes');
const statusEl=document.getElementById('status'),eventsEl=document.getElementById('events');
let CAT=[],D=null,t=0,playing=false,last=0,activeId='';
const M=36,S=()=>Math.min((cv.width-2*M)/11,(cv.height-2*M)/11);
const px=x=>M+(x+5.5)*S(),py=y=>M+(5.5-y)*S();
function rect(x0,y0,x1,y1,fill,stroke){ctx.fillStyle=fill;
  ctx.fillRect(px(x0),py(y1),(x1-x0)*S(),(y1-y0)*S());
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1;
    ctx.strokeRect(px(x0),py(y1),(x1-x0)*S(),(y1-y0)*S());}}
function frameAt(time){if(!D||!D.frames.length)return null;let lo=0,hi=D.frames.length-1;
  while(lo<hi){const m=Math.ceil((lo+hi)/2);if(D.frames[m].t<=time)lo=m;else hi=m-1;}
  return D.frames[lo];}
function drawMap(L){ctx.clearRect(0,0,cv.width,cv.height);
  rect(-5.5,-5.5,5.5,5.5,'#fbfbfc','#d4d4d8');
  rect(-5.5,-5.5,0,5.5,'#fbeceb');rect(0,-5.5,5.5,5.5,'#eaf2fb');
  rect(-3,-3,3,3,'#eef3f6','#cbd5dd');rect(-3,-3,0,3,'#f8dfdc');
  rect(0,-3,3,3,'#dceafa');rect(-1.5,-1.5,1.5,1.5,'#dfe9ef','#c2d0da');
  for(const R of [L.ramp,L.ramp_blue]){if(!R)continue;const hw=R.width/2;
    rect(R.x-hw,Math.min(R.y0,R.y1),R.x+hw,Math.max(R.y0,R.y1),'#d3dee6','#aebeca');}
  for(const stair of (L.stairs||[])){const hw=stair.width/2;
    rect(stair.x-hw,stair.top_y-stair.landing_depth/2,
         stair.x+hw,stair.top_y+stair.landing_depth/2,'#ebe7df','#9f978b');
    for(let i=0;i<stair.steps;i++){
      const y0=stair.top_y-stair.landing_depth/2-(i+1)*stair.step_depth;
      const y1=stair.top_y-stair.landing_depth/2-i*stair.step_depth;
      rect(stair.x-hw,y0,stair.x+hw,y1,
           i%2?'#d7d1c6':'#e2ddd4','#9f978b');
    }}
  for(const T of [L.transfer,L.transfer_blue]){if(T)
    rect(T[0],T[1],T[2],T[3],'#fff4d6','#d4b75b');}
  for(const R of [L.storage,L.storage_blue]){if(R)
    rect(R[0],R[1],R[2],R[3],'#f7f3ed','#bfb3a5');}
  for(const R of [L.start,L.start_blue]){if(!R)continue;for(const z of R)
    rect(z[0],z[1],z[2],z[3],'#f5d5d5','#d69c9c');}
  ctx.textAlign='center';ctx.textBaseline='middle';
  for(const tower of L.towers){const r=.18*S();ctx.fillStyle='#fff';
    ctx.strokeStyle='#87909a';ctx.fillRect(px(tower.x)-r,py(tower.y)-r,r*2,r*2);
    ctx.strokeRect(px(tower.x)-r,py(tower.y)-r,r*2,r*2);
    ctx.fillStyle='#52525b';ctx.font='9px sans-serif';
    ctx.fillText(tower.id,px(tower.x),py(tower.y)-r-7);}
}
function draw(){
  if(!D)return;const f=frameAt(t),L=D.layout;drawMap(L);
  if(f){for(const name in f.blocks){const p=f.blocks[name],X=px(p[0]),Y=py(p[1]);
    if(name==='stone_ball'){ctx.fillStyle='#eab308';ctx.strokeStyle='#854d0e';
      ctx.beginPath();ctx.arc(X,Y,5,0,7);ctx.fill();ctx.stroke();}
    else if(name.startsWith('top_')){const r33=1-2*(p[3]*p[3]+p[4]*p[4]);
      ctx.fillStyle=r33>0?'#ef4444':'#3b82f6';ctx.fillRect(X-4,Y-4,8,8);
      ctx.strokeStyle='#57534e';ctx.strokeRect(X-4,Y-4,8,8);}
    else{ctx.fillStyle=name.startsWith('base_blue_')?'#60a5fa':'#a1a1aa';
      ctx.fillRect(X-3,Y-3,6,6);}}
  const trail=D.frames.filter(r=>r.t>=t-8&&r.t<=t);
  const actors=[['br_bot','#991b1b'],['tr_actor','#1e40af'],
    ['blue_br','#1d4ed8'],['blue_tr','#0284c7']];
  for(const [name,color] of actors){ctx.strokeStyle=color;ctx.globalAlpha=.28;
    ctx.lineWidth=2;ctx.beginPath();let on=false;
    for(const row of trail){const p=row.robots[name];if(!p)continue;
      if(!on){ctx.moveTo(px(p[0]),py(p[1]));on=true;}
      else ctx.lineTo(px(p[0]),py(p[1]));}ctx.stroke();ctx.globalAlpha=1;}
  for(const [name,color] of actors){const p=f.robots[name];if(!p)continue;
    const X=px(p[0]),Y=py(p[1]),a=(p[3]||0)*Math.PI/180;
    ctx.fillStyle=color;ctx.strokeStyle='#fff';ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(X,Y,8,0,7);ctx.fill();ctx.stroke();
    ctx.beginPath();ctx.moveTo(X,Y);ctx.lineTo(X+Math.cos(a)*15,Y-Math.sin(a)*15);
    ctx.strokeStyle=color;ctx.lineWidth=3;ctx.stroke();}
  }
  const shown=D.events.filter(e=>e.t<=t).slice(-18);
  eventsEl.innerHTML=shown.length?shown.map(e=>`<div class="ev ${e.side}">${e.t.toFixed(1)}s ${e.side.toUpperCase()} ${e.kind}</div>`).join(''):'<div class="empty">暂无事件</div>';
}
function updateMeta(){
  const m=D.meta,cfg=m.blue_config||{};
  const parts=[`<b>${m.label}</b>`,`<span>红 ${m.red_score}</span>`,`<span>蓝 ${m.blue_score}</span>`,
    `<span>${m.duration.toFixed(1)} s</span>`];
  if(cfg.attack_bias!==undefined)parts.push(`<span>攻击 ${Number(cfg.attack_bias).toFixed(2)}</span>`);
  if(m.anomalies&&m.anomalies.length){const text=[...new Set(m.anomalies)].join(', ');
    const safe=text.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    parts.push(`<span>异常 ${safe}</span>`);}
  document.getElementById('meta').innerHTML=parts.join('');
}
async function loadCatalog(selectId){
  const data=await (await fetch('/api/catalog')).json();CAT=data.episodes||[];
  episodesEl.innerHTML=CAT.length?'':'<option value="">results 中没有回放</option>';
  for(const ep of CAT){const o=document.createElement('option');o.value=ep.id;
    o.textContent=`${ep.id.slice(0,6)} · ${ep.label}`;episodesEl.appendChild(o);}
  const wanted=selectId||activeId||(CAT[0]&&CAT[0].id);
  if(wanted)await openEpisode(wanted);
}
async function openEpisode(id){
  if(!id)return;const res=await fetch('/data?episode='+encodeURIComponent(id));
  if(!res.ok){statusEl.textContent='回放读取失败';return;}
  D=await res.json();activeId=id;episodesEl.value=id;t=0;playing=false;
  document.getElementById('play').textContent='播放';
  seek.max=String(Math.max(0,D.frames.length-1));seek.value='0';updateMeta();draw();
}
async function importFiles(){
  const files=[...document.getElementById('files').files];if(!files.length)return;
  const poses=files.find(f=>f.name.endsWith('.poses.jsonl'))
    ||files.find(f=>f.name.endsWith('.jsonl'));
  const log=files.find(f=>f.name.endsWith('.log'));
  if(!poses){statusEl.textContent='至少选择一个 .poses.jsonl 或 .jsonl 位姿文件';return;}
  const id='import_'+Date.now();let last={};
  for(const [kind,file] of [['poses',poses],['log',log]]){
    if(!file)continue;statusEl.textContent=`正在导入 ${file.name}…`;
    const res=await fetch(`/api/import?id=${encodeURIComponent(id)}&kind=${kind}`,
      {method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});
    last=await res.json();if(!res.ok)throw new Error(last.error||'导入失败');
  }
  await loadCatalog(last.episode_id);statusEl.textContent='导入完成';
}
document.getElementById('play').onclick=e=>{if(!D)return;playing=!playing;
  e.target.textContent=playing?'暂停':'播放';last=0;};
seek.oninput=async()=>{if(!D)return;t=D.frames[parseInt(seek.value,10)].t;draw();};
episodesEl.onchange=()=>openEpisode(episodesEl.value);
document.getElementById('import').onclick=()=>importFiles().catch(e=>{statusEl.textContent=e.message;});
function loop(now){if(playing&&D){if(!last)last=now;
  t+=(now-last)/1000*parseFloat(document.getElementById('speed').value);last=now;
  if(t>=D.meta.duration){t=D.meta.duration;playing=false;
    document.getElementById('play').textContent='播放';}
  seek.value=String(Math.max(0,D.frames.findIndex(x=>x.t>=t)));}
  else last=0;document.getElementById('clock').textContent=t.toFixed(1)+' s';
  draw();requestAnimationFrame(loop);}
loadCatalog().catch(e=>{statusEl.textContent=e.message;});requestAnimationFrame(loop);
</script></body></html>"""


def _layout_payload():
    import sys
    sys.path.insert(0, str(ROOT / "src" / "br_sim"))
    from br_sim import layout as layout
    return {
        "field": layout.FIELD,
        "ramp": layout.RAMP,
        "ramp_blue": layout.BLUE_RAMP,
        "transfer": layout.TRANSFER_RECT,
        "transfer_blue": layout.BLUE_TRANSFER_RECT,
        "stairs": [layout.STAIRS_RED, layout.STAIRS_BLUE],
        "storage": layout.STORAGE_RED,
        "storage_blue": layout.STORAGE_BLUE,
        "start": layout.START_ZONES_RED,
        "start_blue": layout.START_ZONES_BLUE,
        "towers": [
            {"id": t["id"], "x": t["x"], "y": t["y"],
             "level": t["level"]} for t in layout.TOWERS],
        "spawns": {
            "red": {"br": layout.BR_SPAWN, "tr": layout.TR_SPAWN},
            "blue": {"br": layout.BLUE_BR_SPAWN,
                     "tr": layout.BLUE_TR_SPAWN},
        },
    }


def main():
    global LAYOUT, RESULTS_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", default=str(ROOT / "results"),
        help="recursively discover *.poses.jsonl below this directory")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument(
        "--poses", default="",
        help="legacy compatibility: include one explicit pose file")
    args = ap.parse_args()
    RESULTS_ROOT = Path(args.root).resolve()
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    LAYOUT = _layout_payload()
    _catalog_refresh()
    if args.poses:
        poses = Path(args.poses).resolve()
        record = {
            "id": _episode_id(poses), "poses": str(poses),
            "log": "", "relative": poses.name, "label": poses.stem,
            "seed": None, "red_score": 0, "blue_score": 0,
            "blue_attacks": 0, "anomalies": [], "blue_config": None,
            "duration": 0,
        }
        EPISODES[record["id"]] = record

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, ctype):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(200, HTML.encode("utf-8"),
                           "text/html; charset=utf-8")
                return
            if parsed.path == "/api/catalog":
                catalog = sorted(
                    EPISODES.values(),
                    key=lambda row: (str(row.get("seed") or ""),
                                     row["relative"]))
                body = json.dumps(
                    {"episodes": catalog}, ensure_ascii=False,
                    separators=(",", ":")).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
                return
            if parsed.path == "/data":
                ident = parse_qs(parsed.query).get("episode", [""])[0]
                record = EPISODES.get(ident)
                if not record:
                    self._send(404, b'{"error":"episode not found"}',
                               "application/json")
                    return
                try:
                    body = json.dumps(
                        _load_episode(record), ensure_ascii=False,
                        separators=(",", ":")).encode("utf-8")
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    body = json.dumps(
                        {"error": str(exc)}, ensure_ascii=False
                    ).encode("utf-8")
                    self._send(422, body, "application/json; charset=utf-8")
                    return
                self._send(200, body, "application/json; charset=utf-8")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/import":
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            query = parse_qs(parsed.query)
            import_id = query.get("id", [""])[0]
            kind = query.get("kind", [""])[0]
            if not re.fullmatch(r"import_[A-Za-z0-9_-]{1,80}", import_id):
                self._send(400, b'{"error":"invalid import id"}',
                           "application/json")
                return
            if kind not in ("poses", "log"):
                self._send(400, b'{"error":"invalid kind"}',
                           "application/json")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > 512 * 1024 * 1024:
                self._send(413, b'{"error":"invalid upload size"}',
                           "application/json")
                return
            target_dir = RESULTS_ROOT / "imports" / import_id
            target_dir.mkdir(parents=True, exist_ok=True)
            name = "episode.poses.jsonl" if kind == "poses" else "episode.log"
            target = target_dir / name
            temp = target.with_suffix(target.suffix + ".tmp")
            remaining = length
            with temp.open("wb") as fh:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                temp.unlink(missing_ok=True)
                self._send(400, b'{"error":"short upload"}',
                           "application/json")
                return
            os.replace(temp, target)
            _catalog_refresh()
            episode_id = ""
            poses = target_dir / "episode.poses.jsonl"
            if poses.exists():
                episode_id = _episode_id(poses)
            body = json.dumps(
                {"ok": True, "episode_id": episode_id},
                ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True

    def stop_server(_signum, _frame):
        # shutdown() must run outside the serve_forever thread.
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop_server)
    signal.signal(signal.SIGTERM, stop_server)
    print("Replay hub: http://localhost:%d (%d episodes)" % (
        args.port, len(EPISODES)), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
