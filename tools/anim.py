#!/usr/bin/env python3
"""把一局的 5 Hz 位姿记录渲染成动画 GIF（BR/TR 轨迹 + 实时塔况）。

用法：python3 tools/anim.py [--episode 1] [--stride 1] [--size 760]
"""

import argparse
import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "br_sim"))
from br_sim import layout as L          # noqa: E402

OUT = os.path.join(ROOT, "results")
FONT_PATH = "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"

BG = (255, 255, 255)
FIELD = (251, 251, 252)
EDGE = (212, 212, 216)
L1C = (238, 243, 246)
REDC = (251, 236, 235)
BLUEC = (234, 242, 251)
L2C = (223, 233, 239)
RAMPC = (211, 222, 230)
TRANC = (255, 244, 214)
STORC = (247, 243, 237)
DIVC = (138, 109, 59)
BRC = (220, 38, 38)
TRC = (37, 99, 235)
TOPC = (179, 157, 219)
BLKC = (148, 163, 184)

PTS = {"L1": {0: 10, 1: 20, 2: 40}, "L2": {0: 20, 1: 40, 2: 80}}


def mix(c, white=255, a=1.0):
    return tuple(int(c[i] * a + white * (1 - a)) for i in range(3))


def tower_counts(blocks):
    """每座塔有哪些层（0/1/2），用于估算得分与显示块数。"""
    out = {}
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
        out[t["id"]] = tiers
    return out


def score_of(blocks):
    s = 0
    counts = tower_counts(blocks)
    for t in L.TOWERS:
        for k in counts[t["id"]]:
            s += PTS[t["level"]][k]
    q = blocks.get("stone_ball")
    if q and math.hypot(q[0], q[1]) < 0.55 and q[2] > 0.95:
        s += 250
    return s


def render(row, W, font, small):
    M = 34
    S = (W - 2 * M) / 11.0

    def px(x):
        return M + (x + 5.5) * S

    def py(y):
        return M + (5.5 - y) * S

    im = Image.new("RGB", (W, W), BG)
    d = ImageDraw.Draw(im)

    d.rectangle([M, M, M + 11 * S, M + 11 * S], fill=FIELD, outline=EDGE)
    # L1 / L2 / 半场
    d.rectangle([px(-3), py(3), px(3), py(-3)], fill=L1C, outline=(203, 213, 221))
    d.rectangle([px(-3), py(3), px(0), py(-3)], fill=REDC)
    d.rectangle([px(0), py(3), px(3), py(-3)], fill=BLUEC)
    d.rectangle([px(-1.5), py(1.5), px(1.5), py(-1.5)], fill=L2C,
                outline=(194, 208, 218))
    # 坡道 / 传递区 / 储存区
    rw = L.RAMP["width"] / 2
    y0, y1 = sorted((L.RAMP["y0"], L.RAMP["y1"]))
    d.rectangle([px(L.RAMP["x"] - rw), py(y1), px(L.RAMP["x"] + rw), py(y0)],
                fill=RAMPC, outline=(194, 208, 218))
    tx0, ty0, tx1, ty1 = L.TRANSFER_RECT
    d.rectangle([px(tx0), py(ty1), px(tx1), py(ty0)], fill=TRANC,
                outline=(227, 198, 107))
    sx0, sy0, sx1, sy1 = L.STORAGE_RED
    d.rectangle([px(sx0), py(sy1), px(sx1), py(sy0)], fill=STORC,
                outline=(225, 213, 198))
    # 隔板：地面留公共区缺口，L1 整段
    lw = max(1, int(S * 0.03))
    for (a, b) in ((-5.5, -4.95), (-3.85, 3.75), (4.85, 5.5)):
        d.line([px(0), py(b), px(0), py(a)], fill=DIVC, width=lw)
    d.line([px(0), py(3.0), px(0), py(-3.0)], fill=DIVC, width=lw + 1)
    # 启动区
    for (x0, y0_, x1, y1_) in L.START_ZONES_RED:
        d.rectangle([px(x0), py(y1_), px(x1), py(y0_)], fill=(253, 232, 232),
                    outline=(232, 180, 180))

    blocks = row["b"]
    counts = tower_counts(blocks)
    tcol = {"0": (255, 255, 255), "1": (216, 243, 228),
            "2": (169, 230, 198), "3": (95, 211, 148)}
    for t in L.TOWERS:
        n = min(3, len(counts[t["id"]]))
        r = 0.18 * S
        cx, cy = px(t["x"]), py(t["y"])
        d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=3,
                            fill=tcol[str(n)], outline=(154, 165, 173))
        d.text((cx, cy), str(n), font=small, fill=(63, 63, 70), anchor="mm")

    # 方块
    for name, p in blocks.items():
        if name == "stone_ball":
            d.ellipse([px(p[0]) - 4, py(p[1]) - 4, px(p[0]) + 4, py(p[1]) + 4],
                      fill=(250, 204, 21), outline=(161, 98, 7))
        else:
            c = TOPC if name.startswith("top_") else BLKC
            d.ellipse([px(p[0]) - 2.2, py(p[1]) - 2.2,
                       px(p[0]) + 2.2, py(p[1]) + 2.2], fill=c)

    # 轨迹（最近 16 s 加深）
    trail_br = [r["br"] for r in row["_hist"] if len(r["br"]) == 3]
    trail_tr = [r["tr"] for r in row["_hist"] if len(r["tr"]) == 3]
    for pts, color in ((trail_tr, TRC), (trail_br, BRC)):
        pts = [(px(p[0]), py(p[1])) for p in pts]
        if len(pts) > 1:
            d.line(pts, fill=mix(color, a=0.20), width=2)
        tail = pts[-80:]
        for i in range(1, len(tail)):
            d.line([tail[i - 1], tail[i]], fill=color, width=2)

    # 机器人
    for key, color in (("br", BRC), ("tr", TRC)):
        p = row.get(key) or []
        if len(p) != 3:
            continue
        cx, cy = px(p[0]), py(p[1])
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=color,
                  outline=(255, 255, 255), width=1)

    # HUD
    d.text((M, 6), "t = %5.1f s" % row["t"], font=font, fill=(23, 23, 23))
    d.text((W - M, 6), "估算得分 %d" % score_of(blocks), font=font,
           fill=(23, 23, 23), anchor="ra")
    d.text((M, W - 24), "红=BR　蓝=TR　绿框=建塔处　紫点=天空块",
           font=small, fill=(82, 82, 91))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--size", type=int, default=760)
    args = ap.parse_args()

    path = os.path.join(OUT, "ep_%02d_poses.jsonl" % args.episode)
    with open(path, "r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise SystemExit("没有位姿记录")

    font = ImageFont.truetype(FONT_PATH, 16)
    small = ImageFont.truetype(FONT_PATH, 11)

    frames = []
    hist = []
    for i, row in enumerate(rows):
        hist.append(row)
        row = dict(row)
        row["_hist"] = hist
        frames.append(render(row, args.size, font, small))
        if i % 50 == 0:
            print("frame %d/%d" % (i, len(rows)))

    gif = os.path.join(OUT, "ep_%02d_anim.gif" % args.episode)
    frames[0].save(gif, save_all=True, append_images=frames[1:],
                   duration=90, loop=0, optimize=True)
    print(gif)

    # 四联关键帧，方便直接在聊天里看
    picks = [frames[0], frames[len(frames) // 3],
             frames[2 * len(frames) // 3], frames[-1]]
    strip = Image.new("RGB", (args.size * 2, args.size * 2), BG)
    for k, fr in enumerate(picks):
        strip.paste(fr, ((k % 2) * args.size, (k // 2) * args.size))
    strip = strip.resize((args.size, args.size))
    png = os.path.join(OUT, "ep_%02d_strip.png" % args.episode)
    strip.save(png)
    print(png)


if __name__ == "__main__":
    main()
