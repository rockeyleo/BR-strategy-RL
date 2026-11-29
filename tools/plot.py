#!/usr/bin/env python3
"""把一次练习的轨迹渲染成 SVG（俯视图 + 分数条形图）。

不依赖 matplotlib：容器里 numpy / matplotlib 版本互相打架，直接手写 SVG
更稳，也方便直接嵌到报告里。

用法：python3 tools/plot.py [--episode 3]
"""

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "br_sim"))
from br_sim import layout as L          # noqa: E402

OUT = os.path.join(ROOT, "results")
W, H = 760, 812
M = 50
SCALE = 660.0 / 11.0


def px(x):
    return M + (x + 5.5) * SCALE


def py(y):
    return M + (5.5 - y) * SCALE


def poly(points, color, width=2.2, dash=None):
    if len(points) < 2:
        return ""
    d = "M " + " L ".join("%.1f %.1f" % (px(p[0]), py(p[1])) for p in points)
    extra = ' stroke-dasharray="%s"' % dash if dash else ""
    return ('<path d="%s" fill="none" stroke="%s" stroke-width="%.1f" '
            'stroke-linecap="round" stroke-linejoin="round"%s/>'
            % (d, color, width, extra))


def rect(x0, y0, x1, y1, fill, stroke="none", sw=0.0, rx=0):
    return ('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="%d" '
            'fill="%s" stroke="%s" stroke-width="%.1f"/>'
            % (px(x0), py(y1), (x1 - x0) * SCALE, (y1 - y0) * SCALE,
               rx, fill, stroke, sw))


def tower_stacks(blocks):
    """最终时刻每个建塔处叠了几块。"""
    out = {}
    for t in L.TOWERS:
        n = 0
        for name, p in blocks.items():
            if math.hypot(p[0] - t["x"], p[1] - t["y"]) < 0.32:
                n += 1
        out[t["id"]] = n
    return out


def render_field(row, info, path):
    blocks = {n: v for n, v in row["b"].items()}
    stacks = tower_stacks(blocks)
    br = [r["br"] for r in row["_trail"] if len(r["br"]) == 3]
    tr = [r["tr"] for r in row["_trail"] if len(r["tr"]) == 3]
    # 抽稀，避免路径点太密
    br = br[::2]
    tr = tr[::2]

    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
         'viewBox="0 0 %d %d" font-family="PingFang SC, system-ui, '
         'sans-serif">' % (W, H, W, H),
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         '<text x="%d" y="26" font-size="16" fill="#171717">'
         '一队 TR + BR 空场练习 · 第 %d 轮 · 得分 %d</text>'
         % (M, info["episode"], info["score"]),
         '<text x="%d" y="44" font-size="12" fill="#52525B">'
         '俯视轨迹（TR 与 BR 零通信，BR 先走，TR 等坡道清空）</text>'
         % M]

    s.append(rect(-5.5, -5.5, 5.5, 5.5, "#fbfbfc", "#d4d4d8", 1.2, 6))
    s.append(rect(-3, -3, 3, 3, "#eef3f6", "#cbd5dd", 1))
    s.append(rect(-3, -3, 0, 3, "#fbeceb", "none"))
    s.append(rect(0, -3, 3, 3, "#eaf2fb", "none"))
    s.append(rect(-1.5, -1.5, 1.5, 1.5, "#dfe9ef", "#c2d0da", 1))
    # 西侧坡道（北低南高）+ 传递区，按规则 2.15/2.18
    rw = L.RAMP["width"] / 2
    ry_lo, ry_hi = sorted((L.RAMP["y0"], L.RAMP["y1"]))
    s.append(rect(L.RAMP["x"] - rw, ry_lo, L.RAMP["x"] + rw, ry_hi,
                  "#d3dee6", "#c2d0da", 1))
    xmin, ymin, xmax, ymax = L.TRANSFER_RECT
    s.append(rect(xmin, ymin, xmax, ymax, "#fff4d6", "#e3c66b", 1))
    for (x0, y0, x1, y1) in L.L1_PUBLIC_RECTS:
        s.append(rect(x0, y0, x1, y1, "#fbf3d3", "#e3c66b", 1))
    # 上行箭头：从坡底（北）指向坡顶（南）
    ax = px(L.RAMP["x"])
    s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
             'stroke="#94a3b8" stroke-width="2"/>'
             % (ax, py(L.RAMP["y0"] - 0.30), ax, py(L.RAMP["y1"] + 0.30)))
    s.append('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" '
             'fill="#94a3b8"/>'
             % (ax, py(L.RAMP["y1"] + 0.05),
                ax - 5, py(L.RAMP["y1"] + 0.30),
                ax + 5, py(L.RAMP["y1"] + 0.30)))
    s.append('<text x="%.1f" y="%.1f" font-size="9" fill="#64748b" '
             'text-anchor="start">坡道上行</text>'
             % (ax + 8, py((L.RAMP["y0"] + L.RAMP["y1"]) / 2)))

    for (x0, y0, x1, y1) in L.START_ZONES_RED:
        s.append(rect(x0, y0, x1, y1, "#fde8e8", "#e8b4b4", 1))
    s.append(rect(L.STORAGE_RED[0], L.STORAGE_RED[1],
                  L.STORAGE_RED[2], L.STORAGE_RED[3],
                  "#f7f3ed", "#e1d5c6", 1))

    s.append('<circle cx="%.1f" cy="%.1f" r="8" fill="#fafafa" '
             'stroke="#b9b9c0" stroke-width="1"/>' % (px(0), py(0)))
    s.append('<text x="%.1f" y="%.1f" font-size="10" fill="#52525B" '
             'text-anchor="middle">中心基座</text>'
             % (px(0), py(0) + 20))

    for t in L.TOWERS:
        n = stacks[t["id"]]
        fill = ["#ffffff", "#d8f3e4", "#a9e6c6", "#5fd394"][min(n, 3)]
        s.append(rect(t["x"] - 0.18, t["y"] - 0.18, t["x"] + 0.18,
                      t["y"] + 0.18, fill, "#9aa5ad", 1, 3))
        s.append('<text x="%.1f" y="%.1f" font-size="9" fill="#3f3f46" '
                 'text-anchor="middle">%s</text>'
                 % (px(t["x"]), py(t["y"]) + 3, n))

    # 红蓝隔板（x=0，公共区处断开）与 L2 自举点
    for (y0, y1) in ((-5.5, -4.95), (-3.85, 3.75), (4.85, 5.5)):
        s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                 'stroke="#8a6d3b" stroke-width="1.6" stroke-dasharray="4 3"/>'
                 % (px(0), py(y0), px(0), py(y1)))
    for (a, b) in ((-2.1, -1.5), (1.5, 2.1)):
        s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                 'stroke="#8a6d3b" stroke-width="2.6"/>'
                 % (px(0), py(a), px(0), py(b)))
    lx = (L.L2_LIFT["x_lo"] + L.L2_LIFT["x_hi"]) / 2
    ly = L.L2_LIFT["y"]

    s.append(poly(tr, "#2563eb", 2.4))
    s.append(poly(br, "#dc2626", 2.4))

    # L2 自举点（画在轨迹之上，方便看清）
    s.append('<circle cx="%.1f" cy="%.1f" r="6" fill="#ffffff" '
             'stroke="#7c3aed" stroke-width="2"/>'
             % (px(lx), py(ly)))
    s.append('<circle cx="%.1f" cy="%.1f" r="2" fill="#7c3aed"/>'
             % (px(lx), py(ly)))
    s.append('<text x="%.1f" y="%.1f" font-size="10" fill="#6d28d9" '
             'stroke="#ffffff" stroke-width="3" paint-order="stroke" '
             'text-anchor="end">L2 自举点</text>'
             % (px(lx) - 9, py(ly) + 3))

    for name, p in blocks.items():
        if name == "stone_ball":
            s.append('<circle cx="%.1f" cy="%.1f" r="4" fill="#facc15" '
                     'stroke="#a16207" stroke-width="1"/>'
                     % (px(p[0]), py(p[1])))
            continue
        col = "#7c3aed" if name.startswith("top_") else "#94a3b8"
        s.append('<circle cx="%.1f" cy="%.1f" r="2.4" fill="%s" opacity="0.75"/>'
                 % (px(p[0]), py(p[1]), col))

    # 图例
    ly = 746
    s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#dc2626" '
             'stroke-width="3"/>' % (M, ly, M + 26, ly))
    s.append('<text x="%d" y="%d" font-size="12" fill="#171717">BR 轨迹</text>'
             % (M + 34, ly + 4))
    s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#2563eb" '
             'stroke-width="3"/>' % (M + 140, ly, M + 166, ly))
    s.append('<text x="%d" y="%d" font-size="12" fill="#171717">TR 轨迹</text>'
             % (M + 174, ly + 4))
    s.append(rect(0.0, 0.0, 0.0, 0.0, "none"))
    for i, (lbl, col) in enumerate((("0 块", "#ffffff"), ("1 块", "#d8f3e4"),
                                    ("2 块", "#a9e6c6"), ("3 块", "#5fd394"))):
        bx = M + 272 + i * 82
        s.append('<rect x="%d" y="%d" width="16" height="16" rx="2" fill="%s" '
                 'stroke="#9aa5ad"/>' % (bx, ly - 12, col))
        s.append('<text x="%d" y="%d" font-size="11" fill="#52525B">%s</text>'
                 % (bx + 22, ly, lbl))
    s.append('<text x="%d" y="%d" font-size="11" fill="#52525B">'
             '黄框＝传递区　箭头方向＝机器人朝向</text>'
             % (M, ly + 26))
    s.append('<text x="%d" y="%d" font-size="11" fill="#52525B">'
             '紫点＝天空块　灰点＝塔基/中段</text>' % (M + 330, ly + 26))
    s.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(s))


def render_iso(row, info, path):
    """等轴测渲染：比俯视图更像“截图”，能看出塔的高度和分层。"""
    w, h = 1000, 720
    s, zk = 50.0, 1.6          # zk：层高放大系数，否则塔看起来像纸片
    OX, OY = 500, 440

    def P(x, y, z):
        return (OX + (x - y) * 0.866 * s,
                OY - ((x + y) * 0.5 - z * zk) * s)

    def pts(vs):
        return " ".join("%.1f,%.1f" % P(*v) for v in vs)

    def face(vs, fill, stroke="none", sw=0.7):
        return ('<polygon points="%s" fill="%s" stroke="%s" '
                'stroke-width="%.1f" stroke-linejoin="round"/>'
                % (pts(vs), fill, stroke, sw))

    def box(x0, y0, x1, y1, z0, z1, top, side, edge="none"):
        # 相机在 -x/-y 一侧：可见顶面、南面（y0）、西面（x0）
        return "".join([
            face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
                 top, edge),
            face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
                 side, edge),
            face([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
                 side, edge),
        ])

    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
           'viewBox="0 0 %d %d" font-family="PingFang SC, system-ui, '
           'sans-serif">' % (w, h, w, h),
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<text x="40" y="28" font-size="17" fill="#171717">'
           '第 %d 轮终局等轴测视图 · 得分 %d</text>' % (info["episode"],
                                                       info["score"]),
           '<text x="40" y="48" font-size="12" fill="#52525B">'
           'L1 平台 6×6 m / L2 平台 3×3 m / 西侧坡道 / 传递区在坡顶'
           '</text>']

    out.append(face([(-5.5, -5.5, 0), (5.5, -5.5, 0), (5.5, 5.5, 0),
                     (-5.5, 5.5, 0)], "#f4f4f5", "#dedee3"))
    # 红队西半场 / 蓝队东半场
    out.append(face([(-5.5, -5.5, 0.002), (0, -5.5, 0.002), (0, 5.5, 0.002),
                     (-5.5, 5.5, 0.002)], "#fdf1f0", "none"))
    out.append(face([(0, -5.5, 0.002), (5.5, -5.5, 0.002), (5.5, 5.5, 0.002),
                     (0, 5.5, 0.002)], "#eef5fd", "none"))
    for (x0, y0, x1, y1) in L.START_ZONES_RED:
        out.append(face([(x0, y0, 0.004), (x1, y0, 0.004),
                         (x1, y1, 0.004), (x0, y1, 0.004)],
                        "#fde8e8", "#e8b4b4"))

    out.append(box(-3, -3, 3, 3, 0.0, 0.6, "#dce8f4", "#b9c8d6", "#a9b9c8"))
    # L1 台面同样按红（西）/蓝（东）分色
    out.append(face([(-3, -3, 0.601), (0, -3, 0.601), (0, 3, 0.601),
                     (-3, 3, 0.601)], "#fbeceb", "none"))
    out.append(face([(0, -3, 0.601), (3, -3, 0.601), (3, 3, 0.601),
                     (0, 3, 0.601)], "#eaf2fb", "none"))
    out.append(box(-1.5, -1.5, 1.5, 1.5, 0.6, 0.9, "#b9cfe2", "#8fa9c0",
                   "#7f9bb3"))

    # 坡道靠近相机，放在平台之后画
    rw = L.RAMP["width"] / 2
    ramp = [(L.RAMP["x"] - rw, L.RAMP["y0"], L.RAMP["z0"]),
            (L.RAMP["x"] + rw, L.RAMP["y0"], L.RAMP["z0"]),
            (L.RAMP["x"] + rw, L.RAMP["y1"], L.RAMP["z1"]),
            (L.RAMP["x"] - rw, L.RAMP["y1"], L.RAMP["z1"])]
    out.append(face(ramp, "#cfdae3", "#b6c6d3"))
    tx0, ty0, tx1, ty1 = L.TRANSFER_RECT
    out.append(box(tx0, ty0, tx1, ty1, 0.6, 0.62, "#fdf1cf", "#e3c66b"))
    # 中央基座与五色石基座
    out.append(box(-0.18, -0.18, 0.18, 0.18, 0.9, 1.12, "#d6d3d1", "#a8a29e"))
    out.append(box(-0.20, 4.10, 0.20, 4.50, 0.0, 0.55, "#d6d3d1", "#a8a29e"))

    items = []
    for name, p in row["b"].items():
        if name == "stone_ball":
            items.append((p[0] + p[1], "block", p, L.STONE_R + 0.02,
                          "#facc15", "#a16207"))
            continue
        if name.startswith("top_"):
            top, side = "#b39ddb", "#8f79b8"
            hz = L.TOP_HALF
        else:
            top, side = "#e07a7a", "#b85c5c"
            hz = L.BLOCK_HALF
        items.append((p[0] + p[1], "block", p, hz, top, side))
    for key, col, side in (("br", "#dc2626", "#a51f1f"),
                           ("tr", "#2563eb", "#1c4bb0")):
        q = row.get(key)
        if q:
            items.append((q[0] + q[1] + 0.02, "robot", q, None, col, side))
    items.sort(key=lambda it: -it[0])     # 远的先画，近的后画
    for _d, kind, p, hz, top, side in items:
        if kind == "block":
            out.append(box(p[0] - 0.175, p[1] - 0.175,
                           p[0] + 0.175, p[1] + 0.175,
                           p[2] - hz, p[2] + hz, top, side, "#00000033"))
        else:
            out.append(box(p[0] - 0.25, p[1] - 0.22,
                           p[0] + 0.25, p[1] + 0.22,
                           p[2], p[2] + 0.34, top, side, "#00000055"))

    # 三维图里不再叠文字标签：8 座塔的标签会互相压住，塔高/颜色本身可读，
    # 具体块数看俯视图。

    ly = 84
    for bx, col, label in ((700, "#dc2626", "BR"),
                           (762, "#2563eb", "TR"),
                           (824, "#e07a7a", "塔基/中段"),
                           (930, "#b39ddb", "天空块")):
        out.append('<rect x="%d" y="%d" width="14" height="14" rx="2" '
                   'fill="%s"/>' % (bx, ly - 11, col))
        out.append('<text x="%d" y="%d" font-size="12" fill="#171717">%s'
                   '</text>' % (bx + 22, ly, label))
    out.append('<text x="700" y="%d" font-size="11" fill="#52525B">'
               '3 块 = 塔基+中段+天空块，满塔</text>' % (ly + 22))
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))


def render_scores(history, path):
    w, h = 760, 260
    maxv = max(1, max(x["score"] for x in history))
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
         'viewBox="0 0 %d %d" font-family="PingFang SC, system-ui, '
         'sans-serif">' % (w, h, w, h),
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         '<text x="50" y="28" font-size="16" fill="#171717">'
         '练习轮次得分（无对手空场）</text>']
    base = 200
    bw = 64
    for i, ep in enumerate(history):
        x = 90 + i * 120
        bh = 150.0 * ep["score"] / maxv
        s.append('<rect x="%d" y="%.1f" width="%d" height="%.1f" rx="4" '
                 'fill="#0FDC78"/>' % (x, base - bh, bw, bh))
        s.append('<text x="%d" y="%.1f" font-size="12" fill="#004D26" '
                 'text-anchor="middle">%d</text>'
                 % (x + bw / 2, base - bh - 8, ep["score"]))
        s.append('<text x="%d" y="%d" font-size="11" fill="#52525B" '
                 'text-anchor="middle">第 %d 轮</text>'
                 % (x + bw / 2, base + 18, ep["episode"]))
        s.append('<text x="%d" y="%d" font-size="10" fill="#71717a" '
                 'text-anchor="middle">罚 %d</text>'
                 % (x + bw / 2, base + 34,
                    len(ep["penalties"]) + len(ep["tr_penalties"])))
    s.append('<line x1="50" y1="%d" x2="710" y2="%d" stroke="#d4d4d8"/>'
             % (base, base))
    s.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(s))


def to_png(svg_path, scale=2.0):
    """把 SVG 转成 PNG：远程预览通常不支持 SVG。"""
    try:
        import cairosvg
    except ImportError:
        return None
    with open(svg_path, "r", encoding="utf-8") as fh:
        txt = fh.read()
    # 容器里没有 PingFang，替换成已安装的 Noto CJK 才能显示中文
    txt = txt.replace("PingFang SC, system-ui, sans-serif",
                      "Noto Sans CJK SC, Noto Sans, sans-serif")
    png = svg_path[:-4] + ".png"
    cairosvg.svg2png(bytestring=txt.encode("utf-8"), write_to=png,
                     scale=scale, background_color="white")
    return png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0,
                    help="0 = 自动选分数最高的一轮")
    args = ap.parse_args()

    with open(os.path.join(OUT, "report.json"), "r", encoding="utf-8") as fh:
        report = json.load(fh)
    history = report["episodes"]
    if args.episode:
        info = next(e for e in history if e["episode"] == args.episode)
    else:
        info = max(history, key=lambda e: e["score"])

    trail = []
    with open(os.path.join(OUT, info["poses"]), "r", encoding="utf-8") as fh:
        for line in fh:
            trail.append(json.loads(line))
    row = {"b": trail[-1]["b"] if trail else {}, "_trail": trail,
           "br": trail[-1].get("br") if trail else None,
           "tr": trail[-1].get("tr") if trail else None}

    field_svg = os.path.join(OUT, "ep_%02d_field.svg" % info["episode"])
    iso_svg = os.path.join(OUT, "ep_%02d_iso.svg" % info["episode"])
    score_svg = os.path.join(OUT, "scores.svg")
    render_field(row, info, field_svg)
    render_iso(row, info, iso_svg)
    render_scores(history, score_svg)
    for path in (field_svg, iso_svg, score_svg):
        print(path)
        png = to_png(path)
        if png:
            print(png)


if __name__ == "__main__":
    main()
