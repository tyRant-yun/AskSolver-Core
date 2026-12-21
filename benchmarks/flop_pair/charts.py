"""Dependency-free vector figures from the CSV tables."""

import argparse
import csv
import html
from math import ceil
from pathlib import Path

INK = "#142F3B"
SUB = "#496471"
GRID = "#DBE5E7"
GREY = "#697F8A"
BLUE = "#3F61B0"
GREEN = "#007F70"
AMBER = "#B25419"
LIGHT = "#EEF5F5"
PALE = "#EAF6F2"
WHITE = "#FFFFFF"
NAMES = {"fixed": "固定", "locked": "预排搜索", "adaptive": "反馈搜索"}
COLOR = {"fixed": GREY, "locked": BLUE, "adaptive": GREEN}
LABEL = {"8h7d2c": "开发牌    8h 7d 2c", "Ks9s4h": "留出牌    Ks 9s 4h"}
BOARDS = tuple(LABEL)
FONT = "Microsoft YaHei, DengXian, Noto Sans CJK SC, sans-serif"


def data(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(x):
    return f"{float(x):.1f}".removesuffix(".0")


def money(pair):
    return f"{int(pair['small']) / 100:.2f} + {int(pair['large']) / 100:.2f}"


class Canvas:
    def __init__(self, w, h, title, desc):
        self.w = w
        self.h = h
        self.s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
            f"<title>{html.escape(title)}</title><desc>{html.escape(desc)}</desc>",
        ]
        self.rect(0, 0, w, h, WHITE)
        self.text(44, 48, title, 30, INK, True)
        self.text(44, 84, desc, 18, SUB)
        self.line(44, 109, w - 44, 109, GRID, 1.5)

    def rect(self, x, y, w, h, c):
        self.s.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}"/>'
        )

    def line(self, x, y, a, b, c=GRID, n=1, dash=""):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.s.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" stroke="{c}" stroke-width="{n}"{attr}/>'
        )

    def text(self, x, y, s, size=18, c=INK, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        self.s.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}" font-family="{FONT}">{html.escape(str(s))}</text>'
        )

    def dot(self, x, y, r, c, stroke=WHITE, n=1.7):
        self.s.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="{n}"/>'
        )

    def save(self, path):
        self.s.append("</svg>")
        path.write_text("\n".join(self.s) + "\n", encoding="utf-8", newline="\n")


def path_chart(source, target):
    raw = data(source, "steps")
    chart = Canvas(
        1440,
        874,
        "翻牌首注的两档金额如何移动",
        "横轴为实际试算顺序。纵轴为占 5 bb 底池的百分比。前 4 步独立重跑同一设计，第 5 步起反馈组使用该组已测的 IP 根 EV。",
    )
    chart.line(720, 135, 720, 814, GRID, 1.5)
    for i, (name, color) in enumerate(
        (("共同起点", GREY), ("预排", BLUE), ("反馈", GREEN))
    ):
        x = 918 + 153 * i
        chart.line(x, 40, x + 34, 40, color, 3, "6 4" if i == 1 else "")
        chart.dot(x + 17, 40, 5, color)
        chart.text(x + 42, 47, name, 17, color, True)
    for col, board in enumerate(BOARDS):
        base = 45 + col * 710
        chart.text(base, 151, LABEL[board], 23, INK, True)
        lines = {
            k: [r for r in raw if r["board"] == board and r["arm"] == k]
            for k in ("locked", "adaptive")
        }
        picked = {
            k: next(q for q in v if q["selected"] == "True") for k, v in lines.items()
        }

        def xx(k):
            return base + 68 + 79 * k

        for band, (field, label, lo, hi) in enumerate(
            (("small", "较小档", 20, 100), ("large", "较大档", 30, 150))
        ):
            top = 210 + 226 * band

            def yy(value):
                return top + 161 - (value - lo) * 161 / (hi - lo)

            chart.text(base, top - 17, label, 17, SUB, True)
            chart.rect(xx(3) + 39.5, top, 79 * 3.5 + 12, 161, PALE)
            for j in range(5):
                tick = lo + j * (hi - lo) / 4
                y = yy(tick)
                chart.text(xx(0) - 13, y + 5, f"{tick:.0f}%", 15, SUB, False, "end")
                chart.line(xx(0), y, xx(7) + 11, y)
            for arm, rows in lines.items():
                prev = None
                for k, row in enumerate(rows):
                    x, y = xx(k), yy(int(row[field]) / 5)
                    if not 0 <= y - top <= 161.01:
                        raise ValueError("figure price out of axis range")
                    c = GREY if k < 4 else COLOR[arm]
                    if k >= 4 or arm == "locked":
                        if prev:
                            chart.line(
                                *prev,
                                x,
                                y,
                                c,
                                3,
                                "7 4" if k >= 4 and arm == "locked" else "",
                            )
                    prev = (x, y)
            for arm, rows in lines.items():
                for k, row in enumerate(rows):
                    x, y = xx(k), yy(int(row[field]) / 5)
                    if k >= 4 or arm == "locked":
                        c = GREY if k < 4 else COLOR[arm]
                        chart.dot(x, y, 5.8, c)
                    if row["selected"] == "True":
                        chart.dot(
                            x, y, 11 if arm == "locked" else 14, "none", COLOR[arm], 2.2
                        )
            if band == 1:
                for k in range(8):
                    chart.text(xx(k), top + 189, str(k + 1), 17, SUB, False, "middle")
        for j, k in enumerate(picked):
            row = picked[k]
            y = 682 + j * 49
            chart.line(base, y - 29, base + 630, y - 29)
            chart.text(base, y, NAMES[k], 18, COLOR[k], True)
            chart.text(base + 112, y, f"第 {row['step']} 步", 17, SUB)
            chart.text(base + 245, y, row["menu"].replace("+", " + "), 19, INK, True)
            chart.text(base + 615, y, money(row) + " bb", 18, INK, False, "end")
        nxt = lines["adaptive"][4]
        chart.text(
            base, 793, "第 5 步首次联动试价    " + money(nxt) + " bb", 18, GREEN, True
        )
    chart.line(44, 824, 1396, 824)
    chart.text(
        44,
        854,
        "空心环标出各路线的入围组合。折线连接相邻试算，不表示两点之间的金额已经求解。",
        17,
        SUB,
    )
    chart.save(target / "trajectory.svg")


def cost_chart(source, target):
    rows = data(source, "routes")
    s = Canvas(
        1480,
        874,
        "同预算下的总耗时与可保证收益",
        "左侧计入试算、640 轮重训和共同复验。右侧为各受限博弈的值区间，横轴相对该牌面固定组的根 EV，单位为千分之一 bb。",
    )
    for j, (title, c) in enumerate(
        (("初筛", "#ACC3C9"), ("三街重训", GREEN), ("共同复验", "#D69451"))
    ):
        x = 964 + 137 * j
        s.rect(x, 33, 25, 13, c)
        s.text(x + 32, 46, title, 17, SUB, True)
    s.text(44, 149, "路线与入围价", 18, SUB, True)
    s.text(329, 149, "墙钟秒数", 18, SUB, True)
    s.text(923, 149, "下界      ● 根 EV      上界", 18, SUB, True)
    s.text(1425, 149, "保证值 / bb", 18, SUB, True, "end")
    limit = ceil(max(float(r["charged_s"]) for r in rows) / 300) * 300
    for j, board in enumerate(BOARDS):
        batch = [r for r in rows if r["board"] == board]
        fixed = next(r for r in batch if r["arm"] == "fixed")
        baseline = float(fixed["own_ev"])
        dist = max(
            abs(float(r[f]) - baseline) * 1000 for r in batch for f in ("U", "L")
        )
        extent = max(2, ceil(dist * 1.08))

        def x(v):
            return 1061 + 163 * v / extent

        def tm(v):
            return 329 + 389 * v / limit

        y = 185 + j * 303
        s.rect(42, y - 15, 1396, 38, LIGHT)
        s.text(54, y + 11, LABEL[board], 20, INK, True)
        s.text(1426, y + 11, f"固定组 EV   {baseline:.6f} bb", 17, INK, False, "end")
        for k in range(5):
            t = limit * k / 4
            s.line(tm(t), y + 43, tm(t), y + 213)
            s.text(tm(t), y + 240, str(round(t)), 15, SUB, False, "middle")
            delta = extent * (k - 2) / 2
            s.line(
                x(delta),
                y + 43,
                x(delta),
                y + 213,
                GREY if not delta else GRID,
                1.5 if not delta else 1,
                "5 4" if not delta else "",
            )
            s.text(x(delta), y + 240, fmt(delta), 15, SUB, False, "middle")
        for i, row in enumerate(batch):
            arm = row["arm"]
            c = COLOR[arm]
            base = y + 64 + 61 * i
            s.text(46, base + 6, NAMES[arm], 18, c, True)
            s.text(159, base + 6, row["menu"].replace("+", " + "), 17)
            time = float(row["charged_s"])
            screen = float(row["screen_s"])
            joint = float(row["common_s"])
            for a, b, color in (
                (0, screen, "#ACC3C9"),
                (screen, time - joint, GREEN),
                (time - joint, time, "#D69451"),
            ):
                s.rect(tm(a), base - 9, tm(b) - tm(a), 18, color)
            s.text(802, base + 6, f"{time:.1f}", 18, INK, True, "end")
            a, b, d = [
                x((float(row[k]) - baseline) * 1000) for k in ("L", "U", "own_ev")
            ]
            s.line(a, base, b, base, c, 4)
            for m in [a, b]:
                s.line(m, base - 8, m, base + 8, c, 2.5)
            s.dot(d, base, 7, c)
            s.text(1422, base + 6, f"{float(row['L']):.6f}", 18, INK, True, "end")
    s.line(44, 771, 1434, 771)
    s.text(
        44,
        808,
        "下界等于 IP 已训练策略在联合树中面对 BB 最佳回应的收益。上界来自受限树内 IP 对重训 BB 的最佳回应。",
        18,
        SUB,
    )
    s.text(
        44,
        841,
        "区间重叠时无法判定受限均衡价值的高低。每张牌的横轴单独定标。仅在同一牌面内比较。",
        18,
        SUB,
    )
    s.save(target / "cost-quality.svg")


def figures(source, target):
    target.mkdir(exist_ok=True, parents=True)
    path_chart(source, target)
    cost_chart(source, target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    figures(a.tables, a.out)
