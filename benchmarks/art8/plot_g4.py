"""Plot each measured solve time divided by its published ART/GTO reference."""
import json
from math import ceil
from statistics import median

from fixture import HERE, KEYS, require


def chart(g1, g4):
    pairs = [(g1[k]["ratio"], g4[k]["ratio"]) for k in KEYS]
    require(all(old > 0 and new > 0 for old, new in pairs), "expected eight paired scores")
    limit = max(3, ceil(max(map(max, pairs)) / 3) * 3)

    def x(value):
        return round(110 + 655 * value / limit, 2)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 516" role="img">',
           '<title>ART8 solve times relative to ART/GTO. Lower is faster.</title>',
           '<rect width="1000" height="516" fill="#f8fafb"/>',
           '<g font-family="Segoe UI,Helvetica,Arial,sans-serif" fill="#162c3b">',
           '<text x="34" y="44" font-size="26" font-weight="700">Time to quality</text>',
           '<text x="34" y="72" font-size="16">Multiple of published ART/GTO time · lower is faster</text>',
           '<text x="965" y="46" text-anchor="end" font-size="22" font-weight="700">'
           f'Median   {median(p[0] for p in pairs):.2f}× → {median(p[1] for p in pairs):.2f}×</text>',
           '<g font-size="16" text-anchor="middle">']
    for tick in [1, *range(3, limit + 1, 3)]:
        color = "#886026" if tick == 1 else "#5f7081"
        label = "ART 1×" if tick == 1 else f"{tick}×"
        svg += [f'<path d="M{x(tick)} 120v338" stroke="{color}" opacity="0.3"/>',
                f'<text x="{x(tick)}" y="109" fill="{color}">{label}</text>']
    svg += ['<text x="850" y="109" fill="#52657d">G1</text>',
            '<text x="935" y="109" fill="#007064" font-weight="700">G4</text>']
    for i, (old, new) in enumerate(pairs):
        y = 141 + 42 * i
        svg += [f'<text x="34" y="{y+6}" font-weight="600" text-anchor="start">{KEYS[i]}</text>',
                f'<path d="M{x(old)} {y}H{x(new)}" stroke="#8bbdb5" stroke-width="4"/>',
                f'<circle cx="{x(old)}" cy="{y}" r="6" fill="#fff" stroke="#52657d" stroke-width="3"/>',
                f'<circle cx="{x(new)}" cy="{y}" r="8" fill="#00796c"/>',
                f'<text x="850" y="{y+6}" fill="#52657d">{old:.2f}×</text>',
                f'<text x="935" y="{y+6}" fill="#007064" font-weight="700">{new:.2f}×</text>']
    svg += ['</g><text x="34" y="490" font-size="15" fill="#52657d">'
            'One run per version · RTX 4070 SUPER · reconstructed trees · independent Riverline replay'
            '</text></g></svg>']
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    original = json.loads((HERE / "results.json").read_text("utf8"))
    current = json.loads((HERE / "g4.json").read_text("utf8"))["full"]
    (HERE / "g4.svg").write_text(chart(original, current), encoding="utf8", newline="\n")
