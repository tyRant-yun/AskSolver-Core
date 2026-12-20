"""Render a portable vector figure of measured GPU checkpoints."""
import json
from math import log10
from pathlib import Path

HERE=Path(__file__).parent
COLORS=["#146678","#bb5225"]


def render(jobs):
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="510" viewBox="0 0 1000 510">',
           '<title>DCFR convergence on Qs 9s 4h</title>',
           '<desc>Half NashConv rises at round 224 for both variants. Additional samples after round 448 are shown as hollow circles.</desc>',
           '<rect width="1000" height="510" fill="#fbfbf8"/>',
           '<g font-family="Segoe UI, Arial, sans-serif" fill="#172e36">']
    def label(x,y,s,size=14,anchor="start",weight=400,color="#172e36"):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{s}</text>')
    def line(x,y,X,Y,c,dash="none",w=1):
        lines.append(f'<path d="M{x},{y} L{X},{Y}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
    label(44,38,"Quality at measured checkpoints",25,weight=650)
    label(44,65,"Qs 9s 4h   /   671 × 451   /   GPU half NashConv, % of root pot   /   log scale",15)
    for i,color in enumerate(COLORS):
        x=712+128*i
        line(x,36,x+26,36,color,w=3)
        label(x+34,41,f"γ = {i+2}",16,weight=650,color=color)
    X=lambda r:96+(r-64)*850/704
    Y=lambda v:95+(log10(2.5)-log10(v))*312/(log10(2.5)-log10(.025))
    for value in [2,1,.5,.2,.1,.05,.03]:
        y=Y(value)
        strong=value==.1
        line(96,y,946,y,"#475f69" if strong else "#d6e0df","6,5" if strong else "none",1.7 if strong else 1)
        label(83,y+5,str(value),14,"end",650 if strong else 400)
    for r in [64,128,192,224,288,384,448,512,640,768]:
        label(X(r),434,str(r),13,"middle")
    label(946,458,"Training rounds",14,"end")
    label(943,Y(.1)-9,"Standard 0.1%",13,"end")
    for i,color in enumerate(COLORS):
        series={}
        for j in jobs:
            if j["gamma"]!=i+2: continue
            for c in j["curve"]:
                series[c["rounds"]]=c["half_pct"]
        points=[(r,round(X(r),2),round(Y(v),2)) for r,v in sorted(series.items())]
        path=" ".join(f"{x},{y}" for _,x,y in points)
        lines.append(f'<polyline points="{path}" stroke="{color}" stroke-width="2.6" fill="none" stroke-linejoin="round"/>')
        for r,x,y in points:
            fill="#fbfbf8" if r in (464,480,496) else color
            lines.append(f'<circle cx="{x}" cy="{y}" r="3.6" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
    label(44,488,"Hollow points come from a follow-up run. Lines connect observations only. Final quality was checked separately in FP64.",14)
    return "\n".join(lines+["</g></svg>",""])


if __name__=="__main__":
    cases=json.loads((HERE/"results/measurements.json").read_bytes())
    (HERE/"results/convergence.svg").write_text(render(cases["jobs"]),encoding="utf-8",newline="\n")
