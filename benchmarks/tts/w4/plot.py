"""Plot training and the remaining time on one scale, with individual repeats."""
from math import ceil
from pathlib import Path
from statistics import mean
from verify import HERE, verify


def chart(data):
    points = []
    for board,rows in data["panel"].items():
        for label,pair in (("γ = 2", [rows[0],rows[3]]),("γ = 3",rows[1:3])):
            points.append((board, label, pair))
    limit = max(120, 30 * ceil(max(r["tts_s"] for _,_,p in points for r in p)/30))
    scale = 600/limit
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="465" viewBox="0 0 980 465">',
           '<title>两张开发牌面的训练和首次达标查询耗时</title>',
           '<rect width="980" height="465" fill="#f7fafc"/>',
           '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#142b43">']

    def label(x,y,s,size=15,bold=400,fill="#142b43",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{fill}" text-anchor="{anchor}">{s}</text>')

    def rect(x,y,w,h,color):
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    label(32,43,"相同质量下，首查耗时如何变化？",24,700)
    label(32,74,"同树半 NashConv ≤ 0.1% 根底池   ·   每组两次   ·   单位为秒",14)
    for x,color,name in ((32,"#17667b","训练"),(129,"#8ccab9","训练外开销"),(286,"#d78319","两次实测")):
        rect(x,98,11,11,color)
        label(x+18,109,name,14)
    label(941,109,"W4 目标 ≤ 90 秒",14,600,"#9a4b35","end")
    for i in range(0,limit+1,30):
        x=206+scale*i
        rect(x,138,1,252,"#cfdae1")
        label(x,414,i,13,400,"#536a7a","middle")
    for i,(board,name,pair) in enumerate(points):
        y=151+i*60+(i//2)*14
        if i%2==0:
            label(32,y+22,board,16,600)
        label(126,y+22,name,16)
        if not all(r["passed"] for r in pair):
            label(220,y+22,"未达质量要求，均值留空",15)
            continue
        train=mean(r["train_s"] for r in pair)
        total=mean(r["tts_s"] for r in pair)
        rect(206,y,train*scale,30,"#17667b")
        rect(206+train*scale,y,(total-train)*scale,30,"#8ccab9")
        for j,r in enumerate(pair):
            svg.append(f'<circle cx="{206+r["tts_s"]*scale:.2f}" cy="{y+9+12*j}" r="4.5" fill="#d78319" stroke="white"/>')
        label(941,y+21,f'{total:.2f} s · {pair[0]["rounds"]} 轮',15,600,"#142b43","end")
    x=206+90*scale
    svg.append(f'<path d="M{x:.2f} 130 v260" stroke="#af5336" stroke-width="2" stroke-dasharray="5 5"/>')
    label(32,449,"柱长为两次平均值。训练外开销包含检查点、归档、独立复验和首查。橙点显示每次实测。",14)
    return "\n".join(svg+["</g></svg>",""])


if __name__=="__main__":
    path=HERE/"results"
    (path/"elapsed.svg").write_bytes(chart(verify(path)).encode("utf8"))
