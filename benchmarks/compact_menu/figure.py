"""Draw the uncertainty ranges and observed memory from the checked CSVs."""
import csv
from pathlib import Path
import argparse
from xml.sax.saxutils import escape


def draw(root):
    def load(file):
        with (root/(file+'.csv')).open() as f:
            return list(csv.DictReader(f))
    games = {r['job']:r for r in load('roots')}
    losses = load('losses')
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="744" viewBox="0 0 1080 744">',
           '<title>主样本翻牌根的损失区间与实测显存</title>',
           '<rect width="1080" height="744" fill="#f5f7f8"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#152c3c">']
    def text(x,y,s,size=16,color='#17324a',align='start',weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{escape(str(s))}</text>')
    def rect(x,y,w,h,color,r=6):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')
    def line(x,y,a,b,c,sw=1):
        out.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{sw}" stroke-linecap="round"/>')
    teal,blue,muted = '#02756c','#3e5d9f','#526778'
    text(40,39,'RIVERLINE    /    GPU    01      •      8♥  7♦  2♣      /      HU  3-BET',14,teal,weight=700)
    text(40,85,'增减下注尺度，翻牌根能分辨多少收益？',32,weight=700)
    text(41,117,'点为受限方 EV 损失估计，线为两棵树的最佳响应给出的上下界。右侧数据来自同一轮完整三街实算。',16,muted)
    rect(32,145,1016,321,'#ffffff',12)
    text(54,181,'单席受限，对手保留较宽菜单 U',19,weight=700)
    text(1008,181,'单位  bb   /   越小越好',15,muted,'end')
    scale = lambda x: 282+1410*x
    for v in [0,.1,.2,.3,.4]:
        x = scale(v)
        line(x,220,x,447,'#d7e0e4')
        text(x,212,f'{v:.1f}',13,muted,'middle')
    text(1008,212,'点估计  [下界, 上界]',13,muted,'end')
    for i,r in enumerate(losses):
        tag = r['role']
        role = dict(H='手工',C='入选',D='翻牌加半池')[tag]
        seat = int(r['seat'])
        a,b,v = [float(r[k]) for k in ('lo_bb','hi_bb','loss_point_bb')]
        y = 240+36*i
        color = teal if not seat else blue
        text(54,y+5,role,16)
        text(186,y+5,['BB','SB'][seat],15,color,weight=700)
        line(scale(a),y,scale(b),y,color,4)
        for x in [a,b]:line(scale(x),y-6,scale(x),y+6,color,2)
        out.append(f'<circle cx="{scale(v)}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="2"/>')
        text(1008,y+5,f'{v:+.3f}   [{a:.3f}, {b:.3f}]',15,align='end')
    rect(32,482,1016,210,'#ffffff',12)
    text(54,519,'整卡显存采样峰值',19,weight=700)
    text(1008,519,'GiB   /   含系统与其他程序',15,muted,'end')
    for idx,(key,title) in enumerate([('rb-HH','手工 H'),('rb-CC','入选 C'),('rb-UU','共用裁判 U')]):
        y = 548+idx*43
        g = games[key]
        peak = int(g['peak_used'])/2**30
        text(54,y+8,title,16)
        rect(222,y-7,600,17,'#edf1f3')
        rect(222,y-7,60*peak,17,teal if key=='rb-CC' else '#668198')
        text(840,y+8,f'{peak:.2f}',16,weight=700)
        text(1008,y+8,f"{int(g['nodes']):,} 节点",15,muted,'end')
    text(222,675,'0',13,muted)
    text(822,675,'10 GiB 预算',13,muted,'end')
    text(41,724,'U 仅覆盖本轮动作并集及翻牌 50% 档。区间反映迭代误差，未覆盖相对六档全树的删档损失。',15,muted)
    return '\n'.join(out+['</g></svg>',''])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results')
    args = parser.parse_args()
    folder = args.out
    data = draw(folder).encode()
    path = folder/'roots.svg'
    if args.check:
        if path.read_bytes()!=data:raise ValueError('stale chart')
    else:
        with path.open('xb') as f:f.write(data)
