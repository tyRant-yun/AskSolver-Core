"""Render the reported samples and Nash bounds directly from the checked CSVs."""
from collect import records
from pathlib import Path
from xml.etree import ElementTree
import sys


def generate(folder):
    costs=records(folder/'resources.csv')
    games={r['job']:r for r in records(folder/'roots.csv')}
    losses=records(folder/'losses.csv')
    paper='#f6f8fc'
    ink='#142d48'
    muted='#4d6781'
    sea='#00756d'
    blue='#2259ac'
    orange='#af4915'
    line='#cbd7e4'
    svg=[]
    def rect(x,y,w,h,fill,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
    def label(x,y,msg,size=16,color=ink,weight=400,align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{msg}</text>')
    def start(h,headline,caption):
        svg.clear()
        svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{h}" viewBox="0 0 1160 {h}"><title>{headline}</title><g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif">')
        rect(0,0,1160,h,paper)
        label(42,48,headline,27,ink,700)
        label(42,81,caption,16,muted)
    def save(name):
        svg.append('</g></svg>')
        data='\n'.join(svg)+'\n'
        ElementTree.fromstring(data)
        (folder/name).write_text(data,encoding='utf8',newline='\n')
    def key(r):
        return (['75','100','120','U'].index(r['bb']),int(r['half']))
    rows=sorted([r for r in costs if r['bb']==r['sb'] and games[r['job']]['rounds']=='256'],key=key)
    start(555,'三街全树实测   /   进程本地显存与训练耗时',
          'RTX 4070 SUPER     ·     8♥ 7♦ 2♣     ·     671 × 451 组合     ·     双方首注相同     ·     256 轮')
    rect(30,109,1100,380,'white',12)
    for x,m in [(53,'河牌'),(165,'平均表'),(326,'进程峰值 / GiB'),(850,'训练 / 秒'),(991,'半 NashConv')]:
        label(x,146,m,15,muted,500)
    for z in [0,2,4,6,8,10]:
        x=326+44*z
        rect(x,164,1,283,line if z<10 else orange)
        label(x,469,str(z),14,muted if z<10 else orange,400,'middle')
    for j,r in enumerate(rows):
        y=195+55*j
        col=sea if r['half']=='1' else blue
        val=int(r['local_peak'])/(1<<30)
        n=games[r['job']]
        label(53,y+6,'四档 U' if r['bb']=='U' else '33 / '+r['bb'],17,ink,600)
        label(165,y+6,'河牌半宽' if r['half']=='1' else '全 FP32',16,col,500)
        rect(326,y-12,44*val,24,col,4)
        label(326+44*val-9,y+6,f'{val:.2f}',16,'white',600,'end')
        label(889,y+6,'%.2f'%float(r['train_s']),17,ink,500,'middle')
        label(1040,y+6,'%.4f%%'%float(n['fp64_pct']),17,ink,600,'middle')
    label(42,529,'橙线为 10 GiB 实验上限。半宽只改变河牌平均表的显存位宽。独立 CPU 复核耗时另计。',16,muted)
    save('resident.svg')
    if not losses:return
    h=250+len(losses)*53
    start(h,'限制单席的河牌菜单   /   根 EV 损失与误差范围',
          '对手保留 33 / 75 / 100 / 120%。圆点为重解点估计，横条为两棵树最佳响应界推得的非负区间。')
    rect(30,109,1100,h-180,'white',12)
    for x,m in [(53,'席位'),(145,'河牌'),(260,'损失 / bb'),(849,'点估计'),(959,'区间 / bb')]:
        label(x,146,m,15,muted,500)
    for j in range(6):
        x=260+102*j
        rect(x,161,1,h-267,line)
        label(x,h-84,'%.2f'%(j*.05-.05),13,muted,400,'middle')
    for j,r in enumerate(losses):
        y=185+53*j
        seat=r['restricted']
        col=blue if seat=='BB' else sea
        a,b,p=[float(r[k]) for k in ('lower_bb','upper_bb','loss_bb')]
        label(53,y+5,seat,17,col,700)
        label(145,y+5,r['river'],17,ink,500)
        rect(362+2040*a,y-4,2040*(b-a),8,'#bfcede',4)
        svg.append(f'<circle cx="{362+2040*p}" cy="{y}" r="6" fill="{col}"/>')
        label(849,y+5,f'{p:+.5f}',15,ink,500)
        label(959,y+5,f'{a:.4f} – {b:.4f}',15,muted,500)
    label(42,h-29,'保留负点估计以显示求解误差。区间包含 0 时，不能据此认定删尺度有确定损失。',16,muted)
    save('losses.svg')
    if (folder/'sizes.csv').exists():
        start(594,'分席全树   /   两档都能正常下注时，双方怎么用？',
              '每行以该席有首注权、两个金额均低于全下的联合到达质量为分母。三街分别统计。')
        rect(30,109,1100,416,'white',12)
        for x,m in [(53,'街道'),(134,'席位'),(217,'首注'),(351,'动作占比'),(861,'小注'),(943,'大注'),(1036,'TV')]:
            label(x,148,m,15,muted,500)
        data=sorted([r for r in records(folder/'sizes.csv') if r['distinct_regular']=='2'],
                    key=lambda r:(['flop','turn','river'].index(r['street']),r['seat']))
        colors=['#dee5ef',sea,blue,orange]
        for j,r in enumerate(data):
            y=187+55*j
            label(53,y+5,['翻牌','转牌','河牌'][j//2],16,ink,600)
            label(134,y+5,r['seat'],16)
            label(217,y+5,r['menu'],16)
            x=351
            for k,col in zip(['check','small','large','jam'],colors):
                w=4.68*float(r[k+'_pct'])
                rect(x,y-13,w,26,col)
                x+=w
            label(861,y+5,'%.1f%%'%float(r['small_pct']),15,sea,600)
            label(943,y+5,'%.1f%%'%float(r['large_pct']),15,blue,600)
            label(1036,y+5,'%.3f'%float(r['mean_tv']),15,ink,600)
        for i,m in enumerate(['过牌','小注','大注','全下']):
            rect(351+116*i,491,13,13,colors[i],3)
            label(372+116*i,503,m,15,muted)
        label(42,563,'TV 是同节点两种下注的手牌分布总变差距离，按到达加权。0 表示完全重合，1 表示完全分离。',16,muted)
        save('sizes.svg')


if __name__=='__main__':generate(Path(sys.argv[1]))
