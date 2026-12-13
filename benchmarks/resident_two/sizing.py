"""How often are two distinct non-all-in opens possible, and do they split the range?"""
import ctypes as C
import subprocess
from rules import *
from guard import write
from kernels import sub
from judge import forward,policy
from math import fsum

# Extra accumulators only. Do not modify EV/BR recursion or the solver's training state.
def build(out):
    cpp=BASE/'judge.cpp'
    check(sha(cpp)=='64151e480cc6795076ab62ab6ef7308b03569df453bebfbad17f6266ff91ac3f','fp64 pin')
    src=cpp.read_text()
    for a,b in [
        ('struct Oracle {','''static const int* active;
static double* stats;
extern "C" __declspec(dllexport) void attach(const int* t,double* m){active=t;stats=m;}
struct Oracle {'''),
        ('int id,const Vec &reach)', 'int id,const Vec &reach,const Vec &hero)'),
        ('        for(int j=0;j<k;j++){\n            auto prob','''        Vec next(own && card<0?h:0);
        if(own && active[pos]>=0){
            const auto &q=boards[card+1];
            int count=active[pos];
            double* r=stats+6*((2*seat+int(card>=0))*3+count);
            Mass all;
            for(auto b:q.they)all.add(b,reach[b.index]);
            auto action=[&](int i,int a){return inv[i]?inv[i]*avg[base+a*h+i]:1./k;};
            double row[6]={};
            Vec joint(h);
            for(auto a:q.me){
                int i=a.index,j=same[i];
                joint[i]=hero[i]*max(0.,all.legal(a)+(j>=0?reach[j]:0));
                row[0]+=joint[i];
                for(int u=0;u<k;u++)row[u>count?4:1+u]+=action(i,u)*joint[i];
            }
            if(count==2 && row[2]>0 && row[3]>0){
                for(auto a:q.me){
                    int i=a.index;
                    row[5]+=.5*joint[i]*abs(action(i,1)/row[2]-action(i,2)/row[3])*row[0];
                }
            }
            for(int j=0;j<6;j++)r[j]+=row[j];
        }
        for(int j=0;j<k;j++){
            auto prob'''),
        ('Score x=visit(children[pos+j],(chance||own)?reach:child);','''if(!next.empty())for(int i=0;i<h;i++)next[i]=hero[i]*prob(i);
            Score x=visit(children[pos+j],(chance||own)?reach:child,next.empty()?hero:next);'''),
        ('Score x=o.visit(roots[j],Vec(weights+j*v,weights+(j+1)*v));','''const double *w=weights+count*v+j*h;
        Score x=o.visit(roots[j],Vec(weights+j*v,weights+(j+1)*v),Vec(w,w+h));''')
    ]:src=sub(src,a,b)
    subprocess.run(['g++','-std=c++20','-O3','-Wall','-Wextra','-Werror','-ffp-contract=off',
                    '-static','-shared','-x','c++','-','-o',out/'sizes.dll'],input=src,text=True,check=True)


def load(e,t,folder):
    path=BASE/'judge.py'
    check(sha(path)=='c5d5b4c601168dcc3c1551628092cf442baee19441ad7e88bbee133ca7b1da4e','judge pin')
    src=sub(path.read_text(),'ev,br = [array','weights.extend(x for i in starts for x in reach[i][s])\n                ev,br = [array')
    src=sub(src,"engine.cache.parent/'audit.dll'","engine.line_lib")
    scope={}
    exec(compile(src,'sizes_judge.py','exec'),scope)
    e.line_lib=folder.parent/'sizes.dll'
    audit=scope['Judge'](e)
    active=array('i')
    for n in t.group:
        count=-1
        if n.kind=='d' and n.edges[0][0]==0:
            count=sum(0<move<(20000-n.amount)//2 for move,_ in n.edges)
            check(count<=2,'two opens')
        active.extend([count]*len(n.edges))
    stats=array('d',[0])*72
    audit.lib.attach(C.c_void_p(active.buffer_info()[0]),C.c_void_p(stats.buffer_info()[0]))
    audit.labels=active
    audit.stats=stats
    audit.scope=scope
    return audit


def save(audit,solver,folder):
    e,t=solver.e,solver.tree
    top=e.pull(solver.avg[0],t.units[0])
    reach=forward(t,solver.w,top)
    rows=[]
    def add(s,st,k,row):
        if row[0]<=0:return
        check(abs(fsum(row[1:5])/row[0]-1)<1e-7 and 0<=row[5]/row[0]<=1,'size mass')
        m=((33,75),(50,75),RULES[(t.bb,t.sb)[s]])[st]
        rows.append(dict(seat=['BB','SB'][s],street=['flop','turn','river'][st],menu='%d/%d'%m,
                         distinct_regular=k,root_pct=100*row[0]/solver.joint/[1,45,45*44][st],
                         check_pct=100*row[1]/row[0],small_pct=100*row[2]/row[0],
                         large_pct=100*row[3]/row[0],jam_pct=100*row[4]/row[0],
                         mean_tv=row[5]/row[0] if k==2 else ''))
    for s in (0,1):
        i=0 if s==0 else t.trunk[0].edges[0][1]
        w=reach[i]
        joint=[x*y for x,y in zip(w[s],shape.compatible(e.masks[s],e.masks[1-s],w[1-s]))]
        a,b,c=[[x*y for x,y in zip(joint,z)] for z in policy(t.trunk[i],top,t.widths[s])]
        z,m,n=map(fsum,(joint,b,c))
        add(s,0,2,[z,fsum(a),m,n,0,.5*z*fsum(abs(x/m-y/n) for x,y in zip(b,c))])
        for st in (1,2):
            for k in (2,1,0):
                off=6*((s*2+st-1)*3+k)
                add(s,st,k,audit.stats[off:off+6])
    for st in ['flop','turn','river']:
        def mass(seat):
            return [x for x in rows if x['street']==st and x['seat']==seat]
        check(abs(sum(x['root_pct']*x['check_pct']/100 for x in mass('BB'))-
                  sum(x['root_pct'] for x in mass('SB')))<1e-6,'SB denominator')
    write(folder/'sizes.csv',rows)


if __name__=='__main__':build(Path(sys.argv[1]))
