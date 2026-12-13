"""Add one-decision opportunity costs to the frozen union game CPU audit only."""
import ctypes as C
import subprocess
from rules import *
from guard import write
from kernels import sub

def build(out):
    cpp=BASE/'judge.cpp'
    check(sha(cpp)=='64151e480cc6795076ab62ab6ef7308b03569df453bebfbad17f6266ff91ac3f','cpu pin')
    src=cpp.read_text()
    for a,b in [
        ('struct Oracle {','''static const int* labels;
static double* table;
extern "C" __declspec(dllexport) void attach(const int* m,double* t){ labels=m;table=t; }
struct Oracle {
    double* stats=nullptr;'''),
        ('int id,const Vec &reach)', 'int id,const Vec &reach,const Vec &hero)'),
        ('        for(int j=0;j<k;j++){\n            auto prob', '''        bool open=own && card>=0 && labels[pos]>=0;
        Vec next(own && card<0?h:0);
        Vec mass(open?h:0),best(open?h:0,-1e100),alt(open?h*3:0,-1e100);
        if(open){
            Mass all;
            const auto &q=boards[card+1];
            for(auto b:q.they)all.add(b,reach[b.index]);
            for(auto a:q.me){
                int j=same[a.index];
                mass[a.index]=max(0.,all.legal(a)+(j>=0?reach[j]:0));
                stats[0]+=hero[a.index]*mass[a.index];
            }
        }
        for(int j=0;j<k;j++){
            auto prob'''),
        ('Score x=visit(children[pos+j],(chance||own)?reach:child);','''if(!next.empty())for(int i=0;i<h;i++)next[i]=hero[i]*prob(i);
            Score x=visit(children[pos+j],(chance||own)?reach:child,next.empty()?hero:next);
            if(open){
                int label=labels[pos+j];
                for(int i=0;i<h;i++){
                    stats[1+label]+=prob(i)*hero[i]*mass[i];
                    best[i]=max(best[i],x.ev[i]);
                    for(int c=0;c<3;c++)if(label<2 || label==5 || label==c+2)
                        alt[c*h+i]=max(alt[c*h+i],x.ev[i]);
                }
            }'''),
        ('if(chance)for(int i=0;i<h;i++){out.ev', '''if(open)for(int c=0;c<3;c++){
            double* z=stats+7+7*c;
            for(int i=0;i<h;i++)if(hero[i]>0 && mass[i]>1e-12){
                double d=(best[i]-alt[c*h+i])/mass[i]/100;
                double w=hero[i]*mass[i];
                z[0]+=d*w;
                z[1]+=w*(d>0.01);
                z[2]+=w*(d>0.1);
                z[3]+=w*(d>1);
                z[4]=max(z[4],d);
                z[5]+=w*d*(d>1);
                z[6]+=w;
            }
        }
        if(chance)for(int i=0;i<h;i++){out.ev'''),
        ('Score x=o.visit(roots[j],Vec(weights+j*v,weights+(j+1)*v));','''o.stats=table+28*(seat*count+j);
        const double *w=weights+count*v+j*h;
        Score x=o.visit(roots[j],Vec(weights+j*v,weights+(j+1)*v),Vec(w,w+h));''')
    ]:src=sub(src,a,b)
    subprocess.run(['g++','-std=c++20','-O3','-Wall','-Wextra','-Werror','-ffp-contract=off',
                    '-static','-shared','-x','c++','-','-o',out/'lines.dll'],input=src,text=True,check=True)


def load(e,t):
    path=BASE/'judge.py'
    check(sha(path)=='c5d5b4c601168dcc3c1551628092cf442baee19441ad7e88bbee133ca7b1da4e','judge pin')
    src=sub(path.read_text(),'ev,br = [array','weights.extend(x for i in starts for x in reach[i][s])\n                ev,br = [array')
    src=sub(src,"engine.cache.parent/'audit.dll'","engine.line_lib")
    scope={}
    exec(compile(src,'union_judge.py','exec'),scope)
    audit=scope['Judge'](e)
    # Label capped actions as JAM once, always legal in the three restricted
    # games anywhere it is present in U (all capped opens already have SPR<=1.5).
    labels=array('i')
    for n in t.group:
        if n.kind=='d' and n.card>=0 and n.edges[0][0]==0:
            cap=(20000-n.amount)//2
            cat={(n.amount*p+50)//100:j+1 for j,p in enumerate(RULES['U'])}
            cat.update({0:0,cap:5})
            for x,_ in n.edges:
                check(x!=cap or 2*cap<=3*n.amount,'jam must be shared')
                labels.append(cat[x])
        else:labels.extend([-1]*len(n.edges))
    stats=array('d',[0])*(28*2*len(t.frontier))
    audit.lib.attach(C.c_void_p(labels.buffer_info()[0]),C.c_void_p(stats.buffer_info()[0]))
    audit.labels=labels
    audit.stats=stats
    return audit


def save(audit,t,solver,folder):
    rows=[]
    norm=solver.joint*45*44
    for s in range(2):
        for j,(_,_,line) in enumerate(t.frontier):
            slot=(s*len(t.frontier)+j)*28
            v=audit.stats[slot:slot+28]
            if not v[0]:continue
            check(abs(sum(v[1:7])/v[0]-1)<1e-8,'open mass')
            row=dict(seat=['BB','SB'][s],line='/'.join('X' if not x else str(x/100) for x in line),
                     root_pct=100*v[0]/norm)
            for i,name in enumerate(['check','b33','b75','b100','b120','jam']):
                row[name]=v[i+1]*100/v[0]
            for i,name in enumerate(['75','100','120']):
                loss,small,large,tail,peak,severe,total=v[7+7*i:14+7*i]
                check(abs(total/v[0]-1)<1e-7,'missing mass')
                row.update({name+'_root_bb':loss/norm,name+'_cond_bb':loss/total,
                            name+'_gt001_pct':100*small/total,name+'_gt01_pct':100*large/total,
                            name+'_gt1_pct':100*tail/total,name+'_max_bb':peak,name+'_tail_root_bb':severe/norm})
            rows.append(row)
    write(folder/'opportunity.csv',rows)


if __name__=='__main__':build(Path(sys.argv[1]))
