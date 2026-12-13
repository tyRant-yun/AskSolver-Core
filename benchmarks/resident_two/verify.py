from array import array
from rules import *
from guard import write
from judge import Judge
import ctypes as C


def verify(e,t,solver,record,folder,mode):
    lib=C.CDLL(str(folder.parent/'decode.dll'))
    lib.decode.argtypes=[C.c_int]*3+[C.c_void_p]*10
    lut=array('f',(struct.unpack('<e',struct.pack('<H',i))[0] for i in range(65536)))
    meta=array('I',(v for z in t.dec for v in z))
    stats=array('d',[0])*24
    hist=array('Q',[0])*40004
    refs=folder.parent/('ref%d'%solver.rounds)
    if mode=='save':refs.mkdir()
    union=t.bb==t.sb=='U'
    sizing_run=t.bb=='75' and t.sb=='S'
    if sizing_run:
        import sizing
        audit=sizing.load(e,t,folder)
    elif union:
        import diagnostic
        e.line_lib=folder.parent/'lines.dll'
        audit=diagnostic.load(e,t)
    else:audit=Judge(e)
    banks={p.value:g for g,p in enumerate(solver.avg[1:])}
    original=e.pull

    def expand(p,n):
        if p.value not in banks:return original(p,n)
        g=banks[p.value]
        pos,cut,_,_=t.infos[g]
        if not t.half:cut=0
        raw=original(p,pos-cut//2)
        file=refs/('%d.bin'%g)
        if mode=='save':
            with file.open('xb') as f:raw.tofile(f)
        ref=array('f')
        if mode=='diff':
            with file.open('rb') as f:ref.fromfile(f,pos)
        c=e.cards[g]
        dead=array('Q',[1<<c]+[(1<<c)|(1<<r) for r in e.cards if r!=c])
        out=array('f',[0])*n
        code=lib.decode(len(t.dec),cut,pos,*(a.buffer_info()[0] if a else None
                         for a in [meta,dead,*audit.masks,lut,raw,out,ref,stats,hist]))
        check(not code,('decode',code))
        return out

    e.pull=expand
    lines=[]
    try:
        if hasattr(solver,'hands'):
            record.update(solver.hands.run(audit,record,lines))
            write(folder/'hands.csv',solver.hands.rows)
        else:record.update(audit.audit(solver,record,detail=lines))
    finally:e.pull=original
    write(folder/'lines.csv',lines)
    if sizing_run:sizing.save(audit,solver,folder)
    if union:diagnostic.save(audit,t,solver,folder)
    if mode=='diff':
        rows=[]
        for i,name in enumerate(['zero','0_to_0.1pct','0.1_to_1pct','1pct_plus']):
            count,total,peak,lost,big,tail=stats[6*i:6*i+6]
            seen=0
            for j,v in enumerate(hist[10001*i:10001*i+10001]):
                seen+=v
                if seen>=count*.99:break
            rows.append(dict(bin=name,n=int(count),mae=total/max(count,1),max_err=peak,
                             p99_upper=(j+1)/1e6 if j<10000 else peak,lost=int(lost),
                             over_0_1pp=int(big),over_1pp=int(tail)))
        check(sum(r['n'] for r in rows)==t.river_cells,'frequency coverage')
        write(folder/'errors.csv',rows)
    record.update(d2h_total=e.d.bytes['diagnostic_readback'],
                  fp64_pct=2.5*(record['fp64_bb_br']+record['fp64_sb_br']))
