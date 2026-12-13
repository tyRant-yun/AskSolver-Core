"""Pin and specialize the resident driver. Fold, showdown, chance and root kernels are unchanged."""
from rules import BASE,check,sha
from kernels import sub

source=BASE/'resident.py'
check(sha(source)=='13c30f530ba62e3e7ace947f18164da01be0c7914d15872899a44f8caa5118af','driver pin')
src=source.read_text()
src=src[:src.index('        for n in [tree.units')] + '''
        tree.geometry(True)
        tree.tiles()
        self.reg.append(d.zeros(tree.units[0]))
        self.avg.append(d.zeros(tree.units[0]))
        self.lookup=[((),())]
        for n,cut,index,inverse in tree.infos:
            check(cut%2==0,'alignment')
            cut=cut if tree.half else 0
            self.reg.append(d.zeros(n))
            self.avg.append(d.zeros(n-cut//2))
            self.lookup.append([(e.upload(x.tobytes()),e.upload(y.tobytes()),U(cut))
                                for x,y in zip(inverse,index)])
        space=d.zeros(tree.reach_words)
        stride=4*max(e.widths)*tree.ntrunk
        for s,n in enumerate(e.widths):
            x,y=ptr(space,s*stride),ptr(space,(s+2)*stride)
''' + src[src.index('            d.write(F,x,weights'):]
for a,b in [
    ('min(9*1024*MIB, d.free_at_start-1536*MIB,monitor.limit)','min(d.free_at_start-512*MIB,monitor.limit)'),
    ('free.value>900*MIB','free.value>512*MIB'),
    ("'free memory guard'","('free memory guard',delta,free.value,self.d.free_at_start)"),
    ('self.hand = [','''m=d.module(monitor.ptx)
        for name in ('propagate','reduce_level','update_cfr_plus','avg_propagate','avg_reduce_level'):
            setattr(self,'packed_'+name,d.function(m,name))
        self.hand = ['''),
    ('groups.append(self.part(s,k+1,tree.group,c))','''for idx,(ns,_,_) in enumerate(tree.sections):
                    groups.append(self.part(s,k+1,ns,c,idx))'''),
    ('audit.append((f+t,b,k+1))','audit.append((f+t,b,k//len(tree.sections)+1,k%len(tree.sections)))'),
    ('def part(self,s,g,nodes,c):','def part(self,s,g,nodes,c,idx=0):'),
    ('key = bool(g)','''key = (bool(g),idx)
        _,frontier,shift=t.sections[idx]'''),
    ('seq.extend(f+o+t+b+u)','seq.extend(f+t+b+o+u)'),
    ("check(d.bytes['owned']<=tree.estimate,'descriptor bound')","""tree.geometry(False)
        check(d.bytes['owned']<=tree.estimate,('descriptor bound',d.bytes,tree.estimate))"""),
    ('reduce.extend([i*a,len(edges)//2,arity,int(mine)])','''slot=t.keys[i+shift] if g else 0
                reduce.extend([i*a,len(edges)//2,arity,(slot+1)*int(mine)])
                arity |= slot<<8'''),
    ('index = n.offset+k*','index = k if g else n.offset+k*'),
    ('cache = self.shared','''cache = self.shared
        pro=e.packed_propagate if g else e.propagate
        red=e.packed_reduce_level if g else e.reduce_level
        update=e.packed_update_cfr_plus if g else e.update_cfr_plus_counter
        me,them=self.lookup[g][s],self.lookup[g][1-s]'''),
    ('fw,e.propagate','fw,pro'),('ow,e.propagate','ow,pro'),
    ('rev,e.reduce_level','rev,red'),('upd,e.update_cfr_plus_counter','upd,update'),
    ('opp,q,reg,U(b),U(1)','opp,q,reg,U(b),U(1),*them'),
    ('own,q,reg,U(a),U(1)','own,q,reg,U(a),U(1),*me'),
    ('edge,reg,U(a),U(0),U(1)','edge,reg,U(a),U(0),U(1),*me'),
    ('kids,U(a),self.ctr,U(1)','kids,U(a),self.ctr,U(1),*me'),
    ('if fn is e.propagate:', '''if fn is e.propagate or fn is e.packed_propagate:
                            if g:fn=e.packed_avg_propagate'''),
    ('elif fn is e.reduce_level:', '''elif fn is e.reduce_level or fn is e.packed_reduce_level:
                            if g:fn=e.packed_avg_reduce_level'''),
    ('if line in [(0,0),(1500,1500),(400,400),(660,660),(1000,1000),(2000,2000),(2400,2400)]:',
     '''if len(line)<=4 and any(x[2]==line for x in self.tree.sections[idx][1]):
                                slot+=self.tree.pad-self.tree.sections[idx][2]'''),
    ('for forward,rev,g in groups:', 'for forward,rev,g,idx in groups:'),
    ('check(until>self.rounds','check(320>=until>self.rounds')
]:
    src=sub(src,a,b)
src=sub(src,'t.trunk[i].edges[0][1]','t.trunk[i].edges[0][1]-shift',2)
src=sub(src,'t.frontier','frontier',3)
exec(compile(src,'compact_resident.py','exec'))
