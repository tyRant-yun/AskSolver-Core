"""Device-only budget, process residency samples and single-worker wall clock."""
from rules import HERE,MIB,LIMIT,RESERVE,RUNTIME,check,sha,Path
from guard import Monitor,write,memory
import os,ctypes as C,subprocess,json,sys,platform,threading
from time import perf_counter as now


class Item(C.Structure):
    _fields_=[('name',C.c_wchar_p),('status',C.c_uint32),('value',C.c_int64)]


class Watch(Monitor):
    def __init__(self,ptx):
        self.ptx=ptx
        self.p=C.WinDLL('pdh')
        self.query=C.c_void_p()
        check(not self.p.PdhOpenQueryW(None,0,C.byref(self.query)),'PDH')
        self.keys=[]
        for name in ('Local Usage','Non Local Usage'):
            key=C.c_void_p()
            check(not self.p.PdhAddEnglishCounterW(self.query,'\\GPU Process Memory(*)\\'+name,0,C.byref(key)),name)
            self.keys.append(key)
        self.stats=[]
        self.owned=0
        super().__init__()
        self.limit=min(LIMIT,self.rows[0][0]-RESERVE)-RUNTIME

    def counter(self,key):
        n,c=C.c_uint(),C.c_uint()
        fn=self.p.PdhGetFormattedCounterArrayW
        check((fn(key,1024,C.byref(n),C.byref(c),None)&0xffffffff)==0x800007d2,'PDH size')
        n.value+=65536
        buf=C.create_string_buffer(n.value)
        check(not fn(key,1024,C.byref(n),C.byref(c),buf),'PDH read')
        prefix='pid_%d_'%os.getpid()
        return sum(x.value for x in (Item*c.value).from_buffer(buf)
                   if x.name.lower().startswith(prefix) and x.status<=1)

    def sample(self):
        stat=(C.c_uint64*3)()
        temp=C.c_uint()
        check(self.lib.nvmlDeviceGetMemoryInfo(self.gpu,C.byref(stat))==0 and
              self.lib.nvmlDeviceGetTemperature(self.gpu,0,C.byref(temp))==0,'monitor')
        self.rows.append((stat[1],stat[2],temp.value))
        check(stat[1]>RESERVE and stat[2]-self.rows[0][1]<LIMIT and temp.value<83,'GPU stop')
        check(not self.p.PdhCollectQueryData(self.query),'PDH collect')
        local,nonlocal_=map(self.counter,self.keys)
        owned=self.owned
        self.stats.append((local,nonlocal_,owned))
        if owned:
            check(local>=owned and nonlocal_<=self.baseline,
                  ('WDDM residency',local,nonlocal_,owned,self.baseline))

    def arm(self,owned):
        import time
        self.check()
        time.sleep(.3)
        self.check()
        check(self.stats[-1][0]>=owned and self.stats[-1][1]<=self.baseline,
              ('allocation',self.stats[-3:],owned,self.baseline))
        self.owned=owned

    def result(self):
        return dict(**super().result(),local_peak=max(x[0] for x in self.stats),
                    local_floor=min((x[0] for x in self.stats if x[2]),default=0),
                    nonlocal_peak=max(x[1] for x in self.stats),
                    nonlocal_base=getattr(self,'baseline',None),
                    resident_samples=sum(bool(x[2]) for x in self.stats))


def total(root):
    return sum(json.loads(f.read_bytes())['seconds'] for f in root.glob('*/state.json'))


def run(root,job,limit):
    elapsed=total(root)
    check(0<limit<=2398-elapsed,'cumulative 40 minute cap')
    info=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.free,temperature.gpu,utilization.gpu',
                                  '--format=csv,noheader,nounits'],timeout=5,text=True).strip()
    name,driver,free,temp,util=info.split(', ')
    check(name=='NVIDIA GeForce RTX 4070 SUPER' and int(temp)<79 and int(util)<85 and
          min(memory()['available'],memory()['commit'])>3*1024*MIB,'busy machine')
    folder=root/job
    folder.mkdir()
    status=dict(job=job,limit=limit,device=info,python=platform.python_version(),complete=False,
                code={f.name:sha(f) for f in HERE.iterdir() if f.suffix in ('.py','.cpp','.json')})
    start=now()
    try:
        subprocess.run([sys.executable,'-B','-u',HERE/'worker.py',folder],check=True,timeout=limit)
        status['complete']=True
    finally:
        status['seconds']=now()-start
        write(folder/'state.json',status)
        print(job,'seconds',round(status['seconds'],3),'total',round(total(root),3),flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    import msvcrt
    with (root/'single.lock').open('ab') as mutex:
        msvcrt.locking(mutex.fileno(),msvcrt.LK_NBLCK,1)
        for spec in sys.argv[2:]:
            job,limit=spec.split(':')
            run(root,job,min(int(limit),int(2398-total(root))))
