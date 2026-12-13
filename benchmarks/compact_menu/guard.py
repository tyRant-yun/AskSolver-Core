"""One worker at a time. Wall clock includes input checks, CPU setup and final audits."""
import argparse
import csv
import ctypes as C
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
from time import perf_counter as now

from shape import HERE, MIB, check, sha


def memory():
    k = C.WinDLL('kernel32')
    status = (C.c_uint64*8)()
    status[0] = 64
    check(k.GlobalMemoryStatusEx(C.byref(status)), 'host stats')
    counters = (C.c_size_t*10)()
    counters[0] = C.sizeof(counters)
    k.GetCurrentProcess.restype = C.c_void_p
    check(C.WinDLL('psapi').GetProcessMemoryInfo(C.c_void_p(k.GetCurrentProcess()),
          C.byref(counters),C.sizeof(counters)), 'peak host')
    return dict(available=status[2],commit=status[4],worker_peak_ws=counters[1],peak_commit=counters[8])


class Monitor:
    def __init__(self):
        self.lib = C.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/nvml.dll'))
        self.gpu = C.c_void_p()
        self.done = threading.Event()
        self.error = None
        check(self.lib.nvmlInit_v2()==0 and
              self.lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.gpu))==0,'NVML')
        self.rows = []
        self.sample()
        self.limit = min(9*1024*MIB,self.rows[0][0]-1536*MIB)
        self.thread = threading.Thread(target=self.loop,daemon=True)
        self.thread.start()

    def sample(self):
        stat = (C.c_uint64*3)()
        temp = C.c_uint()
        check(self.lib.nvmlDeviceGetMemoryInfo(self.gpu,C.byref(stat))==0 and
              self.lib.nvmlDeviceGetTemperature(self.gpu,0,C.byref(temp))==0,'monitor')
        self.rows.append((stat[1],stat[2],temp.value))
        check(stat[1]>900*MIB and stat[2]-self.rows[0][1]<10*1024*MIB and temp.value<83,'GPU stop')

    def loop(self):
        try:
            while not self.done.wait(.05):
                self.sample()
        except Exception as err:
            self.error = err

    def check(self):
        if self.error: raise self.error

    def result(self):
        peak = max(r[1] for r in self.rows)
        return dict(open_free=self.rows[0][0],peak_used=peak,peak_increase=peak-self.rows[0][1],
                    peak_temp=max(r[2] for r in self.rows),samples=len(self.rows),**memory())

    def close(self):
        self.done.set()
        self.thread.join()
        self.lib.nvmlShutdown()
        self.check()


def write(file,obj):
    with file.open('x',encoding='utf8',newline='') as f:
        if file.suffix=='.json':
            json.dump(obj,f,indent=2,allow_nan=False)
            f.write('\n')
        else:
            wr = csv.DictWriter(f,fieldnames=list(obj[0]),lineterminator='\n')
            wr.writeheader()
            wr.writerows(obj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('job')
    parser.add_argument('seconds',type=int)
    p = parser.parse_args()
    root = p.folder.resolve()
    elapsed = sum(json.loads(f.read_bytes())['seconds'] for f in root.glob('*/state.json'))
    check(0<p.seconds<=530-elapsed,'cumulative time guard')
    device = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.free,temperature.gpu,utilization.gpu',
                                      '--format=csv,noheader,nounits'],timeout=5,text=True).strip()
    name,driver,free,temp,util = device.split(', ')
    check(name=='NVIDIA GeForce RTX 4070 SUPER' and int(free)>4050 and int(temp)<79 and
          int(util)<85 and min(memory()['available'],memory()['commit'])>2*1024*MIB, 'busy machine')
    folder = root/p.job
    folder.mkdir()
    status = dict(job=p.job,limit=p.seconds,device=device,python=platform.python_version(),
                  code={f.name:sha(f) for f in HERE.iterdir() if f.suffix in ('.py','.cpp','.json')})
    started = now()
    status['complete'] = False
    try:
        script = 'proof.py' if p.job=='proof2' else 'experiment.py'
        subprocess.run([sys.executable,'-B','-u',HERE/script,folder],check=True,timeout=p.seconds)
        status['complete'] = True
    finally:
        status['seconds'] = now()-started
        write(folder/'state.json',status)
        print('seconds',status['seconds'],'total',elapsed+status['seconds'],flush=True)


if __name__=='__main__':
    main()
