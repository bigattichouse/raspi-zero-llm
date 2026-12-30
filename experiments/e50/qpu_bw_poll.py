import time, numpy as np, sys
sys.argv=["x","16","12"]
import qpu_bw as m
from videocore.driver import Driver
with Driver() as drv:
    nth=12; nbytes=16<<20; per=nbytes//nth//64*64; reqs=per//64
    buf=drv.alloc(nbytes//4,"uint32"); buf[:]=np.random.default_rng(1).integers(0,2**32,size=nbytes//4,dtype=np.uint32)
    out=drv.alloc((nth,16),"uint32"); unif=drv.alloc((nth,3),"uint32")
    for t in range(nth):
        unif[t,0]=buf.addresses()[t*per//4]; unif[t,1]=reqs-m.INFLIGHT; unif[t,2]=out.addresses()[t,0]
    want=[int(buf[t*per//4:(t+1)*per//4].reshape(-1,16).astype(np.uint64).sum(axis=0).sum())%2**32 for t in range(nth)]
    code=drv.program(m.stream_sum)
    for k in range(6):
        out[:]=0; t0=time.time(); drv.execute(n_threads=nth, program=code, uniforms=unif); t1=time.time()
        while True:
            o=np.array(out).astype(np.uint64); rows=[int(o[t].sum())%2**32 for t in range(nth)]
            if all(r==w for r,w in zip(rows,want)) or time.time()-t0>2: break
        t2=time.time()
        print(f"run {k}: returned {(t1-t0)*1e3:6.2f} ms, all rows correct at {(t2-t0)*1e3:6.2f} ms, {sum(r==w for r,w in zip(rows,want))}/12, {16/(t2-t0)/1024:.2f} GB/s")
