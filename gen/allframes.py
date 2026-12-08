import sys, os, struct, pickle, time
sys.path.insert(0,os.path.dirname(__file__))
from multiprocessing import Pool
import numpy as np
from lib import *
def work(r):
    import build as b, actors, fx as F
    A=pickle.load(open(f'{DATA}/anim.pkl','rb')); fx=F.FX()
    for f in r:
        t=f/FPS
        b.eval_dyn(A,t).astype(np.float32).tofile(f'{DATA}/dyn/f{f:04d}.bin'); actors.eval_def(A,t).astype(np.float32).tofile(f'{DATA}/def/f{f:04d}.bin')
        p=fx.particles(t); open(f'{DATA}/part/f{f:04d}.bin','wb').write(struct.pack('<I',len(p))+p.tobytes()); q=fx.puffs(t); open(f'{DATA}/puff/f{f:04d}.bin','wb').write(struct.pack('<I',len(q))+q.tobytes())
    return len(r)
if __name__=='__main__':
    t0=time.time()
    for d in ('dyn','def','part','puff'): os.makedirs(f'{DATA}/{d}',exist_ok=True)
    fr=list(range(0,301)); n=6
    with Pool(n) as p: print(sum(p.map(work,[fr[i::n] for i in range(n)])),'frames',round(time.time()-t0),'s')
