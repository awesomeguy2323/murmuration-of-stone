"""post.py hdrdir outdir first last step fps_of_list  -> meters every frame, runs the AE loop, develops PNGs"""
import sys, os
sys.path.insert(0,os.path.dirname(__file__))
from multiprocessing import Pool
import numpy as np, cv2
from camera import *
def m_job(p): return meter(load(p)) if os.path.exists(p) else np.nan
def job(a):
    cv2.setNumThreads(2); src,dst,f,ev,cam=a; cv2.imwrite(dst,(develop(load(src),cam,ev,seed=f)[...,::-1]*255+0.5).astype(np.uint8)); return f
if __name__=='__main__':
    s,d,a,b,st=sys.argv[1],sys.argv[2],*[int(x) for x in sys.argv[3:6]]; os.makedirs(d,exist_ok=True); C=cams(); fr=list(range(a,b,st))
    with Pool(5) as p:
        m=np.array(p.map(m_job,[f'{s}/f{f:04d}.hdr16' for f in fr])); ok=~np.isnan(m); full=np.arange(a,b); mf=np.interp(full,np.array(fr)[ok],m[ok]); ev=autoexposure(mf); np.save(f'{s}/ev.npy',ev); print('meter',m.round(2)[::10],'\nev',ev.round(2)[::30])
        J=[(f'{s}/f{f:04d}.hdr16',f'{d}/p{i:04d}.png',f,float(ev[f-a]),C[f]) for i,f in enumerate(fr) if ok[i]]; print(len(p.map(job,J,chunksize=1)),'developed')
