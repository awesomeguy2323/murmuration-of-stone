"""usage: shots.py out.png W H spp slices f60[,f60...]  -> renders real-camera frames and grades them"""
import sys, subprocess, numpy as np, cv2, os
sys.path.insert(0,os.path.dirname(__file__))
import build as b, actors, fx as FXM, struct
from lib import *
from view import load
from grade import grade
EXK=[(-8,0.80),(0,0.78),(40,0.90),(85,1.02),(180,1.00),(250,1.06),(300,1.02),(335,0.86),(358,0.78),(368,0.78)]
def exposure(yaw): from scipy.interpolate import PchipInterpolator as P; return float(P(*zip(*EXK))(yaw))
if __name__=='__main__':
    out,W,H,spp,sl=sys.argv[1],*[int(x) for x in sys.argv[2:6]]; fr=[int(x) for x in sys.argv[6].split(',')]; extra=sys.argv[7:]
    import pickle; A=pickle.load(open(f'{DATA}/anim.pkl','rb')); fx=FXM.FX() 
    for d in ('dyn','def','part','puff'): os.makedirs(f'{DATA}/{d}',exist_ok=True)
    for g in fr:
        for f in (g//2,g//2+1):
            b.eval_dyn(A,f/FPS).astype(np.float32).tofile(f'{DATA}/dyn/f{f:04d}.bin'); actors.eval_def(A,f/FPS).astype(np.float32).tofile(f'{DATA}/def/f{f:04d}.bin')
            p=fx.particles(f/FPS); open(f'{DATA}/part/f{f:04d}.bin','wb').write(struct.pack('<I',len(p))+p.tobytes()); q=fx.puffs(f/FPS); open(f'{DATA}/puff/f{f:04d}.bin','wb').write(struct.pack('<I',len(q))+q.tobytes())
    ims=[]
    for g in fr:
        subprocess.run(['./out/render','--quiet','--frames',str(g),'--w',str(W),'--h',str(H),'--spp',str(spp),'--slices',str(sl),'--out','out/s']+extra,cwd=ROOT,check=True)
        yaw=b.cam(g/60)[4]; im=load(f'{ROOT}/out/s/f{g:04d}.hdr16'); ims.append(grade(im,exposure(yaw),W/1920,seed=g,grain=0.008))
    cv2.imwrite(out,(np.vstack(ims)[...,::-1]*255+0.5).astype(np.uint8))
