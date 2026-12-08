import sys,os; sys.path.insert(0,os.path.dirname(__file__))
import cv2, numpy as np
from camera import *
C=cams(); out=[]
for a in sys.argv[2:]:
    n,f,ev=a.split(':'); f=int(f); im=load(f'out/t{n}/f{f:04d}.hdr16'); out.append(develop(im,C[f],float(ev),noise=0.3,vis=0.0))
cv2.imwrite(sys.argv[1],(np.vstack([np.hstack(out[:2]),np.hstack(out[2:])])[...,::-1]*255).astype(np.uint8))
