"""archive.py hdrdir arcdir : packs finished raw HDR frames into 12-bit-log 16-bit PNGs and removes the raw file"""
import sys, os, time, glob
sys.path.insert(0,os.path.dirname(__file__))
import numpy as np, cv2
from view import load
LO,ST=-10.0,26.0
def enc(im): return (np.clip((np.log2(im+2.0**LO)-LO)/ST,0,1)*4095+0.5).astype(np.uint16)
def dec(v): return (np.exp2(v.astype(np.float32)/4095*ST+LO)-2.0**LO).astype(np.float32)
def loadp(p): return dec(cv2.imread(p,cv2.IMREAD_UNCHANGED)[...,::-1])
if __name__=='__main__':
    cv2.setNumThreads(1); src,dst=sys.argv[1:3]; os.makedirs(dst,exist_ok=True); n=int(sys.argv[3]) if len(sys.argv)>3 else 600
    while True:
        for p in sorted(glob.glob(f'{src}/f*.hdr16')):
            o=f'{dst}/{os.path.basename(p)[:-6]}.png'; cv2.imwrite(o+'.tmp.png',enc(load(p))[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2]); os.replace(o+'.tmp.png',o); os.remove(p)
        if len(glob.glob(f'{dst}/f????.png'))>=n: break
        time.sleep(2)
