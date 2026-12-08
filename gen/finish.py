"""finish.py out.mp4 : meter -> auto-exposure -> develop every archived HDR frame through the camera model, stream to ffmpeg with sound"""
import sys, os, subprocess, time
sys.path.insert(0,os.path.dirname(__file__))
from multiprocessing import Pool
import numpy as np, cv2
from camera import *
from archive import loadp
from lib import ROOT
ARC=f'{ROOT}/out/arc'; NFR=600
def m_job(f): cv2.setNumThreads(1); return meter(loadp(f'{ARC}/f{f:04d}.png'))
def d_job(a): cv2.setNumThreads(1); f,ev,cam=a; return (develop(loadp(f'{ARC}/f{f:04d}.png'),cam,ev,seed=f)[:]*255+0.5).astype(np.uint8).tobytes()
if __name__=='__main__':
    out=sys.argv[1]; t0=time.time(); C=cams(); miss=[f for f in range(NFR) if not os.path.exists(f'{ARC}/f{f:04d}.png')]; assert not miss,f'missing frames {miss[:10]}'
    h,w=cv2.imread(f'{ARC}/f0000.png',cv2.IMREAD_UNCHANGED).shape[:2]
    with Pool(8) as p:
        ev=autoexposure(np.array(p.map(m_job,range(NFR),chunksize=4))); np.save(f'{ROOT}/out/ev.npy',ev); print('metered',round(time.time()-t0),'s  ev',ev[::60].round(2),flush=True)
        ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','60','-i','-','-i',f'{ROOT}/out/sound.wav','-map','0:v','-map','1:a','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p','-c:v','libx264','-preset','slow','-crf','15','-profile:v','high','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-c:a','aac','-b:a','320k','-movflags','+faststart','-t','10',out],stdin=subprocess.PIPE)
        for i,b in enumerate(p.imap(d_job,[(f,float(ev[f]),C[f]) for f in range(NFR)],chunksize=1)):
            ff.stdin.write(b)
            if i%100==0: print('developed',i,round(time.time()-t0),'s',flush=True)
        ff.stdin.close(); ff.wait()
    print('done',round(time.time()-t0),'s rc',ff.returncode,round(os.path.getsize(out)/1e6,1),'MB')
