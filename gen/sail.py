from cloth import *
# square silk sail, pinned to the yard and at the two clews. local frame: x across, z up, wind +y
nu,nv=100,124; u=np.linspace(-1,1,nu); v=np.linspace(0,1,nv); U,Vv=np.meshgrid(u,v); hw=2.75+0.55*Vv; X=np.stack([U*hw*0.93,0.25*np.sin(np.pi*Vv)*(1-U*U),-7.3*Vv*0.95],-1).reshape(-1,3)
rest=np.stack([U*hw,0*U,-7.3*Vv+0.35*(1-U*U)*(Vv>0.0)*Vv**3],-1).reshape(-1,3)
pin=np.zeros(nu*nv,bool); pin[:nu]=True; pin[(nv-1)*nu]=True; pin[-1]=True
r=simulate(X,nu,nv,pin,302,150,(0.5,6.2,0.2),0.35,1.5,None,sub=14,mass=0.10,drag=0.02,damp=0.5,bend=4e-5,seed=20,rest=rest)
np.save(f'{DATA}/sim/sail.npy',r); print('sail',r.shape,r[-1].min(0),r[-1].max(0))
