"""Periodic MAC grid, unit cell spacing. Axes are x,y."""
import json
import cupy as cp
import numpy as np
import warp as wp

@wp.kernel
def couple(u: wp.array3d(dtype=float), xy: wp.array2d(dtype=float),
           delta: wp.array3d(dtype=float), slip: wp.array2d(dtype=float),
           gain: float):
    m, k = wp.tid()
    # u faces at (i,j+1/2), v faces at (i+1/2,j)
    x = xy[m, 0] - 0.5 * float(k)
    y = xy[m, 1] - 0.5 * float(1-k)
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    speed = float(0.0)
    for a in range(2):
        for b in range(2):
            w = (1.0-wp.abs(x-float(i+a)))*(1.0-wp.abs(y-float(j+b)))
            speed += w*u[k,i+a,j+b]
    slip[m,k] = speed
    for a in range(2):
        for b in range(2):
            w = (1.0-wp.abs(x-float(i+a)))*(1.0-wp.abs(y-float(j+b)))
            wp.atomic_add(delta,k,i+a,j+b,-gain*w*speed)

def shift(x,k,d):
    return cp.roll(x,-d,axis=k)

def div(u):
    return sum(shift(u[k],k,1)-u[k] for k in range(2))

def predict(u,nu,dt):
    out = cp.empty_like(u)
    for k in range(2):
        q = u[k]
        other = u[1-k]
        cross = 0.25*(other+shift(other,k,-1))
        cross += shift(cross,1-k,1)
        rhs = cp.zeros_like(q)
        for axis in range(2):
            lo,hi = shift(q,axis,-1),shift(q,axis,1)
            adv = q if axis == k else cross
            rhs += nu*(hi+lo-2*q)-0.5*adv*(hi-lo)
        out[k] = q+dt*rhs
    return out

def run(n=96,steps=30,iters=6):
    wp.init()
    wp.set_device("cuda:0")
    stream = wp.Stream("cuda:0",cuda_stream=cp.cuda.get_current_stream().ptr)
    r = n/8
    speed,nu,dt = 0.1,0.06*(n/96),0.5
    m = round(2*np.pi*r/1.5)
    theta = np.arange(m)*2*np.pi/m
    xy = wp.array((n/2+r*np.stack([np.cos(theta),np.sin(theta)],axis=1)).astype('f'),dtype=float)
    u = cp.zeros((2,n,n),dtype='f')
    u[0] = speed
    delta = cp.zeros_like(u)
    slip = cp.zeros((m,2),dtype='f')
    lam = -4*(cp.sin(cp.pi*cp.fft.fftfreq(n)[:,None])**2+
              cp.sin(cp.pi*cp.fft.rfftfreq(n)[None,:])**2).astype('f')
    lam[0,0] = 1
    def project():
        phi = cp.fft.irfft2(cp.fft.rfft2(div(u))/lam,s=(n,n))
        for k in range(2):
            u[k] -= phi-shift(phi,k,-1)
    views = [wp.from_dlpack(a) for a in (u,delta,slip)]
    def correct(gain):
        delta.fill(0)
        wp.launch(couple,(m,2),inputs=[views[0],xy,views[1],views[2],gain],stream=stream)
    def residual():
        correct(0.0)
        return float(cp.sqrt(cp.mean(cp.sum(slip**2,axis=1)))/speed)
    initial = residual()
    for _ in range(steps):
        u[:] = predict(u,nu,dt)
        project()
        for _ in range(iters):
            correct(2.0*np.pi*r/m)
            u[:] += delta
            project()
    return dict(n=n,steps=steps,iters=iters,Re0=2*r*speed/nu,
                initial_slip=initial,final_slip=residual(),
                max_div=float(cp.max(cp.abs(div(u)))),mean_u=float(u[0].mean()))

if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
