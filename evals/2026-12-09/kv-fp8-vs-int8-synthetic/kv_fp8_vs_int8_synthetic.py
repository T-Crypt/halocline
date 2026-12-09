import numpy as np, ml_dtypes
rng=np.random.default_rng(0)
D=256; N=4096
def hadamard(n):
    H=np.array([[1.]])
    while H.shape[0]<n: H=np.block([[H,H],[H,-H]])
    return H/np.sqrt(n)
H64=hadamard(64); H256=hadamard(256)
def blockdiag(H,reps): return np.kron(np.eye(reps),H)
SPLIT=blockdiag(H64,4)
def f16(x): return x.astype(np.float16).astype(np.float64)
def q_int8(x,B):
    s=x.reshape(-1,B); sc=f16(np.abs(s).max(1,keepdims=True)/127); sc[sc==0]=1e-8
    c=np.clip(np.rint(s/sc),-127,127); return f16(c*sc).reshape(x.shape)
def q_fp8(x,B):
    s=x.reshape(-1,B); sc=f16(np.abs(s).max(1,keepdims=True)/448); sc[sc==0]=1e-8
    c=(s/sc).astype(ml_dtypes.float8_e4m3fn).astype(np.float64); return f16(c*sc).reshape(x.shape)
def gen_keys(kind):
    if kind=='gauss': return rng.standard_normal((N,D))
    # structured: per-channel scale lognormal, channel means, 6 outlier channels x20 in 64..255, rope on 0..63
    scale=np.exp(rng.normal(0,0.5,D)); mu=rng.normal(0,1.0,D)*scale; mu[:64]=0
    K=rng.standard_t(5,(N,D))*scale+mu
    out=rng.choice(np.arange(64,256),6,replace=False); K[:,out]*=20; K[:,out]+=rng.normal(0,10,6)*scale[out]
    pos=np.arange(N)[:,None]; inv=1e7**(-np.arange(32)/32); ang=pos*inv
    a,b=K[:,:32].copy(),K[:,32:64].copy(); c,s=np.cos(ang),np.sin(ang)
    K[:,:32]=a*c-b*s; K[:,32:64]=a*s+b*c
    return K
def schemes(K, mu):
    Kc=K.copy(); Kc[:,64:]-=mu[64:]
    return {
     'int8 b64 raw (current)': q_int8(K,64),
     'int8 b32 raw':           q_int8(K,32),
     'fp8 b32 raw':            q_fp8(K,32),
     'int8 b64 H256 (reuse kv_q4 rot)': q_int8(K@H256,64)@H256.T,
     'int8 b32 H256':          q_int8(K@H256,32)@H256.T,
     'int8 b32 splitH64+ctr':  (q_int8(Kc@SPLIT,32)@SPLIT.T)+np.r_[np.zeros(64),mu[64:]],
     'fp8 b32 splitH64+ctr (blueprint)': (q_fp8(Kc@SPLIT,32)@SPLIT.T)+np.r_[np.zeros(64),mu[64:]],
     'fp8 b32 H256':           q_fp8(K@H256,32)@H256.T,
    }
def kl(p,q): return np.sum(p*(np.log(p+1e-30)-np.log(q+1e-30)),-1)
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
for kind in ['gauss','structured']:
    K=gen_keys(kind); V=gen_keys(kind) if kind=='gauss' else rng.standard_t(5,(N,D))*np.exp(rng.normal(0,0.5,D))
    mu=K[:128].mean(0)  # 128-token calibration mean, as blueprint suggests
    Q=rng.standard_normal((64,D))*np.exp(rng.normal(0,0.5,D))
    # temperature so attention is peaky-ish: scale so logit std ~3
    ref=Q@K.T; t=3.0/ref.std(); P=softmax(ref*t); O=P@V
    print(f"\n== {kind} keys (N={N}, synthetic) ==")
    print(f"{'scheme':36s} {'K relMSE':>10s} {'logit relRMS':>12s} {'attn KL':>10s}")
    for name,Kq in schemes(K,mu).items():
        rel=np.mean((Kq-K)**2)/np.mean(K**2)
        lg=Q@Kq.T; lr=np.sqrt(np.mean((lg-ref)**2))/ref.std()
        print(f"{name:36s} {rel:10.2e} {lr:12.2e} {np.mean(kl(P,softmax(lg*t))):10.2e}")
    print(f"{'V scheme':36s} {'V relMSE':>10s} {'out relMSE':>12s}")
    for name,f in [('int8 b64 raw',lambda x:q_int8(x,64)),('int8 b32 H64',lambda x:q_int8(x@SPLIT,32)@SPLIT.T),('fp8 b32 H64 (blueprint)',lambda x:q_fp8(x@SPLIT,32)@SPLIT.T),('int8 b64 H256',lambda x:q_int8(x@H256,64)@H256.T)]:
        Vq=f(V); print(f"{name:36s} {np.mean((Vq-V)**2)/np.mean(V**2):10.2e} {np.mean((P@Vq-O)**2)/np.mean(O**2):12.2e}")
