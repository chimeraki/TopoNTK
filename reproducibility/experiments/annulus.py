"""Same graph, samples, target and initial weights, with and without the inner face."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from topontk.tangent import basis,readout,network_step,tangent


def ring(k):
    faces = []
    for j in range(k):
        for i in range(3):
            a,b = 3*j+i,3*j+(i+1)%3
            faces.extend([(a,b,b+3),(a,b+3,a+3)])
    faces.append(tuple(range(3*k,3*k+3)))
    edges = sorted({tuple(sorted((u,v))) for f in faces for u,v in zip(f,f[1:]+f[:1])})
    index = {e:i for i,e in enumerate(edges)}
    C = np.zeros((len(edges),len(faces)))
    for j,f in enumerate(faces):
        for u,v in zip(f,f[1:]+f[:1]):
            C[index[tuple(sorted((u,v)))],j] = np.sign(v-u)
    q = np.array([v<3 for u,v in edges])
    y = C[:,:-1].sum(axis=1)/np.sqrt(6)
    assert np.allclose(y@y,1) and np.allclose(y[~q],-C[~q,-1]/np.sqrt(6))
    return C,q,y


def paths():
    import pandas as pd
    rows = []
    for k in range(1,33):
        C,q,y = ring(k)
        R = 1+1.5*k
        for filled,D in enumerate([C[:,:-1],C]):
            U = basis(D)
            f = np.zeros_like(y)
            for t in range(21):
                test = np.linalg.norm((f-y)[~q])**2
                train = np.linalg.norm((f-y)[q])**2
                exact = .5 if filled else .5*(1-(1-R**(-2*t))/(R-1))
                np.testing.assert_allclose([test,train],[exact,.5*(float(t==0) if filled else R**(-2*t))],atol=1e-12)
                rows.append(dict(k=k,filled=filled,t=t,test=test,train=train))
                f += U@(U.T@(q*(y-f)))
    pd.DataFrame(rows).to_csv("evidence/rings.csv",index=False)


def widths():
    import pandas as pd
    C,q,y = ring(1)
    U = basis(C[:,:-1])
    V = [readout(D,flat=True) for D in (C[:,:-1],C)]
    widths = [128,512,2048,8192]
    rows = []
    for r in range(1024):
        draws = np.random.default_rng(613800+r).standard_normal((max(widths),len(y)+1))
        for m in widths:
            W,a = draws[:m,:-1].T,draws[:m,-1]
            for filled,A in enumerate(V):
                T = np.eye(len(y))-tangent(A,W,a)*q
                H = (T.T*(~q))@T-np.diag((~q).astype(float))
                worst = max(0.,np.linalg.eigvalsh(U.T@H@U)[-1])
                d = network_step(A,W,a,q*y)
                delta = (d[~q]-2*y[~q])@d[~q]
                rows.append(dict(rep=r,m=m,filled=filled,worst=worst,delta=delta))
    pd.DataFrame(rows).to_csv("evidence/annulus.csv",index=False)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        paths()
        widths()


