"""Counterfactual triangle sets and an inverse-kernel control on paired splits."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
import real_training as rt


def cliques(data):
    adj = {}
    edges = list(zip(data["edge0"],data["edge1"]))
    ix = {e:k for k,e in enumerate(edges)}
    for a,b in edges:
        assert a < b
        adj.setdefault(a,set()).add(b)
    triples = [(k,ix[a,c],ix[b,c]) for k,(a,b) in enumerate(edges)
               for c in sorted(adj[a].intersection(adj.get(b,())))]
    idx = np.asarray(triples).ravel()
    assert set(map(tuple,data["C"].tocsc().indices.reshape(-1,3))) <= set(triples)
    return sparse.csc_matrix((np.ones(len(idx)),idx,np.arange(0,len(idx)+1,3)),
                             shape=(len(edges),len(triples))).tocsr()


def run(cache):
    rows = []
    for d in rt.SMALL:
        data = rt.load(d,path=cache)
        C = data["C"]
        extra = cliques(data)
        print(d,C.shape,extra.shape,flush=True)
        df = pd.read_csv("evidence/neural/"+d+".csv")
        for r,i in enumerate(rt.masks(d,data)):
            h = data["y"][i]
            g = rt.predictors(data["inp"],i,h)["tree"]
            R = rt.SparseReadout(C,i)
            from topontk.observable import correct
            row = dict(source=d,rep=r,teams=C.shape[1],cliques=extra.shape[1])
            for tag,prior in [("tree",g),("zero",np.zeros_like(g))]:
                u,v = R.predict(h,prior),correct(extra,i,h,prior,solver="minres",tol=1e-8).prediction
                cost = np.sum((u-v)**2)
                y = data["y"][~i]
                old,new = rt.sse(y,u),rt.sse(y,v)
                np.testing.assert_allclose(new-old,cost,atol=1e-6,rtol=1e-7)
                row.update({tag+"_old":old,tag+"_new":new,tag+"_cost":cost})
            scale = max(1.,np.sqrt(np.mean(h**2)))
            h,g = h/scale,g/scale
            full = np.empty(len(i))
            full[i],full[~i] = h,g
            P = rt.SparseProjector(C)
            f0 = P(full)
            rng = np.random.default_rng(92100+100*rt.SOURCES.index(d)+r)
            W,a = rng.standard_normal((len(i),128)),rng.standard_normal(128)
            seq,_,rates,trials,_ = rt.trajectory(P,R,i,h,f0,W,a,50,"sum")
            vals = np.array([2*R.loss_gradient(f[i],h)[0]*scale**2 for f in seq])
            deployed = np.array([rt.sse(R.predict(f[i],g)*scale,y) for f in seq])
            np.testing.assert_allclose(deployed,vals+row["tree_old"],rtol=1e-7,atol=1e-6)
            ref = df[(df.rep==r)&(df.objective=="query")].sort_values("t")
            vr = ref.variable.to_numpy()
            np.testing.assert_allclose(vr[0],vals[0])
            row.update(nup=(np.diff(deployed)>1e-7).sum(),trials=trials)
            for t in (1,10,50):
                row.update({f"weighted{t}":vr[t]/vr[0],f"sum{t}":vals[t]/vals[0]})
            rows.append(row)
            print(d,r,row["tree_cost"],row["sum10"],flush=True)
            pd.DataFrame(rows).to_csv("evidence/fill.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",default="cache")
    with threadpool_limits(limits=1):
        run(parser.parse_args().cache)


