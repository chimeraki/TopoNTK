"""Repeat the comparison on counts including previously unseen groups."""
import argparse
import pandas as pd
from threadpoolctl import threadpool_limits
from fill import cliques,rt
from open_eval import GRID,pick_inner,correct,sse


def solve(C,i,h,g,a):
    if a==1:
        return g
    return correct(C,i,h,g,damping=a,solver="minres",tol=1e-8).prediction


def run(cache):
    rows=[]
    for d in rt.SMALL:
        data=rt.load(d,path=cache)
        C=data["C"]
        E=cliques(data)
        X=data['inp']
        for r,i in enumerate(rt.masks(d,data)):
            h=data["open_y"][i]
            training=pick_inner(i,data["ids"],781000+100*rt.SOURCES.index(d)+r)
            rhs=h[training[i]]
            g0=rt.predictors(X,training,rhs)["tree"]
            g=rt.predictors(X,i,h)["tree"]
            row=dict(source=d,rep=r)
            for name,F in [("recorded",C),("all",E)]:
                def score(a):
                    p=solve(F,training,rhs,g0,a)
                    return sse(h[~training[i]],p[i[~training]])
                a=min(GRID,key=score)
                row[name+"_weight"]=a
                row[name]=sse(data["open_y"][~i],solve(F,i,h,g,a))
            row["prior"]=sse(data["open_y"][~i],g)
            rows.append(row)
            print(row,flush=True)
            pd.DataFrame(rows).to_csv("evidence/new_groups.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",default="cache")
    with threadpool_limits(limits=1):
        run(parser.parse_args().cache)

