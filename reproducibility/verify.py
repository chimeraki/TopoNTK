"""Run all core tests and independently reconstruct headline statistics from aggregate files."""

import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
from summary import read
import pandas as pd


def check():
    a = pd.read_csv("evidence/annulus.csv")
    assert len(a)==8192
    for filled,target,up in [(0,-.995,0),(1,-.521,501)]:
        part=a[a.filled==filled]
        z=part.groupby("m").worst.mean()
        assert round(np.polyfit(np.log(z.index),np.log(z),1)[0],3)==target
        assert (part[part.m==8192].delta>0).sum()==up
    z=pd.read_csv("evidence/rings.csv")
    assert len(z)==32*2*21
    R=1+1.5*z.k
    np.testing.assert_allclose(z.test,np.where(z.filled==1,.5,.5*(1-(1-R**(-2*z.t))/(R-1))))
    f=pd.read_csv("evidence/fill.csv")
    n=pd.read_csv("evidence/new_groups.csv")
    assert len(f)==len(n)==25
    assert (f.weighted10<f.sum10).sum()==20 and f.nup.sum()==17
    assert round(100*f.sum10.median(),2)==2.54
    assert (n.recorded<n["all"]-1e-6).sum()==18 and (n.recorded>n["all"]+1e-6).sum()==5
    for i in ("tree","zero"):
        assert np.max(abs(f[i+"_new"]-f[i+"_old"]-f[i+"_cost"]))<1e-8
    v=f.groupby("source",sort=False).sum(numeric_only=True)
    w=n.groupby("source",sort=False).sum(numeric_only=True)
    for rate,expected in [(v.tree_cost/v.tree_new,[10.46,4.66,26.71,5.82,21.99]),
                          (v.zero_cost/v.zero_new,[16.08,4.12,29.77,8.27,21.05]),
                          (1-w.recorded/w["all"],[6.03,.87,13.,2.34,.17])]:
        np.testing.assert_allclose(np.round(100*rate,2),expected)
    print("Annulus, loss comparison and recorded triples checks passed.")
    z = read("teams")
    assert len(z) == 300
    primary = z[(z.frac == 0.5) & (z.scheme == "group")]
    assert primary.copied.sum() == 0
    assert sum(primary.pruned_gain > 1.0e-8) == 45
    assert sum(primary.zero == 0) == 5
    assert np.max(abs(z.tree - z.pruned - z.pruned_gain) / z.tree.clip(lower=1)) < 2.2e-13
    agg = primary.groupby("source").sum(numeric_only=True)
    for key, expected in [("coauth-DBLP", 27.40), ("congress-bills", 39.46)]:
        r = agg.loc[key]
        gain = 100 * (1 - r.pruned / r.tree)
        assert round(gain, 2) == expected
        print(key, "paired tree SSE reduction %", round(gain, 2))
    nn = read("neural").sort_values(["source", "rep", "objective", "t"])
    assert len(nn) == 25 * 2 * 51 and np.max(nn.mismatch) < 3.3e-9
    scores = []
    for obj in ("train", "query"):
        g = nn[nn.objective == obj].groupby(["source", "rep"])
        scores += [int((g[k].diff() > 1.0e-7).sum()) for k in ("raw", "deployed")]
    assert scores == [330, 12, 522, 0]
    print("Hidden setbacks", scores)
    eq = nn[nn.t == 50].pivot_table(
        index=["source", "rep"], columns="objective", values="variable"
    )
    assert (eq["train"] > eq["query"]).all()
    early = nn[nn.t.isin([0, 10])].pivot(
        index=["source", "rep", "objective"], columns="t", values="variable"
    )
    fraction = (early[10] / early[0]).groupby("objective").median()
    assert round(100 * fraction["train"], 1) == 28.7
    assert round(100 * fraction["query"], 3) == 0.097
    print("Median % remaining at step 10", (100 * fraction).round(4).to_dict())
    spectral = pd.read_csv("evidence/spectrum.csv").set_index(["source", "rep"])
    assert len(spectral) == 25 and spectral.index.is_unique
    assert (spectral.mean_h < 0.5).all()
    assert round(spectral.mean_h.min(), 3) == 0.123
    assert round(spectral.mean_h.max(), 3) == 0.415
    assert round(100 * spectral.ordinary.median(), 1) == 54.2
    assert round(100 * spectral.weighted.median(), 1) == 10.4
    np.testing.assert_allclose(spectral.ordinary - spectral.weighted, 1 - 2 * spectral.mean_h, atol=1e-8)
    # Compare to the separate iteration of the projected kernel in real_training.
    baseline = nn[(nn.t == 0) & (nn.objective == "train")].set_index(["source", "rep"])
    first = nn[(nn.t == 1) & (nn.objective == "train")].set_index(["source", "rep"])
    np.testing.assert_allclose(spectral.variable, baseline.loc[spectral.index, "variable"], rtol=1e-7)
    direct = (first.flat - first.optimum) / baseline.variable
    np.testing.assert_allclose(spectral.ordinary, direct.loc[spectral.index], atol=1e-7)
    print("Median normalized kernel error fractions", spectral.ordinary.median(), spectral.weighted.median())
    width = pd.read_csv("evidence/geometry.csv")
    for case, target in [("left_middle", -0.995), ("full", -0.510)]:
        vals = width[width.name == case].groupby("m").harm.mean().tail(4)
        fit = np.polyfit(np.log(vals.index), np.log(vals), 1)[0]
        print(case, "slope", round(fit, 3))
        assert round(fit, 3) == target
    t = pd.read_csv("evidence/fixed.csv")
    pct = 100 * t[(t["case"] == "full") & (t.m == 16384)].harmful.mean()
    assert round(pct, 1) == 50.4
    assert np.all(read("speed").success == 1)
    q = read("open")
    assert len(q) == 50 and q.obsdist.min() > 4 and (q.cv > q.tree + 1.0e-7).sum() == 6
    c = pd.read_csv("evidence/citation_check.csv")
    assert c.copy_count.tolist() == [441, 0, 0, 0, 0, 0] and c["rank"].iloc[0] == 58
    f = c[1:].sum(numeric_only=True)
    assert round(f.median_exact / f.n, 2) == 44.54
    for m, k, n in [("messages", "initial", 50), ("kernels", "sse", 125)]:
        a = read(m)
        assert len(a) == n and (a.deleted < a[k] - 1.0e-7).all()
        assert np.allclose(a[k] - a.deleted, a.deleted_gain)
    print("Aggregate checks passed. Timings are machine dependent.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active.")
    tests = unittest.defaultTestLoader.discover(".", pattern="test_*.py")
    if (
        tests.countTestCases() != 17
        or not unittest.TextTestRunner(stream=sys.stdout).run(tests).wasSuccessful()
    ):
        raise SystemExit(1)
    check()
