import unittest
import numpy as np
from topontk import first_gain, correct
from experiments.annulus import ring


class TestTransfer(unittest.TestCase):
    def test_annulus(self):
        C, q, y = ring(1)
        self.assertAlmostEqual(first_gain(C[:, :-1],q,y[q]),.28)
        self.assertAlmostEqual(first_gain(C,q,y[q]),0.)

    def test_reversal(self):
        C = np.array([[1,-1,1,0,0,0,0],[0,1,0,-1,1,0,0],[1,0,0,0,0,1,-1]]).T
        q = np.array([False,False,True,True,True,False,False])
        y = C @ [1,-2,0]
        for D, errors in [(C[:,:2],[277/64,8501/4096,0]),(C,[1900/441,407140/194481,1/3])]:
            f = np.zeros_like(y,dtype=float)
            P = D @ np.linalg.pinv(D)
            for goal in errors[:2]:
                f += P @ (q * (y-f))
                self.assertAlmostEqual(np.linalg.norm((y-f)[~q])**2,goal)
            p = correct(D,q,y[q]).prediction
            self.assertAlmostEqual(np.linalg.norm(y[~q]-p)**2,errors[2])

    def test_random(self):
        rng = np.random.default_rng(2027)
        for k in range(1,6):
            C, _, _ = ring(k)
            for D in [C[:,:-1], np.abs(C[:,:-1])]:
                X = np.column_stack([D,C[:,-1] if D.min()<0 else np.abs(C[:,-1])])
                P = D @ np.linalg.pinv(D)
                for _ in range(10):
                    y = D @ rng.normal(size=D.shape[1])
                    g = rng.normal(size=len(y))
                    i = rng.permutation(len(y))[:len(y)//2]
                    j = np.setdiff1d(np.arange(len(y)),i)
                    step = rng.uniform(.05,1.95)
                    f = step * (P[:,i] @ y[i])
                    gain = np.sum(y[j]**2-(y[j]-f[j])**2)
                    self.assertAlmostEqual(first_gain(D,i,y[i],step=step),gain)
                    a,b = [correct(A,i,y[i],g[j],solver="svd").prediction for A in (D,X)]
                    self.assertAlmostEqual(np.sum((y[j]-b)**2-(y[j]-a)**2),np.sum((b-a)**2))

