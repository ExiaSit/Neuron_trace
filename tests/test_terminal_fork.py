import unittest
import numpy as np
from algorithms.tracing.terminal_fork import observe, match_pair, centerline, donor_daughters, DIRECTIONS


def volume(arms):
    origin=np.full(3,20.)
    xyz=np.indices((41,41,41))[::-1].transpose(1,2,3,0)-origin
    signal=np.zeros(xyz.shape[:3])
    for start,direction in arms:
        pos=xyz-start
        u=direction/np.linalg.norm(direction)
        length=np.clip(pos@u,0,16)
        dist2=np.sum((pos-length[...,None]*u)**2,axis=-1)
        signal=np.maximum(signal,35*np.exp(-dist2/(2*.8**2)))
    return signal+np.random.default_rng(123).normal(0,.3,signal.shape)


class TerminalFork(unittest.TestCase):
    def assess(self, arms):
        o=observe(volume(arms),np.full(3,20.),np.ones(3),np.array([1.,0,0]))
        return match_pair(o,o),o

    def test_y_and_measured_paths(self):
        origin=np.zeros(3)
        arms=[(origin,np.array(d)) for d in [(-1.,0,0),(.8,.6,0),(.8,-.6,0)]]
        (pair,reason),o=self.assess(arms)
        self.assertEqual(reason,'two_ridges')
        for i in pair:
            path=centerline(o,i)
            self.assertLess(np.linalg.norm(path[-1]-13*DIRECTIONS[i]),1.26)
            self.assertGreater(max(path[-1]@d for _,d in arms[1:]),12)

    def test_single_fiber_true_tip_and_separate_crossing(self):
        base=[(np.zeros(3),np.array([-1.,0,0]))]
        forward=(np.zeros(3),np.array([1.,0,0]))
        crossing=[(np.array([0.,0,5.]),np.array([.7,.7,0])),(np.array([0.,0,5.]),np.array([-.7,-.7,0]))]
        for arms in [base,base+[forward],base+[forward]+crossing]:
            self.assertFalse(self.assess(arms)[0][0])

    def test_two_distinct_donor_daughters_and_matching_upstream(self):
        directions=np.array([[.8,.6,0.],[.8,-.6,0.]])
        xyz=[[-2,0,0],[0,0,0],2*directions[0],2*directions[1]]
        rows={i:np.array([i,3,*p,1,par]) for i,(p,par) in enumerate(zip(xyz,[-1,0,1,1]))}
        kids={0:[1],1:[2,3]}
        args=rows,kids,1,np.ones(3)
        self.assertTrue(donor_daughters(*args,np.array([1.,0,0]),directions))
        self.assertIsNone(donor_daughters(*args,np.array([-1.,0,0]),directions))
        rows[3][2:5]=rows[2][2:5]
        self.assertIsNone(donor_daughters(*args,np.array([1.,0,0]),directions))


if __name__=='__main__':
    unittest.main()
