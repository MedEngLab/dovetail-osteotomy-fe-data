import unittest
import numpy as np
from fit_hole_axes import fit_two_coaxial_cylinders
class Cylinders(unittest.TestCase):
    def test_two_coaxial_cylinders(self):
        rng=np.random.default_rng(49)
        theta=np.linspace(0,2*np.pi,100,endpoint=False)
        radii=[2.0,3.5]; pts=[]
        for r in radii:
            for z in [-2,-1,0,1,2]:
                pts.extend([[r*np.cos(t),r*np.sin(t),z] for t in theta])
        pts=np.asarray(pts)+rng.normal(0,0.01,(len(pts),3))
        out=fit_two_coaxial_cylinders(pts,anchor_mm=[0,0,0])
        self.assertLess(abs(out['inner_radius_mm']-2),.1)
        self.assertLess(abs(out['outer_radius_mm']-3.5),.1)
        self.assertGreater(abs(np.dot(out['axis'],[0,0,1])),.98)
if __name__=='__main__':unittest.main()
