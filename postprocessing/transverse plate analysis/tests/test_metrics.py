"""Regression checks for the recommended volume-weighted statistics."""
import unittest
import numpy as np
from metric_utils import volume_weighted_median
class Tests(unittest.TestCase):
    def test_volume_weighted_median(self):
        self.assertEqual(volume_weighted_median([1,2,5],[1,8,1]),2.)
        self.assertEqual(volume_weighted_median([1,20],[9,1]),1.)
    def test_reject_invalid_volumes(self):
        with self.assertRaises(ValueError):volume_weighted_median([1,2],[0,1])
if __name__=='__main__':unittest.main()
