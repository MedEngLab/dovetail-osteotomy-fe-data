"""Presentation assumptions must not silently alter or conceal source evidence."""
from pathlib import Path
import struct,tempfile,unittest,zlib
import numpy as np
from study_support.figure_presentation import display_pressures,scalar_six
from study_support.figure_style import stamp_png


class FigurePresentationTests(unittest.TestCase):
    def test_missing_display_zero_keeps_mask_and_preserves_record(self):
        original=np.array([1e6,2e6,3e6]);before=original.copy()
        pressure,missing=display_pressures([10,11],lambda i:None if i==10 else {'pressure_native':original},1e-6)
        np.testing.assert_array_equal(missing,[True,False])
        np.testing.assert_array_equal(pressure,[[0,0,0],[1,2,3]])
        np.testing.assert_array_equal(original,before)
        # A genuine measured zero is distinguishable from an absent ECT row.
        measured,mask=display_pressures([3],lambda i:{'pressure_native':np.zeros(3)},1.)
        self.assertFalse(mask[0]);np.testing.assert_array_equal(measured,[[0,0,0]])

    def test_bad_recorded_pressure_is_rejected(self):
        for record in ([1,-2,3],[np.nan,0,0],[1,2]):
            with self.assertRaises(ValueError):display_pressures([1],lambda i:{'pressure_native':record},1.)

    def test_pressure_display_retains_linear_corner_field(self):
        actual=scalar_six(np.array([[0.,2.,8.]]))
        np.testing.assert_array_equal(actual,[[0,2,8,1,5,4]])
        np.testing.assert_array_equal(scalar_six(np.zeros((1,3))),np.zeros((1,6)))

    def test_dpi_update_is_lossless_and_idempotent(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'figure.png'
            pixels=np.arange(240,dtype=np.uint8).reshape(8,10,3)
            Image.fromarray(pixels).save(path,dpi=(220,220))
            def idat(data):
                blocks=[];offset=8
                while offset<len(data):
                    size=struct.unpack('>I',data[offset:offset+4])[0]
                    if data[offset+4:offset+8]==b'IDAT':blocks.append(data[offset:offset+size+12])
                    offset+=size+12
                return b''.join(blocks)
            before=idat(path.read_bytes());stamp_png(path);first=path.read_bytes()
            with Image.open(path) as opened:
                np.testing.assert_array_equal(np.asarray(opened),pixels)
                self.assertAlmostEqual(opened.info['dpi'][0],300,places=2)
            self.assertEqual(idat(first),before)
            stamp_png(path);self.assertEqual(path.read_bytes(),first)


if __name__=='__main__':unittest.main()
