import unittest

from experiments.zstd_actual_size.analysis import compare_curves, frontier


class FrontierTests(unittest.TestCase):
    def test_dominated_high_rate_point_cannot_inflate_matched_quality_savings(self):
        a = [{"bpp": 1.0, "psnr": 30.0, "ssim": .9},
             {"bpp": 2.0, "psnr": 32.0, "ssim": .95},
             {"bpp": 3.0, "psnr": 31.0, "ssim": .96}]
        b = [{"bpp": 1.5, "psnr": 31.0, "ssim": .93}]
        self.assertEqual(len(frontier(a)), 2)
        row = compare_curves(a, b)[0]
        self.assertAlmostEqual(row["reference_bpp_at_same_psnr"], 2 ** .5)
        self.assertLess(row["bits_saved_at_same_psnr"], 0)

    def test_no_extrapolation_above_reference_quality(self):
        a = [{"bpp": 1., "psnr": 30., "ssim": .9},
             {"bpp": 2., "psnr": 32., "ssim": .95}]
        row = compare_curves(a, [{"bpp": 2.5, "psnr": 33., "ssim": .96}])[0]
        self.assertIsNone(row["bits_saved_at_same_psnr"])
        self.assertIsNone(row["psnr_gain_db"])


if __name__ == "__main__":
    unittest.main()
