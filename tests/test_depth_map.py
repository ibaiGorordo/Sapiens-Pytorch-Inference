import unittest

import cv2
import numpy as np

from sapiens_inference.depth import draw_depth_map


class DepthMapTests(unittest.TestCase):
    def test_masked_values_do_not_change_foreground_contrast(self):
        depths = np.array([[0, np.nan, np.inf, 1e-8, 2e-8]], dtype=np.float32)
        expected = cv2.applyColorMap(np.array([[255, 0]], dtype=np.uint8), cv2.COLORMAP_INFERNO)
        with np.errstate(all="raise"):
            colors = draw_depth_map(depths)
        np.testing.assert_array_equal(colors[:, 3:], expected)
        self.assertTrue((colors[:, :3] == 128).all())

    def test_constant_and_fully_masked_maps(self):
        with np.errstate(all="raise"):
            flat = draw_depth_map(np.ones((2, 2), dtype=np.float32))
            masked = draw_depth_map(np.zeros((2, 2), dtype=np.float32))
        expected = cv2.applyColorMap(np.full((2, 2), 255, dtype=np.uint8), cv2.COLORMAP_INFERNO)
        np.testing.assert_array_equal(flat, expected)
        self.assertTrue((masked == 128).all())
