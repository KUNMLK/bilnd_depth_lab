"""CPU checks for the continuous Student evaluation course."""
from types import SimpleNamespace
import unittest

import numpy as np

from bilnd_depth_lab import course


class CourseTests(unittest.TestCase):
    def test_route(self):
        cfg = SimpleNamespace(size=course.SIZE, seed=42)
        for level in range(9):
            d = (level + .5) / 9
            parts, origin = course.course_mesh(d, cfg)
            np.testing.assert_allclose(origin, course.SPAWN)
            bounds = np.stack([p.bounds for p in parts]) - origin
            self.assertTrue(np.isfinite(bounds).all())
            self.assertTrue((bounds[:, 1] > bounds[:, 0]).all())
            np.testing.assert_allclose(bounds[:, 0, :2].min(0), [-2., -2.1])
            np.testing.assert_allclose(bounds[:, 1, :2].max(0), [20., 2.1])

            def top(x, y=0.):
                inside = ((bounds[:, 0, :2] <= [x, y]) & (bounds[:, 1, :2] >= [x, y])).all(1)
                return bounds[inside, 1, 2].max()

            for x in (0, 5.8, 7.1, 8.3, 12.5, course.FINISH):
                self.assertAlmostEqual(top(x), 0.)
            for j in range(4):
                rise = .025 + .135 * d
                self.assertAlmostEqual(top(1.7 + j * .35), (j + 1) * rise)
                self.assertAlmostEqual(top(4.3 + j * .35), (3 - j) * rise)
            for start in (6.6, 7.6):
                self.assertAlmostEqual(top(start + .04 + .12 * d), course.PIT)
                self.assertAlmostEqual(top(start + .09 + .24 * d), 0.)
            for row in range(5):
                x = 9.3 + row * .6
                self.assertLessEqual(abs(top(x)), .045 * d)
                self.assertAlmostEqual(top(x, .3), course.PIT)
                self.assertAlmostEqual(top(x + .29), course.PIT)
            deltas = np.diff([top(13.0)] + [top(13.3 + .35 * j) for j in range(8)])
            self.assertTrue((deltas[:4] > 0).all() and (deltas[4:] < 0).all())
            np.testing.assert_allclose(sorted(deltas[:4]), sorted(-deltas[4:]))
            self.assertGreater(np.std(deltas[:4]), 0.)

    def test_reproducibility(self):
        def bounds(seed):
            parts, _ = course.course_mesh(.5, SimpleNamespace(size=course.SIZE, seed=seed))
            return np.stack([p.bounds for p in parts])

        np.testing.assert_allclose(bounds(42), bounds(42))
        self.assertFalse(np.allclose(bounds(42), bounds(43)))

    def test_stop_conditions(self):
        self.assertIsNone(course.result(16.9, 0., .78))
        self.assertEqual(course.result(17., 0., .78), "finish")
        self.assertEqual(course.result(5., 2.2, .78), "off course")
        self.assertEqual(course.result(7., 0., .1), "below track")
