"""Offline checks for the oracle and the test harness. No Warp import or device use."""

import unittest

from check_texture import UPSTREAM, accepted, batches, expected, verify


# Hand-enumerated row-major texel IDs, independent of the index formula.
TEXELS = {
    (2, 0): [0, 2],
    (2, 1): [0],
    (4, 0): [0, 0, 0, 0, 0, 3, 0, 3, 0, 2, 3, 0, 1, 2, 3, 0],
    (4, 1): [0, 0, 0, 0, 0, 12, 0, 12, 0, 8, 12, 0, 4, 8, 12, 0],
}


def fixture(size, axis, channels, coords):
    return [[1 + index * channels + ch for ch in range(channels)]
            for index in TEXELS[size, axis]]


class TextureRegression(unittest.TestCase):
    def test_independent_texel_ids(self):
        self.assertEqual(sum(len(batch) for _, _, batch in batches()), 35)
        self.assertEqual(verify(fixture), [])

    def test_clamp_and_wrap(self):
        self.assertEqual(expected(4, 0, 2, (-0.125, -1.0)), [7, 8])
        self.assertEqual(expected(4, 1, 1, (1.5, -0.125)), [16])
        self.assertEqual(expected(4, 0, 1, (0.25, 0.0)), [2])

    def test_truncation_instead_of_floor(self):
        def truncate(size, axis, channels, coords):
            rows = fixture(size, axis, channels, coords)
            for i, uv in enumerate(coords):
                if uv[axis] < 0:
                    index = (int(uv[axis] * size) % size) * size**axis
                    rows[i] = [1 + index * channels + ch for ch in range(channels)]
            return rows

        self.assertEqual(len(verify(truncate)), 84)

    def test_seam_uses_last_texel(self):
        def seam_fault(size, axis, channels, coords):
            rows = fixture(size, axis, channels, coords)
            for i, uv in enumerate(coords):
                if uv[axis].is_integer():
                    rows[i] = [x + channels * (size - 1) * size**axis for x in rows[i]]
            return rows

        self.assertEqual(len(verify(seam_fault)), 70)

    def test_nonfinite_channel_and_incomplete_result(self):
        def nan(size, axis, channels, coords):
            rows = fixture(size, axis, channels, coords)
            if (size, axis, channels) == (4, 1, 4):
                rows[-1][-1] = float("nan")
            return rows

        self.assertEqual(len(verify(nan)), 1)
        with self.assertRaises(ValueError):
            verify(lambda *args: fixture(*args)[:-1])
        with self.assertRaises(ValueError):
            verify(lambda *args: [row[:-1] for row in fixture(*args)])

    def test_upstream_gate(self):
        methods = {(mod, stem) for mod, names in UPSTREAM.items() for stem in names.split()}
        self.assertEqual(len(methods), 20)
        result = unittest.TestResult()
        self.assertFalse(accepted(result))
        result.testsRun = 20
        self.assertTrue(accepted(result))
        result.addSkip(self, "unavailable")
        self.assertFalse(accepted(result))
