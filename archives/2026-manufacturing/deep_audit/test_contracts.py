"""Independent, tiny mathematical examples. No submitted code or CANN is invoked."""

import cmath
import math
import struct
import unittest


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def transform(x, inverse=False, norm=True):
    n, m = len(x), len(x[0])
    factor = (2j if inverse else -2j) * math.pi
    scale = n * m if inverse and norm else 1
    return [
        [
            sum(
                x[i][j] * cmath.exp(factor * (i * k / n + j * freq / m))
                for i in range(n)
                for j in range(m)
            )
            / scale
            for freq in range(m)
        ]
        for k in range(n)
    ]


class ContractExamples(unittest.TestCase):
    def test_01_ball_query(self):
        def pick(points, k):
            hits = [i for i, x in enumerate(points) if x * x < 1]
            return (hits + [hits[0] if hits else 0] * k)[:k]

        self.assertEqual(pick([1, 0.9, 0.1, 0.2], 2), [1, 2])
        self.assertEqual(pick([1, 0.9, 0.1, 0.2], 4), [1, 2, 3, 1])
        self.assertEqual(pick([1, -1], 2), [0, 0])

    def test_02_fps_ties(self):
        def sample(x):
            best = [math.inf] * len(x)
            out = [0]
            for _ in range(2):
                best = [min(b, (p - x[out[-1]]) ** 2) for b, p in zip(best, x)]
                out.append(best.index(max(best)))
            return out

        self.assertEqual(sample([0, 1, -1, 1]), [0, 1, 2])
        self.assertEqual(sample([0] * 4), [0, 0, 0])

    def test_03_grid_index(self):
        sizes = [1, 1]
        n = [math.trunc(2 / s) + 1 for s in sizes]
        i, j = [math.trunc(x / s) for x, s in zip([2, 1], sizes)]
        self.assertEqual(i + n[0] * j, 5)
        self.assertEqual(f32(2**24 + 1), 2**24)

    def test_04_radius(self):
        def pick(ignore):
            return [
                j
                for j, x in enumerate([1, 0.8, 0, 2])
                if x * x <= 1 and not (ignore and j == 0)
            ][:2]

        self.assertEqual(pick(False), [0, 1])
        self.assertEqual(pick(True), [1, 2])

    def test_05_adjacent_pairs(self):
        a = [0, 0, 0.6, 0.8, -3, 4]
        self.assertEqual(
            [math.sqrt(x * x + y * y) for x, y in zip(a[::2], a[1::2])], [0, 1, 5]
        )

    def test_06_broadcast_direction(self):
        self.assertEqual([[a / b for b in (1, 2)] for a in (2, 4)], [[2, 1], [4, 2]])
        self.assertAlmostEqual((3 + 4j) / (2 - 1j), 0.4 + 2.2j)
        self.assertEqual(f32(f32(1e-30) ** 2), 0)

    def test_07_quadrant(self):
        for phase, expected in (
            (0, 1),
            (math.pi / 2, 1j),
            (-math.pi / 2, -1j),
            (math.pi, -1),
        ):
            self.assertAlmostEqual(cmath.exp(phase * 1j), expected)
        self.assertEqual(f32(1e10), f32(1e10 + 1))

    def test_08_shifted_impulse(self):
        x = [[int((i, j) == (1, 2)) for j in range(8)] for i in range(4)]
        spec = transform(x)
        self.assertAlmostEqual(spec[1][0], -1j)
        self.assertAlmostEqual(spec[1][1], -1)
        for a, b in zip(transform(spec, True), x):
            for v, w in zip(a, b):
                self.assertAlmostEqual(v, w)

    def test_09_normalization(self):
        x = [[1j, 0], [0, 0]]
        for norm, h, expected in ((True, 1, 1j), (False, 1, 4j), (False, 0.25, 1j)):
            spec = [[v * h for v in row] for row in transform(x)]
            self.assertAlmostEqual(transform(spec, True, norm)[0][0], expected)

    def test_10_transpose(self):
        rot = [[1, 2, 0], [0, 1, 0], [0, 0, 1]]

        def hit(matrix):
            x, y, z = [sum(a * b for a, b in zip(row, (1, 0, 0))) for row in matrix]
            return 0 < x < 2 and y * y + z * z < 1.5**2

        self.assertFalse(hit(zip(*rot)))
        self.assertTrue(hit(rot))

    def test_11_disjoint_tiles(self):
        src = [11, 22, 33]
        out = []
        for i in (2, 0, 2, 1):
            value = 0
            for lo, hi in ((0, 2), (2, 3)):
                value |= src[i] if lo <= i < hi else 0
            out.append(value)
        self.assertEqual(out, [33, 11, 33, 22])

    def test_12_nonmonotone(self):
        ptr, col = [0, 2, 1, 2], [1, 2]
        path = [0]
        for u in (0.25, 0.75, 0):
            v = path[-1]
            a, b = ptr[v : v + 2]
            path.append(col[a + int(u * (b - a))] if b > a else v)
        self.assertEqual(path, [0, 1, 1, 1])

    def test_13_first_min(self):
        x, ptr = [3, 1, 1, 2], [0, 0, 3, 3, 4]
        out = [
            min(((x[i], i) for i in range(a, b)), default=(0, len(x)))
            for a, b in zip(ptr, ptr[1:])
        ]
        self.assertEqual(out, [(0, 4), (1, 1), (0, 4), (2, 3)])

    def test_14_rounding(self):
        x, ptr = [2, -2, 3], [0, 2, 2, 3]
        self.assertEqual([sum(x[a:b]) for a, b in zip(ptr, ptr[1:])], [0, 0, 3])
        tiny = 2**-25
        self.assertEqual(f32(1 + tiny) - f32(1), 0)
        self.assertNotEqual(f32(tiny), 0)

    def test_15_structural_zero(self):
        def join(a, b):
            values = {}
            for i, k, x in a:
                for inner, j, y in b:
                    if k == inner:
                        values[i, j] = values.get((i, j), 0) + x * y
            return sorted(values.items())

        self.assertEqual(
            join([(0, 0, 1), (0, 1, 1)], [(0, 0, 1), (1, 0, -1)]), [((0, 0), 0)]
        )
        self.assertEqual(join([(0, 0, 1)], [(1, 0, 1)]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
