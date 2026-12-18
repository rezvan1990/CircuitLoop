"""Unit tests for the Quebec Bas-Saint-Laurent regional waste analysis module."""

import unittest

from region import allocation, load


class AuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load()
        self.out = {k: d["outside_t"] for k, d in self.data.items() if d["outside_t"]}

    def test_totals(self) -> None:
        self.assertEqual(len(self.data), 8)
        self.assertEqual(len(self.out), 4)
        self.assertEqual(sum(self.out.values()), 9399)
        self.assertEqual(sum(d["total_t"] for d in self.data.values()), 29816)

    def test_constraints(self) -> None:
        for b in range(0, 10001, 500):
            for p in ["volume", "equity"]:
                a = allocation(self.out, b, p)
                self.assertAlmostEqual(sum(a.values()), min(b, 9399))
                for k, v in a.items():
                    self.assertTrue(0 <= v <= self.out[k] + 1e-8)
                    if p == "equity":
                        self.assertAlmostEqual(v / self.out[k], min(1, b / 9399))

    def test_priority(self) -> None:
        self.assertEqual(allocation(self.out, 2000, "volume")["La Mitis"], 2000)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            allocation(self.out, -100, "volume")
        with self.assertRaises(ValueError):
            allocation(self.out, 1000, "unknown")


if __name__ == "__main__":
    unittest.main()
