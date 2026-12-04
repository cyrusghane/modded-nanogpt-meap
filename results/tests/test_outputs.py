"""The checked-in tables and plots are current and well formed."""
import contextlib
import csv
import io
import os
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import plots as P  # noqa: E402
import tables as T  # noqa: E402


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class Tables(unittest.TestCase):
    def read(self, name):
        with open(os.path.join(T.OUT, name + ".csv"), newline="") as f:
            return list(csv.reader(f))

    def test_every_table_is_current(self):
        self.assertEqual(quiet(T.main, ["--check"]), 0)

    def test_tables_are_rectangular_with_named_columns(self):
        for name in T.TABLES:
            rows = self.read(name)
            self.assertGreater(len(rows), 1, name)
            self.assertTrue(all(cell for cell in rows[0]), name)
            self.assertEqual({len(r) for r in rows}, {len(rows[0])}, name)

    def test_one_row_per_run(self):
        rows = self.read("runs")[1:]
        self.assertEqual(len(rows), 17)
        self.assertEqual(sorted({r[0] for r in rows}), ["copy", "masking"])
        self.assertEqual(sum(r[0] == "masking" for r in rows), 8)


    def test_step_value_lists_all_fifteen_upstream_runs(self):
        rows = self.read("step_value")[1:]
        self.assertEqual([sum(r[0] == n for r in rows) for n in ("1375", "1390")], [10, 5])


class Plots(unittest.TestCase):
    def test_every_plot_is_current(self):
        self.assertEqual(quiet(P.main, ["--check"]), 0)

    def test_every_plot_is_well_formed_svg(self):
        for name in P.PLOTS:
            root = ET.parse(os.path.join(P.OUT, name + ".svg")).getroot()
            self.assertTrue(root.tag.endswith("svg"), name)
            for el in root.iter():
                for value in el.attrib.values():
                    self.assertNotIn("nan", value.lower(), name)
                    self.assertNotIn("inf", value.lower().replace("font", ""), name)

    def test_num_drops_trailing_zeros(self):
        self.assertEqual([P.num(12.0), P.num(12.34), P.num(7), P.num("x")], ["12", "12.3", "7", "x"])


if __name__ == "__main__":
    unittest.main()
