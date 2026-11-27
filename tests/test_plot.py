import os
import struct
import tempfile
import unittest

from facet import library, plot
from facet.model import Model
from facet.solve import solve_lp


class PolygonTests(unittest.TestCase):
    def test_mix_has_six_corners(self):
        polygon = plot.feasible_polygon(plot.half_planes(library.build("mix"), ["tables", "chairs"]))
        corners = sorted((round(x, 6), round(y, 6)) for x, y in polygon)
        self.assertEqual(corners, [(0.0, 0.0), (0.0, 1.0), (1.0, 2.0),
                                   (2.0, 2.0), (3.0, 1.5), (4.0, 0.0)])

    def test_the_optimum_is_one_of_the_corners(self):
        model = library.build("mix")
        outcome = solve_lp(model)
        polygon = plot.feasible_polygon(plot.half_planes(model, ["tables", "chairs"]))
        target = (float(outcome.x["tables"]), float(outcome.x["chairs"]))
        hits = [point for point in polygon
                if abs(point[0] - target[0]) < 1e-6 and abs(point[1] - target[1]) < 1e-6]
        self.assertEqual(len(hits), 1)

    def test_a_line_outside_the_region_is_excluded(self):
        polygon = plot.feasible_polygon([(1.0, 0.0, -5.0, 1), (-1.0, 0.0, 4.0, 1)])
        self.assertEqual(polygon, [])

    def test_a_single_plane_keeps_the_half_of_the_box_it_allows(self):
        polygon = plot.feasible_polygon([(1.0, 0.0, -5.0, 1)], box=10.0)
        self.assertEqual(sorted((round(x, 6), round(y, 6)) for x, y in polygon),
                         [(-10.0, -10.0), (-10.0, 10.0), (-5.0, -10.0), (-5.0, 10.0)])

    def test_half_planes_include_both_bounds(self):
        model = Model()
        model.var("x", 0, 4)
        model.var("y", 1)
        model.set_objective({"x": 1})
        planes = plot.half_planes(model, ["x", "y"])
        self.assertEqual(len(planes), 3)

    def test_an_equality_becomes_two_planes(self):
        model = Model()
        model.var("x", 0)
        model.var("y", 0)
        model.row("pin", {"x": 1, "y": -1}, "=", 2)
        model.set_objective({"x": 1})
        planes = plot.half_planes(model, ["x", "y"])
        self.assertEqual(planes[:2], [(1.0, -1.0, 2.0, 1), (-1.0, 1.0, -2.0, 1)])

    def test_a_row_that_misses_both_axes_is_skipped(self):
        model = Model()
        model.var("x", 0)
        model.var("y", 0)
        model.var("z", 0)
        model.row("far", {"z": 1}, "<=", 3)
        model.set_objective({"x": 1})
        self.assertEqual(len(plot.half_planes(model, ["x", "y"])), 2)


class PngTests(unittest.TestCase):
    def test_the_file_starts_with_a_png_signature(self):
        data = plot.png(library.build("mix"), solve_lp(library.build("mix")), 120, 90)
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_the_header_reports_the_size(self):
        data = plot.png(library.build("mix"), solve_lp(library.build("mix")), 123, 88)
        width, height = struct.unpack(">II", data[16:24])
        self.assertEqual((width, height), (123, 88))

    def test_the_chunks_are_well_formed(self):
        data = plot.png(library.build("mix"), solve_lp(library.build("mix")), 64, 48)
        position = 8
        tags = []
        while position < len(data):
            length = struct.unpack(">I", data[position:position + 4])[0]
            tag = data[position + 4:position + 8]
            tags.append(tag)
            position += 12 + length
        self.assertEqual(tags, [b"IHDR", b"IDAT", b"IEND"])
        self.assertEqual(position, len(data))

    def test_it_writes_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "figure.png")
            plot.save(library.build("mix"), solve_lp(library.build("mix")), path, 100, 80)
            self.assertGreater(os.path.getsize(path), 1000)

    def test_three_variables_are_refused(self):
        model = Model()
        for name in ("a", "b", "c"):
            model.var(name, 0)
        model.set_objective({"a": 1})
        with self.assertRaises(plot.PlotError):
            plot.png(model, solve_lp(model))

    def test_an_unsolved_model_is_refused(self):
        model = Model()
        model.var("x", 0)
        model.var("y", 0)
        model.row("low", {"x": 1}, "<=", 0)
        model.row("high", {"x": 1}, ">=", 1)
        model.set_objective({"x": 1})
        with self.assertRaises(plot.PlotError):
            plot.png(model, solve_lp(model))


if __name__ == "__main__":
    unittest.main()
