import unittest
from fractions import Fraction

from facet import enumerate as vertex_enum
from facet.model import Model


def box():
    model = Model("box", "max")
    model.var("x", 0, 2)
    model.var("y", 0, 3)
    model.set_objective({"x": 1, "y": 1})
    return model


class VertexTests(unittest.TestCase):
    def test_a_box_has_four_corners(self):
        self.assertEqual(len(vertex_enum.vertices(box())), 4)

    def test_the_best_corner(self):
        point, value = vertex_enum.best(box())
        self.assertEqual(point, {"x": Fraction(2), "y": Fraction(3)})
        self.assertEqual(value, Fraction(5))

    def test_a_triangle(self):
        model = Model("tri", "min")
        model.var("x", 0)
        model.var("y", 0)
        model.row("a", {"x": 1, "y": 1}, ">=", 1)
        model.set_objective({"x": 1, "y": 1})
        self.assertEqual(len(vertex_enum.vertices(model)), 2)

    def test_an_empty_region(self):
        model = Model()
        model.var("x", 0)
        model.var("y", 0)
        model.row("low", {"x": 1, "y": 1}, "<=", 0)
        model.row("high", {"x": 1, "y": 1}, ">=", 1)
        model.set_objective({"x": 1})
        self.assertEqual(vertex_enum.vertices(model), [])
        self.assertIsNone(vertex_enum.best(model))

    def test_a_point_region_is_one_vertex(self):
        model = Model()
        model.var("x", 0)
        model.var("y", 0)
        model.row("low", {"x": 1, "y": 1}, "<=", 0)
        model.row("high", {"x": 1, "y": 1}, ">=", 0)
        model.set_objective({"x": 1, "y": 1})
        found = vertex_enum.vertices(model)
        self.assertEqual([point for point, _ in found], [{"x": Fraction(0), "y": Fraction(0)}])

    def test_an_unbounded_region_still_lists_its_corner(self):
        model = Model("open", "min")
        model.var("x", 0)
        model.var("y", 0)
        model.row("floor", {"x": 1, "y": 1}, ">=", 2)
        model.set_objective({"x": -1, "y": -1})
        found = vertex_enum.vertices(model)
        self.assertEqual(sorted((point["x"], point["y"]) for point, _ in found),
                         [(Fraction(0), Fraction(2)), (Fraction(2), Fraction(0))])

    def test_parallel_lines_do_not_break_it(self):
        model = Model("par", "max")
        model.var("x", 0, 1)
        model.var("y", 0, 1)
        model.row("a", {"x": 1, "y": 1}, "<=", 1)
        model.row("b", {"x": 2, "y": 2}, "<=", 2)
        model.set_objective({"x": 1, "y": 1})
        self.assertEqual(len(vertex_enum.vertices(model)), 3)

    def test_three_variables_are_refused(self):
        model = Model()
        for name in ("a", "b", "c"):
            model.var(name, 0)
        model.set_objective({"a": 1})
        with self.assertRaises(ValueError):
            vertex_enum.lines(model)

    def test_feasible_point_check(self):
        point = {"x": Fraction(1), "y": Fraction(1)}
        self.assertTrue(vertex_enum.feasible(box(), point))
        self.assertFalse(vertex_enum.feasible(box(), {"x": Fraction(3), "y": Fraction(0)}))


if __name__ == "__main__":
    unittest.main()
