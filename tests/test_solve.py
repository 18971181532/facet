import unittest
from fractions import Fraction

from facet import certify
from facet.model import Model
from facet.solve import audit, solve_lp


def lp(sense="min"):
    model = Model("tiny", sense)
    model.var("x", 0)
    model.var("y", 0)
    model.row("a", {"x": 1, "y": 1}, "<=", 8)
    model.row("b", {"x": 2, "y": 1}, "<=", 10)
    model.set_objective({"x": -3, "y": -2})
    return model


class StatusTests(unittest.TestCase):
    def test_minimum(self):
        outcome = solve_lp(lp())
        self.assertEqual(outcome.status, "optimal")
        self.assertEqual(outcome.objective, Fraction(-18))
        self.assertEqual(outcome.x, {"x": Fraction(2), "y": Fraction(6)})

    def test_maximum(self):
        outcome = solve_lp(lp("max"))
        self.assertEqual(outcome.status, "optimal")
        self.assertEqual(outcome.objective, Fraction(0))

    def test_infeasible(self):
        model = Model()
        model.var("x", 0)
        model.row("low", {"x": 1}, "<=", 0)
        model.row("high", {"x": 1}, ">=", 1)
        model.set_objective({"x": 1})
        outcome = solve_lp(model)
        self.assertEqual(outcome.status, "infeasible")
        self.assertIsNone(outcome.objective)
        self.assertTrue(audit(outcome).ok)

    def test_unbounded(self):
        model = Model()
        model.var("x", 0)
        model.row("floor", {"x": 1}, ">=", 3)
        model.set_objective({"x": -1})
        outcome = solve_lp(model)
        self.assertEqual(outcome.status, "unbounded")
        self.assertEqual(outcome.slope, Fraction(-1))
        self.assertEqual(outcome.start["x"], Fraction(3))
        self.assertEqual(outcome.direction["x"], Fraction(1))
        self.assertTrue(audit(outcome).ok)

    def test_empty_model(self):
        outcome = solve_lp(Model())
        self.assertEqual(outcome.status, "optimal")
        self.assertEqual(outcome.objective, Fraction(0))

    def test_free_variable(self):
        model = Model()
        model.var("x", None, None)
        model.row("r", {"x": 1}, ">=", 3)
        model.set_objective({"x": 1})
        outcome = solve_lp(model)
        self.assertEqual(outcome.status, "optimal")
        self.assertEqual(outcome.x["x"], Fraction(3))

    def test_offset_is_part_of_the_objective(self):
        model = Model()
        model.var("x", 0)
        model.row("r", {"x": 1}, "<=", 4)
        model.set_objective({"x": 2}, Fraction(-1))
        self.assertEqual(solve_lp(model).objective, Fraction(-1))
        model.sense = "max"
        self.assertEqual(solve_lp(model).objective, Fraction(7))

    def test_every_answer_carries_a_certificate(self):
        for model in (lp(), lp("max")):
            with self.subTest(sense=model.sense):
                outcome = solve_lp(model)
                self.assertEqual(outcome.document["kind"], "optimal")
                self.assertTrue(audit(outcome).ok)


class ConventionTests(unittest.TestCase):
    def test_a_shadow_price_of_a_capacity_row_is_negative_when_minimising(self):
        outcome = solve_lp(lp())
        self.assertEqual(outcome.dual["a"], Fraction(-1))
        self.assertEqual(outcome.dual["b"], Fraction(-1))

    def test_a_shadow_price_of_a_capacity_row_is_positive_when_maximising(self):
        model = Model(sense="max")
        model.var("x", 0)
        model.row("cap", {"x": 1}, "<=", 4)
        model.set_objective({"x": 3})
        outcome = solve_lp(model)
        self.assertEqual(outcome.dual["cap"], Fraction(3))

    def test_farkas_multipliers_keep_one_convention_for_both_senses(self):
        for sense in ("min", "max"):
            model = Model(sense=sense)
            model.var("x", 0)
            model.row("low", {"x": 1}, "<=", 0)
            model.row("high", {"x": 1}, ">=", 1)
            model.set_objective({"x": 1})
            outcome = solve_lp(model)
            self.assertLessEqual(outcome.dual["low"], 0)
            self.assertGreaterEqual(outcome.dual["high"], 0)


class ReportingTests(unittest.TestCase):
    def test_the_path_starts_at_the_origin(self):
        outcome = solve_lp(lp())
        self.assertEqual(outcome.path[0], {"x": Fraction(0), "y": Fraction(0)})
        self.assertEqual(outcome.path[-1], outcome.x)

    def test_the_summary_mentions_pivots(self):
        self.assertIn("pivots", solve_lp(lp()).summary())

    def test_statistics_reach_the_document(self):
        outcome = solve_lp(lp())
        self.assertEqual(outcome.document["solver"]["pivots"], outcome.pivots)

    def test_a_broken_model_is_refused_before_solving(self):
        model = Model()
        model.var("x", 0)
        model.rows.append(type(model.rows[0]) if model.rows else None) if False else None
        model.row("r", {"x": 1}, "<=", 1)
        model.rows[0].sense = "?"
        with self.assertRaises(ValueError):
            solve_lp(model)


if __name__ == "__main__":
    unittest.main()
