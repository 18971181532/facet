import itertools
import unittest
from fractions import Fraction

from facet import library
from facet.mip import LIMIT, solve_mip
from facet.solve import solve_lp
from facet.verify import verify


def knapsack_dp(weights, values, capacity):
    best = [0] * (capacity + 1)
    for weight, value in zip(weights, values):
        for room in range(capacity, weight - 1, -1):
            best[room] = max(best[room], best[room - weight] + value)
    return best[capacity]


class KnapsackTests(unittest.TestCase):
    def test_it_matches_a_dynamic_program(self):
        model = library.build("knapsack")
        weights = [int(model.rows[0].coeffs[f"x{i}"]) for i in range(12)]
        values = [int(model.objective[f"x{i}"]) for i in range(12)]
        outcome = solve_mip(model)
        self.assertEqual(outcome.status, "integer-optimal")
        self.assertEqual(outcome.objective, knapsack_dp(weights, values, 40))

    def test_the_answer_is_integral(self):
        outcome = solve_mip(library.build("knapsack"))
        for name, value in outcome.incumbent.items():
            self.assertEqual(value.denominator, 1, name)

    def test_the_tree_verifies(self):
        outcome = solve_mip(library.build("knapsack"))
        verdict = verify(outcome.document)
        self.assertTrue(verdict.ok, verdict.report())

    def test_the_tree_has_the_nodes_it_says(self):
        outcome = solve_mip(library.build("knapsack"))
        walker = 0
        stack = [outcome.document["witness"]["tree"]]
        while stack:
            node = stack.pop()
            walker += 1
            if "branch" in node:
                stack.append(node["branch"]["down"])
                stack.append(node["branch"]["up"])
        self.assertEqual(walker, outcome.nodes)


class AssignmentTests(unittest.TestCase):
    def test_it_matches_brute_force(self):
        model = library.build("assignment")
        cost = [[int(model.objective[f"a{i}{j}"]) for j in range(5)] for i in range(5)]
        best = min(sum(cost[i][order[i]] for i in range(5))
                   for order in itertools.permutations(range(5)))
        self.assertEqual(solve_mip(model).objective, best)

    def test_the_relaxation_is_already_integral(self):
        model = library.build("assignment")
        self.assertEqual(solve_lp(model).objective, solve_mip(model).objective)


class GapTests(unittest.TestCase):
    def test_the_relaxation_is_cheaper(self):
        model = library.build("cover")
        self.assertEqual(solve_lp(model).objective, Fraction(3, 2))
        self.assertEqual(solve_mip(model).objective, Fraction(2))

    def test_the_tree_verifies(self):
        self.assertTrue(verify(solve_mip(library.build("cover")).document).ok)


class InfeasibilityTests(unittest.TestCase):
    def test_no_integer_point(self):
        from facet.model import Model

        model = Model("halves", "min")
        model.var("x", 0, 4, integer=True)
        model.var("y", 0, 4, integer=True)
        model.row("sum", {"x": 1, "y": 1}, "=", "1/2")
        model.set_objective({"x": 1, "y": 1})
        outcome = solve_mip(model)
        self.assertEqual(outcome.status, "integer-infeasible")
        self.assertIsNone(outcome.incumbent)
        self.assertTrue(verify(outcome.document).ok)

    def test_the_relaxation_of_that_model_is_feasible(self):
        from facet.model import Model

        model = Model("halves", "min")
        model.var("x", 0, 4, integer=True)
        model.var("y", 0, 4, integer=True)
        model.row("sum", {"x": 1, "y": 1}, "=", "1/2")
        model.set_objective({"x": 1, "y": 1})
        self.assertEqual(solve_lp(model).status, "optimal")


class LimitTests(unittest.TestCase):
    def test_a_tiny_budget_stops_the_search(self):
        model = library.build("knapsack")
        outcome = solve_mip(model, node_limit=10)
        self.assertEqual(outcome.status, LIMIT)
        self.assertFalse(outcome.proved)
        self.assertIsNotNone(outcome.incumbent)
        self.assertIn("no proof", outcome.summary())

    def test_the_document_claims_only_feasibility(self):
        outcome = solve_mip(library.build("knapsack"), node_limit=10)
        self.assertEqual(outcome.document["kind"], "feasible")
        self.assertFalse(outcome.document["claim"]["proved_optimal"])
        self.assertTrue(verify(outcome.document).ok)

    def test_without_any_incumbent_there_is_no_document(self):
        model = library.build("knapsack")
        outcome = solve_mip(model, node_limit=1)
        self.assertEqual(outcome.status, LIMIT)
        self.assertIsNone(outcome.document)


class TreeRuleTests(unittest.TestCase):
    def test_row_names_may_not_shadow_branch_rows(self):
        from facet.model import Model

        model = Model("bad")
        model.var("x", 0, 3, integer=True)
        model.row("branch[0]", {"x": 1}, "<=", 2)
        model.set_objective({"x": 1})
        with self.assertRaises(ValueError):
            solve_mip(model)

    def test_an_integral_relaxation_needs_one_node(self):
        from facet.model import Model

        model = Model("easy", "max")
        model.var("x", 0, 4, integer=True)
        model.row("r", {"x": 1}, "<=", 3)
        model.set_objective({"x": 2})
        outcome = solve_mip(model)
        self.assertEqual(outcome.nodes, 1)
        self.assertEqual(outcome.objective, 6)


if __name__ == "__main__":
    unittest.main()
