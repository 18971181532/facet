import copy
import json
import unittest
from fractions import Fraction

from facet import certify, library
from facet.model import Model
from facet.solve import solve_lp
from facet.verify import CertificateError, verify


def document(sense="min"):
    model = Model("toy", sense)
    model.var("x", 0)
    model.var("y", 0)
    model.row("a", {"x": 1, "y": 1}, "<=", 8)
    model.row("b", {"x": 2, "y": 1}, "<=", 10)
    model.set_objective({"x": -3, "y": -2})
    return solve_lp(model).document


class AcceptanceTests(unittest.TestCase):
    def test_a_fresh_certificate_passes(self):
        self.assertTrue(verify(document()).ok)

    def test_the_report_names_the_checks(self):
        report = verify(document()).report()
        self.assertIn("primal and dual objectives coincide", report)
        self.assertIn("complementary slackness", report)

    def test_a_maximisation_passes_too(self):
        self.assertTrue(verify(document("max")).ok)

    def test_every_library_problem_passes(self):
        from facet.mip import solve_mip

        for name in library.names():
            model = library.build(name)
            with self.subTest(problem=name):
                outcome = solve_mip(model) if model.is_integer_program else solve_lp(model)
                self.assertTrue(verify(outcome.document).ok)


class TamperTests(unittest.TestCase):
    def test_a_moved_point_is_caught(self):
        doc = document()
        doc["witness"]["x"]["x"] = "3"
        verdict = verify(doc)
        self.assertFalse(verdict.ok)
        self.assertIn("every row holds", verdict.failed()[0].label)

    def test_a_point_outside_the_bounds_is_caught(self):
        doc = document()
        doc["witness"]["x"]["x"] = "-1"
        self.assertFalse(verify(doc).ok)

    def test_a_broken_row_is_caught(self):
        doc = document()
        doc["witness"]["x"]["y"] = "7"
        verdict = verify(doc)
        self.assertFalse(verdict.ok)
        self.assertIn("row", verdict.failed()[0].label)

    def test_a_flipped_multiplier_sign_is_caught(self):
        doc = document()
        doc["witness"]["y"]["a"] = "1"
        verdict = verify(doc)
        self.assertFalse(verdict.ok)
        self.assertIn("sign", verdict.failed()[0].label)

    def test_a_multiplier_off_by_a_thousandth_is_caught(self):
        doc = document()
        doc["witness"]["y"]["b"] = "-1/1000"
        self.assertFalse(verify(doc).ok)

    def test_a_raised_objective_is_caught(self):
        doc = document()
        doc["claim"]["objective"] = "-17"
        verdict = verify(doc)
        self.assertFalse(verdict.ok)
        self.assertIn("claimed objective", verdict.failed()[0].label)

    def test_a_missing_variable_is_caught(self):
        doc = document()
        del doc["witness"]["x"]["y"]
        self.assertFalse(verify(doc).ok)

    def test_an_unknown_variable_is_caught(self):
        doc = document()
        doc["witness"]["x"]["z"] = "0"
        self.assertFalse(verify(doc).ok)

    def test_a_different_model_is_caught(self):
        doc = document()
        other = certify.model_to_json(library.build("blend"))
        verdict = verify(doc, other)
        self.assertFalse(verdict.ok)
        self.assertIn("different model", verdict.message)

    def test_the_same_model_in_another_order_still_matches(self):
        doc = document()
        expected = copy.deepcopy(doc["model"])
        expected["rows"].reverse()
        expected["variables"].reverse()
        self.assertTrue(verify(doc, expected).ok)

    def test_a_bad_infeasible_multiplier_is_caught(self):
        model = Model()
        model.var("x", 0)
        model.row("low", {"x": 1}, "<=", 0)
        model.row("high", {"x": 1}, ">=", 1)
        model.set_objective({"x": 1})
        doc = solve_lp(model).document
        doc["witness"]["y"]["low"] = "1"
        self.assertFalse(verify(doc).ok)

    def test_a_weak_infeasible_certificate_is_caught(self):
        model = Model()
        model.var("x", 0)
        model.row("low", {"x": 1}, "<=", 0)
        model.row("high", {"x": 1}, ">=", 1)
        model.set_objective({"x": 1})
        doc = solve_lp(model).document
        doc["witness"]["y"] = {"low": "0", "high": "0"}
        self.assertFalse(verify(doc).ok)

    def test_a_wrong_unbounded_direction_is_caught(self):
        model = Model()
        model.var("x", 0)
        model.var("y", 0)
        model.row("floor", {"x": 1, "y": 1}, ">=", 1)
        model.set_objective({"x": -1, "y": -5})
        doc = solve_lp(model).document
        doc["witness"]["d"] = {"x": "0", "y": "-1"}
        self.assertFalse(verify(doc).ok)

    def test_a_zero_direction_is_caught(self):
        model = Model()
        model.var("x", 0)
        model.row("floor", {"x": 1}, ">=", 1)
        model.set_objective({"x": -1})
        doc = solve_lp(model).document
        doc["witness"]["d"] = {"x": "0"}
        verdict = verify(doc)
        self.assertFalse(verdict.ok)
        self.assertIn("not zero", verdict.failed()[0].label)


class StructureTests(unittest.TestCase):
    def test_not_a_certificate(self):
        with self.assertRaises(CertificateError):
            verify({"hello": "world"})

    def test_wrong_version(self):
        doc = document()
        doc["version"] = 99
        with self.assertRaises(CertificateError):
            verify(doc)

    def test_unknown_kind(self):
        doc = document()
        doc["kind"] = "wishful"
        with self.assertRaises(CertificateError):
            verify(doc)

    def test_missing_model_field(self):
        doc = document()
        del doc["model"]["variables"]
        with self.assertRaises(CertificateError):
            verify(doc)

    def test_a_duplicate_variable_in_the_model_is_refused(self):
        doc = document()
        doc["model"]["variables"].append({"name": "x", "lower": "0", "upper": None,
                                          "integer": False})
        with self.assertRaises(CertificateError):
            verify(doc)

    def test_a_row_naming_an_unknown_variable_is_refused(self):
        doc = document()
        doc["model"]["rows"][0]["coeffs"]["ghost"] = "1"
        with self.assertRaises(CertificateError):
            verify(doc)

    def test_the_document_survives_json(self):
        doc = document()
        round_tripped = json.loads(json.dumps(doc))
        self.assertTrue(verify(round_tripped).ok)

    def test_feasible_is_honest_about_what_it_proves(self):
        model = Model("m", "max")
        model.var("x", 0, 10, integer=True)
        model.set_objective({"x": 1})
        doc = certify.feasible(model, {"x": Fraction(3)}, Fraction(3), "node budget")
        verdict = verify(doc)
        self.assertTrue(verdict.ok)
        self.assertTrue(any("no optimality" in check.label for check in verdict.checks))


class TamperedTreeTests(unittest.TestCase):
    """The search tree is data, so it can be edited -- and has to be checked."""

    def setUp(self):
        from facet.mip import solve_mip

        self.doc = solve_mip(library.build("cover")).document
        self.assertTrue(verify(self.doc).ok)

    def broken(self):
        return copy.deepcopy(self.doc)

    def test_a_branch_on_a_whole_number_is_refused(self):
        doc = self.broken()
        tree = doc["witness"]["tree"]
        tree["branch"]["value"] = "1"
        verdict = verify(doc)
        self.assertFalse(verdict.ok)
        self.assertTrue(any("branches at the node's own value" in check.label
                            for check in verdict.failed()))

    def test_a_leaf_that_claims_a_better_bound_is_refused(self):
        doc = self.broken()
        leaf = doc["witness"]["tree"]["branch"]["down"]
        leaf["bound"] = str(Fraction(leaf["bound"]) - 1)
        verdict = verify(doc)
        self.assertFalse(verdict.ok)
        self.assertTrue(any("the node bound is valid" in check.label
                            for check in verdict.failed()))

    def test_an_incumbent_moved_off_the_lattice_is_refused(self):
        doc = self.broken()
        doc["witness"]["incumbent"]["s1"] = "1/2"
        verdict = verify(doc)
        self.assertFalse(verdict.ok)

    def test_a_leaf_deleted_from_the_tree_is_refused(self):
        doc = self.broken()
        doc["witness"]["tree"]["branch"]["up"] = {}
        with self.assertRaises(CertificateError):
            verify(doc)


if __name__ == "__main__":
    unittest.main()
