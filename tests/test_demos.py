import unittest
from fractions import Fraction

from facet import demos, library
from facet.mip import solve_mip
from facet.solve import solve_lp


class ListingTests(unittest.TestCase):
    def test_every_demo_builds(self):
        for name in demos.ORDER:
            with self.subTest(demo=name):
                demo = demos.run(name)
                self.assertEqual(demo.name, name)
                self.assertTrue(demo.title)
                self.assertTrue(demo.body)
                self.assertTrue(demo.claims)

    def test_run_all_returns_them_in_order(self):
        self.assertEqual([demo.name for demo in demos.run_all()], demos.ORDER)

    def test_render_has_a_rule(self):
        text = demos.render(demos.run("certify"))
        self.assertIn("certify", text)
        self.assertIn("=" * 20, text)

    def test_an_unknown_demo_is_an_error(self):
        with self.assertRaises(KeyError):
            demos.run("nope")


class ClaimTests(unittest.TestCase):
    def test_certify_reports_six_checks(self):
        demo = demos.run("certify")
        self.assertEqual(demo.body.count("[ok  ]"), 6)
        self.assertIn("6 checks", demo.claims)
        self.assertEqual(demo.claims[0], "True")

    def test_farkas_claims_a_positive_bound(self):
        demo = demos.run("farkas")
        self.assertIn("0 >= ", demo.body)
        self.assertIn("True", demo.claims)

    def test_ray_shows_a_feasible_probe(self):
        self.assertIn("feasible: True", demos.run("ray").body)

    def test_vertices_agrees_everywhere(self):
        demo = demos.run("vertices")
        rows = [line for line in demo.body.splitlines()
                if "random two-variable" in line or "same objective" in line]
        checked = int(rows[0].split()[-1])
        agreed = int(rows[1].split()[-1])
        self.assertGreater(checked, 50)
        self.assertEqual(checked, agreed)
        self.assertEqual(demo.claims, ["True", "True"])

    def test_gap_quotes_the_gap(self):
        self.assertEqual(solve_lp(library.build("cover")).objective, Fraction(3, 2))
        self.assertEqual(solve_mip(library.build("cover")).objective, Fraction(2))
        self.assertIn("1/2", demos.run("gap").body)

    def test_tamper_is_rejected_twice(self):
        demo = demos.run("tamper")
        self.assertIn("accepted: False", demo.body)
        self.assertEqual(demo.body.count("accepted: False"), 2)

    def test_ranges_quotes_three_rows(self):
        demo = demos.run("ranges")
        self.assertEqual(demo.claims, ["True", "True"])
        priced = [line for line in demo.body.splitlines()
                  if line.startswith(("protein", "moisture", "mass"))]
        self.assertEqual(len(priced), 3)
        self.assertIn("[-inf, 170/3]", demo.body)
        self.assertIn("[164/25, 25/2]", demo.body)

    def test_exact_shows_the_binary_gap(self):
        demo = demos.run("exact")
        self.assertIn("equal             False", demo.body)
        self.assertIn("4/5", demo.body)


if __name__ == "__main__":
    unittest.main()
