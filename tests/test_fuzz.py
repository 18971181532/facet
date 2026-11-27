import random
import unittest

from facet import fuzz
from facet.mip import solve_mip
from facet.solve import solve_lp
from facet.verify import verify


class GeneratorTests(unittest.TestCase):
    def test_a_linear_model_is_well_formed(self):
        rng = random.Random(1)
        for _ in range(100):
            model = fuzz.random_model(rng, 3, 3)
            self.assertEqual(model.check(), [])
            self.assertEqual(len(model.variables), 3)
            self.assertEqual(len(model.rows), 3)
            self.assertFalse(model.is_integer_program)

    def test_an_integer_model_is_bounded(self):
        rng = random.Random(2)
        for _ in range(100):
            model = fuzz.random_integer_model(rng, 3, 2)
            self.assertEqual(model.check(), [])
            for var in model.variables.values():
                self.assertIsNotNone(var.upper)
                self.assertTrue(var.integer)

    def test_the_same_seed_gives_the_same_program(self):
        left = [vars(fuzz.random_model(random.Random(5), 3, 3)) for _ in range(3)]
        right = [vars(fuzz.random_model(random.Random(5), 3, 3)) for _ in range(3)]
        self.assertEqual([model["rows"] for model in left], [model["rows"] for model in right])

    def test_build_follows_the_flag(self):
        rng = random.Random(3)
        self.assertTrue(fuzz.build(rng, True).is_integer_program)
        self.assertFalse(fuzz.build(rng, False).is_integer_program)


class CertificateTests(unittest.TestCase):
    def test_every_random_certificate_checks(self):
        rng = random.Random(11)
        checked = 0
        for _ in range(200):
            model = fuzz.random_model(rng, 3, 3)
            outcome = solve_lp(model)
            if outcome.document is None:
                continue
            checked += 1
            verdict = verify(outcome.document)
            self.assertTrue(verdict.ok, verdict.report())
        self.assertGreater(checked, 100)

    def test_a_few_random_integer_certificates_check(self):
        rng = random.Random(12)
        checked = 0
        for _ in range(40):
            model = fuzz.random_integer_model(rng, 2, 2)
            outcome = solve_mip(model)
            if outcome.document is None:
                continue
            checked += 1
            verdict = verify(outcome.document)
            self.assertTrue(verdict.ok, verdict.report())
        self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
