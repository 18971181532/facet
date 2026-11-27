import unittest
from fractions import Fraction

from facet import rational


class ParseTests(unittest.TestCase):
    def test_integers(self):
        self.assertEqual(rational.parse("7"), Fraction(7))
        self.assertEqual(rational.parse("-7"), Fraction(-7))
        self.assertEqual(rational.parse("0"), Fraction(0))

    def test_fractions(self):
        self.assertEqual(rational.parse("7/3"), Fraction(7, 3))
        self.assertEqual(rational.parse("-7/3"), Fraction(-7, 3))

    def test_decimals_are_exact(self):
        self.assertEqual(rational.parse("0.1"), Fraction(1, 10))
        self.assertEqual(rational.parse("2.5"), Fraction(5, 2))
        self.assertEqual(rational.parse("1e-3"), Fraction(1, 1000))
        self.assertEqual(rational.parse("-2.25e2"), Fraction(-225))

    def test_it_refuses_floats(self):
        with self.assertRaises(TypeError):
            rational.parse(0.1)

    def test_zero_denominator(self):
        with self.assertRaises(ZeroDivisionError):
            rational.parse("1/0")

    def test_rubbish(self):
        for text in ("", "abc", "1/2/3", "3..5"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    rational.parse(text)

    def test_underscores_and_spaces(self):
        self.assertEqual(rational.parse(" 1_000 "), Fraction(1000))


class ShowTests(unittest.TestCase):
    def test_round_trip(self):
        for value in (Fraction(0), Fraction(-7), Fraction(22, 7), Fraction(1, 3)):
            self.assertEqual(rational.parse(rational.show(value)), value)

    def test_integers_have_no_slash(self):
        self.assertEqual(rational.show(Fraction(6)), "6")
        self.assertEqual(rational.show(Fraction(6, 3)), "2")

    def test_negative_sign_goes_first(self):
        self.assertEqual(rational.show(Fraction(-2, 5)), "-2/5")

    def test_approximate_marks_a_truncation(self):
        self.assertTrue(rational.approximate(Fraction(1, 3)).endswith("..."))
        self.assertEqual(rational.approximate(Fraction(1, 8)), "0.125")

    def test_terminating(self):
        self.assertTrue(rational.terminates(Fraction(1, 8)))
        self.assertFalse(rational.terminates(Fraction(1, 3)))
        self.assertTrue(rational.terminates(Fraction(7)))

    def test_exact_decimal(self):
        self.assertEqual(rational.exact_decimal(Fraction(-3, 4)), "-0.75")
        self.assertIsNone(rational.exact_decimal(Fraction(1, 3)))

    def test_display_places(self):
        self.assertEqual(rational.approximate(Fraction(123, 100), 1).startswith("1.2"), True)


class SmallHelperTests(unittest.TestCase):
    def test_sign(self):
        self.assertEqual([rational.sign(Fraction(v)) for v in (-2, 0, 3)], [-1, 0, 1])

    def test_is_integer(self):
        self.assertTrue(rational.is_integer(Fraction(4, 2)))
        self.assertFalse(rational.is_integer(Fraction(4, 3)))

    def test_lcm(self):
        self.assertEqual(rational.lcm([4, 6, 10]), 60)

    def test_dot(self):
        self.assertEqual(rational.dot([Fraction(1), Fraction(2)], [Fraction(3), Fraction(4)]), 11)

    def test_combobulate_merges_and_drops_zeros(self):
        merged = rational.combobulate([(1, Fraction(2)), (1, Fraction(3)), (0, Fraction(0))])
        self.assertEqual(merged, [(1, Fraction(5))])

    def test_sparse_dot(self):
        self.assertEqual(rational.sparse_dot([(0, Fraction(2))], [Fraction(3), Fraction(4)]), 6)


if __name__ == "__main__":
    unittest.main()
