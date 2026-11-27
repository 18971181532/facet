"""Exact numbers, and the two ways this project writes them down.

Every quantity in a linear program -- a coefficient, a bound, a shadow price,
an objective value -- is a rational number.  Not a float that happens to be
close to one.  ``fractions.Fraction`` is the only numeric type that crosses a
module boundary here, and a quick way to check that claim is:

    grep -rn "float(" facet/          # nothing
    grep -rn "1e-" facet/             # nothing

The reason is not purity for its own sake.  A simplex tableau is a sequence of
exact row operations; rounding in the middle of that sequence can turn an
infeasible basis into a "feasible" one, and the usual remedy is a tolerance
constant that is wrong on some problem.  There is no tolerance constant here
because there is nothing to tolerate.
"""

from __future__ import annotations

import decimal
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence, Tuple

Rat = Fraction

ZERO = Fraction(0)
ONE = Fraction(1)

#: Decimal places used by :func:`approximate` when a fraction does not
#: terminate.  Only ever used for display; nothing is compared this way.
DISPLAY_PLACES = 6


def parse(text: object) -> Fraction:
    """Read a rational from text, accepting the forms this project emits.

    ``"7"``, ``"-7"``, ``"7/3"``, ``"0.125"``, ``"1e-3"`` and an existing
    ``Fraction`` all work.  Anything else raises ``ValueError`` rather than
    silently becoming a float: a certificate is not the place to guess.
    """
    if isinstance(text, Fraction):
        return text
    if isinstance(text, int):
        return Fraction(text)
    if isinstance(text, float):
        raise TypeError("refusing to read a float; pass a decimal string instead")
    if not isinstance(text, str):
        raise TypeError(f"cannot read a rational from {type(text).__name__}")
    body = text.strip().replace("_", "")
    if not body:
        raise ValueError("empty number")
    if "/" in body:
        numerator, _, denominator = body.partition("/")
        try:
            bottom = int(denominator)
        except ValueError:
            raise ValueError(f"not a rational: {text!r}") from None
        if bottom == 0:
            raise ZeroDivisionError(f"zero denominator in {text!r}")
        try:
            return Fraction(int(numerator), bottom)
        except ValueError:
            raise ValueError(f"not a rational: {text!r}") from None
    if "." in body or "e" in body or "E" in body:
        try:
            return Fraction(decimal.Decimal(body))
        except decimal.InvalidOperation:
            raise ValueError(f"not a decimal number: {text!r}") from None
    try:
        return Fraction(int(body))
    except ValueError:
        raise ValueError(f"not a number: {text!r}") from None


def show(value: Fraction) -> str:
    """The canonical text form: ``"7"`` or ``"-7/3"``.

    Always a round-trip through :func:`parse`, always exact.  Certificate
    files use this form, so a reader can check a number by hand.
    """
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def approximate(value: Fraction, places: int = DISPLAY_PLACES) -> str:
    """A decimal reading, for prose and tables.  Marked as approximate.

    If the fraction terminates within ``places`` the text is exact and has no
    ellipsis; otherwise it is truncated and ends in ``...``.
    """
    exact = terminates(value)
    if exact:
        digits = exact_decimal(value)
        if digits is not None and len(fractional_part(digits)) <= places:
            return digits
    scaled = value * (10 ** places)
    truncated = scaled.numerator // scaled.denominator
    sign = "-" if truncated < 0 and value != 0 else ""
    digits = str(abs(truncated)).rjust(places + 1, "0")
    whole, frac = digits[:-places], digits[-places:]
    frac = frac.rstrip("0") or "0"
    return f"{sign}{whole}.{frac}..."


def fractional_part(text: str) -> str:
    _, _, frac = text.partition(".")
    return frac


def terminates(value: Fraction) -> bool:
    """True when the fraction has a finite decimal expansion."""
    bottom = value.denominator
    for prime in (2, 5):
        while bottom % prime == 0:
            bottom //= prime
    return bottom == 1


def exact_decimal(value: Fraction) -> Optional[str]:
    """The exact decimal text, or ``None`` when the expansion is infinite."""
    if not terminates(value):
        return None
    bottom = value.denominator
    twos = fives = 0
    while bottom % 2 == 0:
        bottom //= 2
        twos += 1
    while bottom % 5 == 0:
        bottom //= 5
        fives += 1
    places = max(twos, fives)
    scaled = value.numerator * (10 ** places) // value.denominator
    sign = "-" if scaled < 0 else ""
    digits = str(abs(scaled)).rjust(places + 1, "0")
    whole, frac = digits[:-places], digits[-places:]
    frac = frac.rstrip("0")
    return f"{sign}{whole}" + (f".{frac}" if frac else "")


def sign(value: Fraction) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def is_integer(value: Fraction) -> bool:
    return value.denominator == 1


def lcm(values: Iterable[int]) -> int:
    from math import gcd

    result = 1
    for value in values:
        result = result * value // gcd(result, value)
    return result


def dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    total = ZERO
    for a, b in zip(left, right):
        total += a * b
    return total


def sparse_dot(coefficients: Iterable[Tuple[int, Fraction]],
               vector: Sequence[Fraction]) -> Fraction:
    total = ZERO
    for index, weight in coefficients:
        total += weight * vector[index]
    return total


def combobulate(items: Iterable[Tuple[int, Fraction]]) -> List[Tuple[int, Fraction]]:
    """Merge repeated indices in a sparse vector and drop exact zeros."""
    merged = {}
    for index, value in items:
        if value:
            merged[index] = merged.get(index, ZERO) + value
    return [(index, value) for index, value in sorted(merged.items()) if value]


__all__ = [
    "Rat", "ZERO", "ONE", "parse", "show", "approximate", "terminates",
    "exact_decimal", "sign", "is_integer", "lcm", "dot", "sparse_dot",
    "combobulate", "DISPLAY_PLACES",
]
