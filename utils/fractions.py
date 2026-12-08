"""Exact rational arithmetic helpers built on Python's fractions.Fraction."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
from typing import Union

NumberLike = Union[int, float, str, Fraction, Decimal]


def to_fraction(value: NumberLike) -> Fraction:
    """Convert a numeric value or string to an exact Fraction without binary float artifacts."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, Decimal):
        return Fraction(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Cannot convert empty string to Fraction.")
        return Fraction(cleaned)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Cannot convert non-finite float {value!r} to Fraction.")
        return Fraction(str(value))
    raise TypeError(f"Unsupported type for Fraction conversion: {type(value).__name__}")


def format_fraction(value: Fraction) -> str:
    """Format a Fraction cleanly as 'a' or 'a/b'."""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def format_fraction_latex(value: Fraction) -> str:
    """Format a Fraction as LaTeX."""
    if value.denominator == 1:
        return str(value.numerator)
    if value.numerator < 0:
        return rf"-\frac{{{-value.numerator}}}{{{value.denominator}}}"
    return rf"\frac{{{value.numerator}}}{{{value.denominator}}}"


def floor_fraction(value: Fraction) -> int:
    """Return the exact mathematical floor of a Fraction."""
    return math.floor(value)


def fractional_part(value: Fraction) -> Fraction:
    """Return the exact fractional part f = value - floor(value), strictly in [0, 1)."""
    return value - Fraction(math.floor(value), 1)


def is_integer_fraction(value: Fraction) -> bool:
    """Return True iff the Fraction represents an exact integer."""
    return value.denominator == 1
