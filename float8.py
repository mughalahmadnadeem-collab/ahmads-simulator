"""8-bit Brookshear floating-point arithmetic using bit operations.

Format (8 bits):
- Bit 7: sign (0 = non-negative, 1 = negative)
- Bits 6..4: 3-bit excess-4 exponent (bias = 4, exponent range -4..+3)
- Bits 3..0: 4-bit mantissa (radix point immediately to the left of the mantissa: 0.mmmm)
- Zero is represented as 00000000 (0x00)
"""

from __future__ import annotations

EXP_BIAS = 4
MIN_EXP = -4
MAX_EXP = 3


class FloatOverflowError(Exception):
    """Raised when an 8-bit floating-point result requires exponent > 3."""


def float8_to_float(byte: int) -> float:
    """Decode an 8-bit Brookshear floating-point byte into a Python float."""
    b = byte & 0xFF
    mant = b & 0x0F
    if mant == 0:
        return 0.0

    sign = -1.0 if (b & 0x80) else 1.0
    exp = ((b >> 4) & 0x07) - EXP_BIAS
    return sign * (mant / 16.0) * (2.0**exp)


def float8_add(a: int, b: int) -> int:
    """Add two 8-bit Brookshear floats using bit operations.

    Normalizes and truncates (never rounds).
    - Zero is returned as 0x00.
    - Raises FloatOverflowError if normalized exponent > 3.
    - Returns 0x00 if normalized exponent < -4 (underflow).
    """
    a_byte = a & 0xFF
    b_byte = b & 0xFF

    s1 = (a_byte >> 7) & 0x01
    e1_bits = (a_byte >> 4) & 0x07
    m1 = a_byte & 0x0F

    s2 = (b_byte >> 7) & 0x01
    e2_bits = (b_byte >> 4) & 0x07
    m2 = b_byte & 0x0F

    # Align both 4-bit mantissas to the minimum representable exponent (-4)
    # so no bits are lost prior to sign-magnitude addition/subtraction.
    mag1 = m1 << e1_bits
    mag2 = m2 << e2_bits

    val1 = -mag1 if s1 else mag1
    val2 = -mag2 if s2 else mag2
    total = val1 + val2

    if total == 0:
        return 0x00

    sign = 1 if total < 0 else 0
    mag = -total if sign else total
    exp = MIN_EXP

    # Normalize: shift right (truncating low bits) until mag fits in 4 bits (<= 15)
    while mag >> 4:
        mag >>= 1
        exp += 1

    # Normalize: shift left until MSB of 4-bit mantissa (bit 3) is 1
    while (mag & 0x08) == 0:
        mag <<= 1
        exp -= 1

    if exp > MAX_EXP:
        raise FloatOverflowError("FLOAT OVERFLOW")

    if exp < MIN_EXP:
        return 0x00

    exp_bits = (exp + EXP_BIAS) & 0x07
    return (sign << 7) | (exp_bits << 4) | (mag & 0x0F)

