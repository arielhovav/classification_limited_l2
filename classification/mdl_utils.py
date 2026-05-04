import numpy as np
from fractions import Fraction


def prefix_free_bits(n):
    """
    Calculates the encoding length E(n) based on Li & Vitányi (2008).
    Used to penalize complex integers (large numerators/denominators).
    """
    n = abs(int(n))
    if n == 0:
        return 2  # '0' separator + one bit
    binary_n = bin(n)[2:]
    log_n = len(binary_n)
    # Unary encoding of the length + separator + binary representation
    return log_n + 1 + log_n


def get_mdl_weight_bits(w):
    """
    Encodes a weight as a signed fraction +/- (n/d).
    Returns the total bit length of the sign, numerator, and denominator.
    """
    if abs(w) < 1e-6:
        return 1  # Minimal representation for zero

    # Convert float to the simplest fraction with max denominator of 100
    f = Fraction(float(w)).limit_denominator(100)

    sign_bit = 1
    num_bits = prefix_free_bits(f.numerator)
    den_bits = prefix_free_bits(f.denominator)

    return sign_bit + num_bits + den_bits