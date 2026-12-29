"""Worker functions for Question 7: finding primes by trial division.

They live in a module, not in the notebook, because ProcessPoolExecutor on Windows
uses the "spawn" start method: each worker process is a fresh Python interpreter
that must import, by module and name, the function it is asked to run.
"""
from math import isqrt


def is_prime(n: int) -> bool:
    """Return True if n is prime, by trial division by 2 and odd d <= sqrt(n).

    Deterministic and exact. A prime costs about sqrt(n)/2 divisions;
    a composite stops at its smallest prime factor.
    """
    if n < 2:
        return False
    if n < 4:                    # 2 and 3
        return True
    if n % 2 == 0:
        return False
    for d in range(3, isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True


def primes_in_range(start: int, stop: int) -> list[int]:
    """Return the primes p with start <= p < stop, in increasing order."""
    return [n for n in range(start, stop) if is_prime(n)]


def count_primes_in_range(start: int, stop: int) -> int:
    """Return the number of primes p with start <= p < stop.

    Same work as primes_in_range, but a worker process sends back one integer
    instead of a list, which reduces inter-process communication.
    """
    return sum(1 for n in range(start, stop) if is_prime(n))
