import math

type Vector = list[float]


def dot_product(a: Vector, b: Vector) -> float:
    """Compute the sum of element-wise products of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def l2_norm(v: Vector) -> float:
    """Compute the Euclidean length of a vector."""
    return math.sqrt(sum(x * x for x in v))


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two non-empty vectors.

    Returns 0.0 if either vector has zero magnitude (all zeros).
    Raises ValueError if vectors are empty or have different lengths.
    """
    # TODO(human): Implement cosine similarity (~6-8 lines).
    # 1. If `a` or `b` is empty, raise ValueError("Vectors must be non-empty").
    # 2. Compute `dot = dot_product(a, b)` first so `zip(..., strict=True)` catches
    #    any length mismatch even when a vector is all zeros.
    # 3. Compute `norm_a = l2_norm(a)` and `norm_b = l2_norm(b)`.
    # 4. If either norm is 0.0, return 0.0 (avoid ZeroDivisionError);
    #    otherwise return `dot / (norm_a * norm_b)`.

    if not a or not b:
        raise ValueError("Vectors must be non-empty")

    dot = dot_product(a, b)

    l2_norm_a = l2_norm(a)
    l2_norm_b = l2_norm(b)

    if (l2_norm_a == 0 or l2_norm_b == 0):
        return 0.0

    return dot / (l2_norm_a * l2_norm_b)
