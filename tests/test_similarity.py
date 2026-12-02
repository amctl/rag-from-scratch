import pytest

from simple_rag.similarity import cosine_similarity, dot_product, l2_norm


def test_dot_product_and_l2_norm() -> None:
    assert dot_product([1.0, 2.0, 3.0], [4.0, -5.0, 6.0]) == pytest.approx(12.0)
    assert l2_norm([3.0, 4.0]) == pytest.approx(5.0)


def test_cosine_similarity_same_and_scaled_direction() -> None:
    assert cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 2.0], [3.0, 6.0]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_and_opposite() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, -2.0], [-1.0, 2.0]) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector_returns_zero() -> None:
    assert cosine_similarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 2.0], [0.0, 0.0]) == pytest.approx(0.0)


def test_cosine_similarity_empty_or_mismatched_raises_value_error() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([], [])
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        cosine_similarity([0.0, 0.0], [1.0, 2.0, 3.0])
