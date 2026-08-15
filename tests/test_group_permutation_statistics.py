from phase_the_first.group_permutation_statistics import (
    cycle_lengths,
    exponential_permutation,
    primitive_roots,
)


def test_primitive_root_counts_match_euler_totients() -> None:
    assert {prime: len(primitive_roots(prime)) for prime in (13, 37, 257, 263, 577)} == {
        13: 4,
        37: 12,
        257: 128,
        263: 130,
        577: 192,
    }


def test_exponential_permutation_matches_direct_small_example() -> None:
    assert exponential_permutation(5, 2) == (1, 3, 2, 0)


def test_cycle_lengths_partition_every_coordinate() -> None:
    permutation = exponential_permutation(13, 2)
    assert sum(cycle_lengths(permutation)) == len(permutation)
