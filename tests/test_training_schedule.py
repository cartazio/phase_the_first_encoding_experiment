"""Laws for logarithmic experiment checkpoints."""

from __future__ import annotations

import unittest

from phase_the_first.training_schedule import (
    logarithmic_event_steps,
    periodic_event_steps,
)


class LogarithmicEventScheduleLaws(unittest.TestCase):
    def test_three_intermediates_gives_four_positions_per_mature_octave(self) -> None:
        steps = logarithmic_event_steps(32, intermediates_per_doubling=3)
        self.assertEqual(steps, (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 16, 19, 23, 27, 32))

    def test_every_power_of_two_and_terminal_step_are_present(self) -> None:
        steps = logarithmic_event_steps(100_000)
        for power in range(17):
            self.assertIn(2**power, steps)
        self.assertIn(100_000, steps)
        self.assertEqual(tuple(sorted(set(steps))), steps)

    def test_density_is_logarithmic_not_linear(self) -> None:
        schedule = logarithmic_event_steps(1_000_000)
        self.assertLess(len(schedule), 100)
        self.assertGreater(len(schedule), 60)

    def test_one_through_three_intermediates_are_supported(self) -> None:
        sizes = [
            len(logarithmic_event_steps(4096, intermediates))
            for intermediates in (1, 2, 3)
        ]
        self.assertLess(sizes[0], sizes[1])
        self.assertLess(sizes[1], sizes[2])

    def test_invalid_requests_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "final step"):
            logarithmic_event_steps(0)
        for intermediates in (0, 4):
            with self.assertRaisesRegex(ValueError, "intermediates"):
                logarithmic_event_steps(10, intermediates)


class PeriodicEventScheduleLaws(unittest.TestCase):
    def test_multiples_and_terminal_are_retained(self) -> None:
        self.assertEqual(
            periodic_event_steps(3_500, 1_000),
            (1_000, 2_000, 3_000, 3_500),
        )

    def test_short_smoke_still_scores_its_terminal_state(self) -> None:
        self.assertEqual(periodic_event_steps(100, 1_000), (100,))

    def test_invalid_requests_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "final step"):
            periodic_event_steps(0, 1_000)
        with self.assertRaisesRegex(ValueError, "interval"):
            periodic_event_steps(1_000, 0)


if __name__ == "__main__":
    unittest.main()
