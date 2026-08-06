"""Laws for packed, source-aware corpus sampling."""

from __future__ import annotations

import unittest

import torch

from phase_the_first.corpus_sampling import (
    DocumentRunSampler,
    DocumentSampler,
    Segment,
    pack_corpus,
)


class PackedCorpusSamplerLaws(unittest.TestCase):
    def test_samplers_share_one_packed_allocation_and_preserve_offsets(self) -> None:
        first = bytes(range(40))
        second = bytes(range(100, 150))
        corpus_bytes = first + second
        packed = pack_corpus(corpus_bytes, torch.device("cpu"))
        segments = [Segment(0, 40, 0, 0), Segment(40, 90, 1, 0)]
        left = DocumentSampler(
            packed, segments, "left", 8, torch.device("cpu"), seed=71
        )
        right = DocumentSampler(
            packed, segments, "right", 8, torch.device("cpu"), seed=72
        )
        self.assertEqual(left.corpus.data_ptr(), right.corpus.data_ptr())

        x, y, position, document = left.sample(32)
        torch.testing.assert_close(x[:, 1:], y[:, :-1])
        for row in range(x.shape[0]):
            document_index = int(document[row])
            corpus_start = segments[document_index].start
            expected = packed.values[
                corpus_start + position[row, 0] : corpus_start + position[row, 0] + 8
            ].long()
            torch.testing.assert_close(x[row], expected)

    def test_document_runs_are_consecutive_and_exactly_resumable(self) -> None:
        corpus_bytes = bytes(range(100)) + bytes(range(100, 200))
        packed = pack_corpus(corpus_bytes, torch.device("cpu"))
        segments = [Segment(0, 100, 0, 0), Segment(100, 200, 1, 0)]
        sampler = DocumentRunSampler(
            packed, segments, "runs", 8, torch.device("cpu"), seed=91
        )
        first = sampler.sample(2)
        second = sampler.sample(2)
        torch.testing.assert_close(second[2][:, 0], first[2][:, 0] + 8)
        torch.testing.assert_close(second[3], first[3])

        saved = sampler.state_dict()
        expected = sampler.sample(2)
        sampler.load_state_dict(saved)
        replayed = sampler.sample(2)
        for expected_tensor, replayed_tensor in zip(expected, replayed, strict=True):
            torch.testing.assert_close(replayed_tensor, expected_tensor)


if __name__ == "__main__":
    unittest.main()
