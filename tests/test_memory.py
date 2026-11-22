import numpy as np
import pytest

from handoff.memory import MemoryBank, split


def test_split_divides_numbers_into_a_low_and_a_high_group():
    assert split([0.2, 0.9, 0.3, 0.92, 0.25]) == pytest.approx(0.6)  # halfway between the groups' nearest members
    # The widest gap is below 0.95, but one far-off number is not a group: the sizes of the two groups count.
    assert split([0.1, 0.12, 0.14, 0.5, 0.52, 0.54, 0.95]) == pytest.approx(0.32)
    assert split([0.7, 0.7]) == split([0.7]) == split([]) == float("inf")  # one group: every number is low


class Kinds:
    """Tasks of one kind are near-copies of each other (similarity 0.98); tasks of different kinds share nothing."""

    def embed(self, texts, instruction=None):
        vectors = np.zeros((len(texts), 8))
        for i, kind in enumerate(texts):
            vectors[i, int(kind)] = 0.98 ** 0.5
            vectors[i, 4 + i % 4] = 0.02 ** 0.5
        return vectors


def test_the_stream_sets_the_cutoff_between_first_tasks_and_repeats():
    kinds = list("0101" "0122" "3210" "3333")
    cutoffs = MemoryBank(Kinds(), kinds, "medical", top_k=1).stream_cutoffs(batch_size=4)
    assert np.isinf(cutoffs[:4]).all()  # nothing came before the first batch: every task is new
    # Second batch: kinds 0 and 1 came before (0.98 or 1.0 similar), kind 2 did not (0.0 or 0.02).
    assert (cutoffs[4:8] == cutoffs[4]).all() and 0.02 < cutoffs[4] < 0.98
    assert (cutoffs[8:] > 0.02).all() and (cutoffs[8:] < 0.98).all()
    # A batch's cut-off only reads the tasks up to its end.
    assert np.array_equal(MemoryBank(Kinds(), kinds[:8], "medical", top_k=1).stream_cutoffs(batch_size=4), cutoffs[:8])
