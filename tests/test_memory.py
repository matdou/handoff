import asyncio

import numpy as np

from handoff.memory import MemoryBank


class StubEmbedder:
    def __init__(self, vectors):
        self.vectors = np.array(vectors, dtype=float)

    def embed(self, texts, instruction=None):
        return self.vectors


def test_memory_bank_retrieves_most_similar_earlier_tasks():
    bank = MemoryBank(StubEmbedder([[1, 0], [0, 1], [1, 0], [0.6, 0.8], [1, 0]]), ["task"] * 5, "mathematics", top_k=2)
    bank.add(0, ["a"])
    bank.add(1, ["b"])
    bank.add(2, ["c"])
    bank.add(3, [])  # nothing learned, so never retrieved
    assert asyncio.run(bank.retrieve(4)) == [0, 2]  # a tie goes to the earlier task
    assert asyncio.run(bank.retrieve(3)) == [1, 0]
    assert asyncio.run(bank.retrieve(2)) == [0, 1]
    assert asyncio.run(bank.retrieve(0)) == []


def test_memory_bank_waits_for_the_earlier_tasks_it_would_retrieve_from():
    """Tasks run at once. A task waits for a more similar earlier task that is still running, whose items it would
    read, and not for a less similar one: it retrieves what running one task at a time would."""
    async def scenario(items_of_1):
        bank = MemoryBank(StubEmbedder([[1, 0], [0.6, 0.8], [0, 1], [0.8, 0.6]]), ["task"] * 4, "mathematics", top_k=1)
        bank.add(0, ["a"])
        waiting = asyncio.ensure_future(bank.retrieve(3))  # task 1 is its most similar earlier task: still running
        await asyncio.sleep(0)
        assert not waiting.done()
        bank.add(1, items_of_1)
        return await waiting  # task 2 never finished: it is the least similar, so nothing waits for it

    assert asyncio.run(scenario(["b"])) == [1]
    assert asyncio.run(scenario([])) == [0]  # task 1 left nothing: the next most similar task that did
