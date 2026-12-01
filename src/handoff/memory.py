"""ReasoningBank's memory: items learned from past tasks, retrieved by how similar those tasks are to the current one."""

import asyncio

import numpy as np

from handoff.llm import Embedder

# ReasoningBank's instruction for embedding the current task; past tasks are embedded as they are.
INSTRUCTION = (
    "Given the prior {domain} queries, your task is to analyze a current query's intent "
    "and select relevant prior queries that could help resolve it."
)


class MemoryBank:
    def __init__(self, embedder: Embedder, texts: list[str], domain: str, top_k: int):
        """texts[i] is the task at stream position i. Embedding them all up front retrieves exactly what
        embedding each task on arrival would, since an embedding depends only on its own text."""
        keys = embedder.embed(texts)
        queries = embedder.embed(texts, INSTRUCTION.format(domain=domain))
        self.similarities = queries @ keys.T  # [i, j]: how similar past task j is to task i, the score retrieve ranks by
        self.top_k = top_k
        self.items: dict[int, list[str]] = {}  # stream position -> memory items learned from that task
        self.settled = [asyncio.Event() for _ in texts]  # set once it is known what the task leaves in the memory

    def add(self, idx: int, items: list[str]):
        """Task idx leaves these memory items, or none (an empty list). Tasks that wait for it go on."""
        if items:
            self.items[idx] = items
        self.settled[idx].set()

    def similarity(self, idx: int, source: int) -> float:
        """How similar past task `source` is to task idx: the score retrieve ranks by."""
        return float(self.similarities[idx, source])

    async def retrieve(self, idx: int) -> list[int]:
        """Stream positions of the top_k earlier tasks most similar to task idx, among those that left memory items.
        Tasks run at once, so an earlier task may not be done yet. This waits for each earlier task, most similar
        first, until it is known what it leaves (see add), and stops at the top_k-th that left items: the result is
        what running the stream one task at a time would retrieve."""
        found = []
        for source in np.argsort(-self.similarities[idx, :idx], kind="stable").tolist():
            await self.settled[source].wait()
            if source in self.items:
                found.append(source)
                if len(found) == self.top_k:
                    break
        return found
