"""ReasoningBank's memory: items learned from past tasks, retrieved by how similar those tasks are to the current one."""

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
        self.keys = embedder.embed(texts)
        self.queries = embedder.embed(texts, INSTRUCTION.format(domain=domain))
        self.top_k = top_k
        self.items: dict[int, list[str]] = {}  # stream position -> memory items learned from that task

    def add(self, idx: int, items: list[str]):
        if items:
            self.items[idx] = items

    def retrieve(self, idx: int, before: int) -> list[int]:
        """Stream positions of the top_k past tasks most similar to task idx, among those before `before`."""
        past = np.array(sorted(i for i in self.items if i < before), dtype=int)
        if not past.size:
            return []
        scores = self.keys[past] @ self.queries[idx]
        return past[np.argsort(-scores, kind="stable")[:self.top_k]].tolist()
