"""ReasoningBank's memory: items learned from past tasks, retrieved by how similar those tasks are to the current one."""

import numpy as np

from handoff.llm import Embedder

# ReasoningBank's instruction for embedding the current task; past tasks are embedded as they are.
INSTRUCTION = (
    "Given the prior {domain} queries, your task is to analyze a current query's intent "
    "and select relevant prior queries that could help resolve it."
)


def split(values) -> float:
    """The point that best divides numbers into a low and a high group: the one that leaves the most variance between
    the two groups (Otsu's method), so there is nothing to set. Infinite when no point divides them (fewer than two
    different numbers): every number then counts as low."""
    v = np.sort(np.asarray(values, dtype=float))
    if len(v) < 2 or v[0] == v[-1]:
        return float("inf")
    low_count = np.arange(1, len(v))
    low_sum = np.cumsum(v)[:-1]
    low, high = low_sum / low_count, (v.sum() - low_sum) / (len(v) - low_count)
    best = int(np.argmax(low_count * (len(v) - low_count) * (high - low) ** 2))
    return float((v[best] + v[best + 1]) / 2)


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

    def similarity(self, idx: int, source: int) -> float:
        """How similar past task `source` is to task idx: the score retrieve ranks by."""
        return float(self.keys[source] @ self.queries[idx])

    def stream_cutoffs(self, batch_size: int) -> np.ndarray:
        """For each task, the similarity under which it counts as new: a cut-off the stream sets itself.
        A task's similarity to the most similar task of the batches before its own (stored or not) is high when a
        task of its kind came before, and low when it is the first of its kind. A batch's cut-off is the point that
        best divides those similarities, over every task up to the end of that batch, into the two groups (see
        split). It only reads the tasks, so a run that resumes gets the same cut-offs. The first batch has no
        earlier task: its cut-off is infinite, every task is new."""
        nearest = np.full(len(self.keys), np.nan)
        cutoffs = np.full(len(self.keys), np.inf)
        for start in range(batch_size, len(self.keys), batch_size):
            batch = slice(start, start + batch_size)
            nearest[batch] = (self.queries[batch] @ self.keys[:start].T).max(axis=1)
            cutoffs[batch] = split(nearest[batch_size:start + batch_size])
        return cutoffs

    def retrieve(self, idx: int, before: int) -> list[int]:
        """Stream positions of the top_k past tasks most similar to task idx, among those before `before`."""
        past = np.array(sorted(i for i in self.items if i < before), dtype=int)
        if not past.size:
            return []
        scores = self.keys[past] @ self.queries[idx]
        return past[np.argsort(-scores, kind="stable")[:self.top_k]].tolist()
