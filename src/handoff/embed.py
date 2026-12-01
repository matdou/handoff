"""Embed every task of a benchmark once, for every run to read instead of loading the embedder (llm.SavedEmbedder):
each task's text plain, as a stored task is embedded, and with ReasoningBank's query instruction, as an arriving task
is. Run it in a GPU job before the runs; it writes $HANDOFF_EMBEDDINGS/<benchmark>_<embedder>.npz.

Usage: python -m handoff.embed --benchmark ddxplus --embedder embedder_qwen
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from handoff.bench import BENCHMARKS
from handoff.config import ModelConfig, load
from handoff.llm import Embedder
from handoff.memory import INSTRUCTION


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", required=True)
    p.add_argument("--embedder", required=True, help="a configs/models/ entry, e.g. embedder_qwen")
    args = p.parse_args()
    bench = BENCHMARKS[args.benchmark]
    model = load(ModelConfig, "models", args.embedder)
    texts = sorted({task.prompt for task in bench.load()})
    instruction = INSTRUCTION.format(domain=bench.DOMAIN)
    start = time.time()
    embedder = Embedder(model)
    keys, queries = embedder.embed(texts), embedder.embed(texts, instruction)
    out = Path(os.environ["HANDOFF_EMBEDDINGS"]) / f"{args.benchmark}_{args.embedder}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, texts=np.array(texts), keys=keys, queries=queries, instruction=instruction,
             model_id=model.model_id, revision=str(model.revision))
    print(f"{out}: {len(texts)} texts, {keys.shape[1]} dimensions, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
