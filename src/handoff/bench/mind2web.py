"""Mind2Web (Deng et al., NeurIPS 2023): follow a web task on a real website, one action (click, type, select) per step.

Offline, step-level evaluation as in MindAct and the memory papers that use Mind2Web (Synapse, AWM, ReasoningBank):
- Each step's page is the snapshot from the human demonstration, and the previous actions are the demonstration's
  (the last 5, as in MindAct), so a wrong step does not change later ones.
- The page is shown as the snapshot's cleaned HTML pruned to the top-k elements of MindAct's candidate ranker
  (`top_k` in the config, 5 as in AWM), with their ids. The model replies `CLICK [id]`, `TYPE [id] [value]` or
  `SELECT [id] [value]`. Every step is asked, even when the target element is not among the candidates (MindAct
  scores such a step 0 without asking; asking anyway keeps the judge and extractor from learning which steps those are).
- Metrics are MindAct's: a step's element is right if the chosen id is a target element ranked in the top k, its
  action F1 is the token F1 of "OP value" with the target's (value ignored for CLICK), and the step succeeds when
  both are fully right. A task is `correct` only if every step succeeds (Mind2Web's task success rate, SR).
  `extracted` keeps the per-step metrics; `summary` prints their macro averages (per task, then over tasks).

The three test splits are separate benchmarks: mind2web_task (cross-task, 252 tasks), mind2web_website
(cross-website, 177) and mind2web_domain (cross-domain, 912), as in ReasoningBank. The data is the official test set
(a zip with the password published in the Mind2Web README) and the candidate ranker's scores, both from
osunlp/Mind2Web on HF. The first load preprocesses a split into a small JSON cache next to the download (a few
minutes and a few GB of memory, so do it in a job: `python -m handoff.bench.mind2web`). $HANDOFF_MIND2WEB_CACHE, if
set, is where both go instead of the HF cache.
"""

import json
import os
import pickle
import re
import sys
import zipfile
from functools import cache
from pathlib import Path

import openai
from huggingface_hub import hf_hub_download
from lxml import etree

from handoff.bench.base import GradeResult, Task, with_memories
from handoff.bench.dom import get_tree_repr, prune_tree
from handoff.config import BenchmarkConfig, load as load_config
from handoff.llm import LLM

DOMAIN = "web navigation"
PASSWORD = b"mind2web"  # of the test-set zip, published in github.com/OSU-NLP-Group/Mind2Web's README
PREVIOUS_K = 5  # previous actions shown, as in MindAct
CACHE_VERSION = 1  # bump when the preprocessing changes, so old caches are rebuilt

# AWM's system prompt for Mind2Web (github.com/zorazrw/agent-workflow-memory).
SYSTEM = (
    "You are a large language model trained to navigate the web. Output the next action and wait for the next "
    "observation. Here is the action space:\n"
    "1. `CLICK [id]`: Click on an HTML element with its id.\n"
    "2. `TYPE [id] [value]`: Type a string into the element with the id.\n"
    "3. `SELECT [id] [value]`: Select a value for an HTML element by its id."
)
INSTRUCTION = (
    "What should be the next action? Choose one element of the webpage above by its id. "
    "End your reply with the action on its own line, as `CLICK [id]`, `TYPE [id] [value]` or `SELECT [id] [value]`."
)
# An action: the operation, the element id and, for TYPE and SELECT, the value. Models don't always keep the brackets
# (Gemma replies "CLICK 143"), so the id may be bare digits and the value the rest of the line. A bracketed value runs
# to the last "]" on its line, since a few values hold one (e.g. "]AMC").
ACTION = re.compile(
    r"\b(CLICK|TYPE|SELECT)\b[ \t:]*"
    r"(?:\[\s*(?:id\s*=\s*)?([^\]\s]+)\s*\]|(?:id\s*=\s*)?(\d+)\b)"
    r"(?:[ \t]*\[(.*)\]|[ \t]+(\S[^\n]*))?",
    re.IGNORECASE,
)


class _NoClasses(pickle.Unpickler):
    """The ranker's scores are plain dicts, strings, ints and floats: refusing every class keeps a tampered file
    from running code when it is loaded."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"unexpected class {module}.{name} in the Mind2Web scores")


def config(name: str) -> BenchmarkConfig:
    return load_config(BenchmarkConfig, "benchmarks", name)


def download(cfg: BenchmarkConfig, filename: str) -> Path:
    """The file from the HF cache, or from $HANDOFF_MIND2WEB_CACHE when set (e.g. a folder in your home when the HF
    cache is a teammate's read-only one, see docs/SHARING_MODELS.md). Offline (HF_HUB_OFFLINE=1) once downloaded."""
    cache_dir = os.environ.get("HANDOFF_MIND2WEB_CACHE") or None
    return Path(hf_hub_download(cfg.dataset, filename, repo_type="dataset", revision=cfg.revision, cache_dir=cache_dir))


def read_split(zip_path: Path, split: str):
    """The split's tasks, file by file (each file is up to ~800 MB of JSON, mostly raw HTML)."""
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.startswith(f"{split}/") and n.endswith(".json")]
        for name in sorted(names, key=lambda n: int(n.rsplit("_", 1)[-1].removesuffix(".json"))):
            with z.open(name, pwd=PASSWORD) as f:
                yield from json.load(f)


def preprocess(task: dict, ranks: dict, top_k: int) -> dict:
    """What a run needs from a task: for each step, the pruned page, the target ids among its top-k candidates and the
    target operation. `ranks` maps "<annotation_id>_<action_uid>" to each candidate's rank (0: best)."""
    steps = []
    for action in task["actions"]:
        rank = ranks.get(f"{task['annotation_id']}_{action['action_uid']}", {})
        shown = lambda candidates: [c["backend_node_id"] for c in candidates if rank.get(c["backend_node_id"], top_k) < top_k]
        targets = shown(action["pos_candidates"])
        candidates = targets + shown(action["neg_candidates"])
        page = get_tree_repr(prune_tree(etree.fromstring(action["cleaned_html"]), candidates))
        operation = action["operation"]
        steps.append({"page": page, "targets": targets, "op": operation["op"], "value": operation["value"]})
    keys = ("annotation_id", "website", "domain", "subdomain", "confirmed_task", "action_reprs")
    return {**{k: task[k] for k in keys}, "steps": steps}


@cache
def records(name: str) -> list[dict]:
    """The preprocessed tasks of a split, built on first use and cached next to the downloaded zip."""
    cfg = config(name)
    zip_path = download(cfg, "test.zip")
    path = zip_path.parent / f"{cfg.split}_top{cfg.top_k}_v{CACHE_VERSION}.json"
    if not path.exists():
        print(f"{name}: preprocessing the {cfg.split} split into {path} (once, a few minutes)")
        with download(cfg, "scores_all_data.pkl").open("rb") as f:
            ranks = _NoClasses(f).load()["ranks"]
        tasks = [preprocess(task, ranks, cfg.top_k) for task in read_split(zip_path, cfg.split)]
        tmp = path.with_suffix(f".{os.getpid()}.tmp")  # one per process, so concurrent jobs don't share it
        tmp.write_text(json.dumps(tasks))
        tmp.rename(path)  # atomic, so concurrent jobs never see a half-written file
    return json.loads(path.read_text())


def step_messages(task: Task, i: int, memories: list[str]) -> list[dict]:
    """The prompt for step i, in MindAct's layout: the page, the task, the previous actions, the question."""
    previous = task.meta["action_reprs"][:i][-PREVIOUS_K:]
    content = (
        f"'''\n{task.meta['pages'][i]}\n'''\n\n"
        "Based on the HTML webpage above, try to complete the following task:\n"
        f"Task: {task.prompt}\n"
        "Previous actions:\n" + ("\n".join(previous) if previous else "None") + "\n" + INSTRUCTION
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": with_memories(content, memories)}]


def parse_action(text: str) -> tuple[str, str, str] | None:
    """(op, element id, value) of the last action in a reply, or None. The value is "" for CLICK."""
    matches = list(ACTION.finditer(text or ""))
    if not matches:
        return None
    op, element, bare_element, value, bare_value = matches[-1].groups()
    op = op.upper()
    if op == "CLICK":
        value = ""
    elif value is not None:
        value = value.strip()
    else:  # unbracketed: the rest of the line, without the quotes or code marks around it
        value = (bare_value or "").strip().strip("`*\"'").strip()
    return op, element or bare_element, value


def action_string(op: str, value: str) -> str:
    """The action as MindAct compares it: "CLICK", or the operation and its value."""
    return op if op == "CLICK" else f"{op} {value}"


def format_action(op: str, element: str, value: str) -> str:
    return f"{op} [{element}]" if op == "CLICK" else f"{op} [{element}] [{value}]"


def f1(pred: str, label: str) -> float:
    """MindAct's action F1: over the sets of whitespace-separated tokens."""
    pred, label = set(pred.split()), set(label.split())
    if not pred and not label:
        return 1.0
    tp = len(pred & label)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(pred), tp / len(label)
    return 2 * precision * recall / (precision + recall)


def grade(task: Task, replies: list) -> GradeResult:
    """Correct only if every step succeeds. `extracted` holds the parsed action and MindAct's metrics per step.
    Missing replies (a failed request) count as wrong steps."""
    actions, element_acc, action_f1, step_success = [], [], [], []
    for i, gold in enumerate(task.gold):
        parsed = parse_action(replies[i]) if i < len(replies) else None
        actions.append(format_action(*parsed) if parsed else None)
        if not gold["targets"]:  # the target is not among the candidates: the step fails, as in MindAct
            element_acc.append(0), action_f1.append(0.0), step_success.append(0)
            continue
        element = int(parsed is not None and parsed[1] in gold["targets"])
        score = f1(action_string(parsed[0], parsed[2]) if parsed else "", action_string(gold["op"], gold["value"]))
        element_acc.append(element), action_f1.append(score), step_success.append(int(element and score == 1))
    extracted = {"actions": actions, "element_acc": element_acc, "action_f1": action_f1, "step_success": step_success}
    return GradeResult(correct=all(step_success), extracted=extracted)


def summary(rows: list[dict]) -> str:
    """MindAct's metrics over the rows (attempts) of a run, macro-averaged: per task, then over tasks."""
    graded = [r["extracted_answer"] for r in rows if r.get("extracted_answer")]
    if not graded:
        return "Mind2Web: no graded tasks"
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    macro = lambda key: 100 * mean([mean(g[key]) for g in graded])
    sr = 100 * mean([float(all(g["step_success"])) for g in graded])
    return (f"Mind2Web ({len(graded)} tasks): element accuracy {macro('element_acc'):.1f}, action F1 "
            f"{macro('action_f1'):.1f}, step success rate {macro('step_success'):.1f}, success rate {sr:.1f}")


class Mind2Web:
    """One test split as a benchmark (the interface of a handoff.bench module). It runs its own loop (`solve`),
    one model call per step, like BFCL."""

    DOMAIN = DOMAIN

    def __init__(self, name: str):
        self.name = name

    def load(self) -> list[Task]:
        return [
            Task(
                id=f"{self.name}-{r['annotation_id']}",
                prompt=r["confirmed_task"],
                gold=[{"op": s["op"], "value": s["value"], "targets": s["targets"]} for s in r["steps"]],
                meta={k: r[k] for k in ("website", "domain", "subdomain", "action_reprs")}
                     | {"pages": [s["page"] for s in r["steps"]]},
            )
            for r in records(self.name)
        ]

    @staticmethod
    def task_text(task: Task) -> str:
        """The task as the ReasoningBank judge and extractor see it."""
        meta = task.meta
        return f"Website: {meta['website']} ({meta['domain']}, {meta['subdomain']})\nTask: {task.prompt}"

    @staticmethod
    async def solve(llm: LLM, task: Task, memories: list[str], seed: int):
        """Ask for each step's action. Returns each step's reply, every Response, and the steps as text (what the
        ReasoningBank judge and extractor see)."""
        replies, responses, steps = [], [], []
        for i in range(len(task.gold)):
            try:
                response = await llm.chat(step_messages(task, i, memories), seed)
            except openai.BadRequestError as e:  # e.g. a page too long for the context window: the step fails
                print(f"{task.id} step {i}: request rejected, step fails: {e}")
                replies.append("")
                steps.append(f"## Step {i + 1}\nWebpage:\n{task.meta['pages'][i]}\n\nAgent: (no reply)")
                continue
            responses.append(response)
            replies.append(response.text)
            steps.append(f"## Step {i + 1}\nWebpage:\n{task.meta['pages'][i]}\n\nAgent: {response.text}")
        return replies, responses, "\n\n".join(steps)

    grade = staticmethod(grade)
    summary = staticmethod(summary)


SPLITS = ("mind2web_task", "mind2web_website", "mind2web_domain")

if __name__ == "__main__":  # build the caches up front: python -m handoff.bench.mind2web [benchmark ...]
    for name in sys.argv[1:] or SPLITS:
        print(f"{name}: {len(records(name))} tasks")
