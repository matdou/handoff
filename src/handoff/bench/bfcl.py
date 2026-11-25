"""BFCL multi-turn (v4): the model calls functions on simulated APIs (file system, trading, travel, ...)
over several user turns. Scoring uses BFCL's own checker: after each turn, the model's calls and the
gold calls are executed on separate copies of the APIs, and their states and results must match.

We use BFCL's "prompting" mode: functions are listed in the system prompt and the model replies with
Python-style calls like [cd(folder='document'), ls()]. This works the same for every model.
"""

import ast
import importlib.resources
import itertools
import json
from dataclasses import replace

import openai
from bfcl_eval.constants.default_prompts import (
    DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING,
    MAXIMUM_STEP_LIMIT,
    _DEFAULT_SYSTEM_PROMPT,
)
from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.posting_api import TwitterAPI
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call

from handoff.bench.base import GradeResult, Task, with_memories
from handoff.config import BenchmarkConfig, load as load_config
from handoff.llm import LLM

DATA = importlib.resources.files("bfcl_eval") / "data"
DOMAIN = "function calling"

# BFCL caches each simulated API instance under (name, task id). A fresh name per solve/grade call
# keeps two attempts at the same task (the teacher's and the student's, in shadow mode) from sharing state.
_fresh = itertools.count()

# bfcl_eval's post_tweet defaults `tags` and `mentions` to lists shared by every call, and mention() extends a tweet's
# mentions in place, so they leaked into every later tweet posted without mentions, in any task (gold runs included).
# Each call now gets new default lists; everything else, error messages included, stays as in BFCL.
_post_tweet = TwitterAPI.post_tweet


def _post_tweet_with_new_defaults(self, *args, **kwargs):
    _post_tweet.__defaults__ = ([], [])
    return _post_tweet(self, *args, **kwargs)


TwitterAPI.post_tweet = _post_tweet_with_new_defaults


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load() -> list[Task]:
    cfg = load_config(BenchmarkConfig, "benchmarks", "bfcl")
    tasks = []
    for category in cfg.split.split(","):
        file_name = f"BFCL_v4_multi_turn_{category}.json"
        gold = {e["id"]: e["ground_truth"] for e in read_jsonl(DATA / "possible_answer" / file_name)}
        for entry in read_jsonl(DATA / file_name):
            user_text = "\n".join(m["content"] for turn in entry["question"] for m in turn)
            tasks.append(Task(id=entry["id"], prompt=user_text, gold=gold[entry["id"]], meta=entry))
    return tasks


def task_text(task: Task) -> str:
    """The task as the ReasoningBank judge and extractor see it: the user's requests, turn by turn."""
    return task.prompt


def function_docs(entry: dict) -> tuple[list[dict], dict[str, list[dict]]]:
    """Docs of the functions available from the start, and those held out until a later turn (miss_func)."""
    docs = []
    for class_name in entry["involved_classes"]:
        docs += read_jsonl(DATA / "multi_turn_func_doc" / MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name])
    held_out = {}
    for turn, names in entry.get("missed_function", {}).items():
        held_out[turn] = [d for d in docs if d["name"] in names]
        docs = [d for d in docs if d["name"] not in names]
    return docs, held_out


def parse_calls(text: str) -> list[str]:
    """Turn "[f(a=1), g('x')]" into ["f(a=1)", "g('x')"]. Calls are rebuilt from literal values only,
    so nothing the model wrote is executed as code; as in BFCL's own decoder, a bare name such as `true` or `AAPL` is
    read as a string. Raises on anything that isn't a list of calls."""
    text = text.strip("`\n ")
    tree = ast.parse(f"[{text.strip('[]')}]", mode="eval")
    if not isinstance(tree.body, ast.List):  # e.g. "[f()][g()]" parses as indexing, not a list
        raise ValueError(f"not a list of calls: {text[:80]}")
    value = lambda arg: arg.id if isinstance(arg, ast.Name) else ast.literal_eval(arg)
    calls = []
    for node in tree.body.elts:
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            raise ValueError(f"not a function call: {ast.unparse(node)}")
        args = [repr(value(a)) for a in node.args]
        kwargs = [f"{k.arg}={value(k.value)!r}" for k in node.keywords]
        calls.append(f"{node.func.id}({', '.join(args + kwargs)})")
    return calls


def add_message(messages: list[dict], role: str, content: str):
    """Append a message, merging it into the previous one if the role repeats
    (some chat templates, e.g. Gemma's, reject two user messages in a row)."""
    if messages[-1]["role"] == role:
        messages[-1]["content"] += "\n\n" + content
    else:
        messages.append({"role": role, "content": content})


async def solve(llm: LLM, task: Task, memories: list[str], seed: int):
    """Run the multi-turn conversation. Returns the calls made, per turn and per step, every Response, and the
    conversation as text (what the ReasoningBank judge and extractor see)."""
    entry = task.meta
    docs, held_out = function_docs(entry)
    system = with_memories(_DEFAULT_SYSTEM_PROMPT.format(functions=json.dumps(docs)), memories)
    messages = [{"role": "system", "content": system}]
    long_context = "long_context" in entry["id"]
    env_name = f"solve{next(_fresh)}"
    # No fixed output cap: a long prompt plus e.g. max_tokens=30000 would exceed the context window and be
    # rejected. vLLM then allows whatever room is left.
    llm = replace(llm, model=llm.model.model_copy(update={"max_tokens": None}))
    trace, responses = [], []

    for turn_idx, turn_messages in enumerate(entry["question"]):
        if str(turn_idx) in held_out:  # miss_func: new functions become available at this turn
            new = json.dumps(held_out[str(turn_idx)])
            turn_messages = [{"role": "user", "content": DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING.format(functions=new)}]
        for m in turn_messages:
            add_message(messages, m["role"], m["content"])
        steps = []
        while True:
            try:
                response = await llm.chat(messages, seed)
            except openai.BadRequestError as e:  # e.g. the conversation outgrew the context window
                print(f"{task.id}: request rejected, task fails: {e}")
                return trace, responses, transcript(messages)
            responses.append(response)
            add_message(messages, "assistant", response.text)
            try:
                calls = parse_calls(response.text)
            except (SyntaxError, ValueError):
                break  # plain text (e.g. asking for a missing parameter) ends the turn
            if not calls:
                break
            steps.append(calls)
            results, _ = execute_multi_turn_func_call(
                calls, entry["initial_config"], entry["involved_classes"],
                env_name, entry["id"], long_context=long_context,
            )
            tool_results = [{"role": "tool", "name": c, "content": r} for c, r in zip(calls, results)]
            add_message(messages, "user", repr(tool_results))
            if len(steps) > MAXIMUM_STEP_LIMIT:
                return trace, responses, transcript(messages)  # forced to quit: the task fails
        trace.append(steps)
    return trace, responses, transcript(messages)


def transcript(messages: list[dict]) -> str:
    """The conversation after the system prompt (which lists the functions)."""
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in messages[1:])


def grade(task: Task, trace: list) -> GradeResult:
    """Correct if every turn finished and BFCL's checker accepts the calls. `extracted` holds the
    error type when the task fails."""
    if len(trace) != len(task.gold):
        return GradeResult(correct=False, extracted="force_terminated")
    result = multi_turn_checker(trace, task.gold, task.meta, task.id.rsplit("_", 1)[0], f"grade{next(_fresh)}")
    return GradeResult(correct=result["valid"], extracted=result.get("error_type", "ok"))
