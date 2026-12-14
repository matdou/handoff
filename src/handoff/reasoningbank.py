"""ReasoningBank's LLM components (Ouyang et al., ICLR 2026): the actor answers with retrieved memory items, the
judge labels the answer a success or failure without the gold answer, and the extractor turns it into memory items.
Each takes the LLM it runs on. Prompts follow github.com/google-research/reasoning-bank (WebArena, Apache-2.0), adapted from
web-agent trajectories to these benchmarks' answers. `bench` is a benchmark module from handoff.bench."""

import re
from dataclasses import dataclass
from typing import Any

from handoff.bench.base import Task
from handoff.llm import LLM, Response

# Bounds that keep every prompt within a 32k context, even after runaway outputs. Typical texts are far below them.
MAX_INPUT_CHARS = 12000  # of the answer shown to the judge and extractor
MAX_EXTRACTOR_INPUT_CHARS = 15000  # of the answer plus the judge's reason shown to the extractor
MAX_ITEMS = 3  # what the extraction prompts ask for
MAX_ITEM_CHARS = 1000  # per stored memory item (well-formed items are ~500)
MAX_CONFIDENCE_TOKENS = 16384  # output cap of the confidence call, thinking included: room for its prompt in a 32k context

JUDGE = """You are an expert in evaluating the performance of an agent that solves {domain} tasks. Given the task and the agent's answer, your goal is to decide whether the agent's answer is correct or not. You do not have the reference answer, so work it out yourself.

*Strictness rules*
Before calling the answer successful, verify both:
- Correctness: the final answer is right.
- Right target: the answer gives exactly what the task asks for.
When uncertain on any of these, mark failure. A false success is more harmful than a false failure, because memory induction amplifies it into future behavior.

*IMPORTANT*
Format your response into two lines as shown below:

Thoughts: <your thoughts and reasoning process>
Status: "success" or "failure"
"""

SUCCESS = """You are an expert in {domain}. You will be given a user query, the corresponding trajectory that represents **how an agent successfully accomplished the task**.

## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the agent's successful trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.

## Important notes
  - You must first think why the trajectory is successful, and then summarize the insights.
  - You can extract *at most 3* memory items from the trajectory.
  - You must not repeat similar or overlapping items.
  - Prefer concrete, actionable procedures over abstract principles. Do not embed details that only apply to this task, such as its specific numbers or personal details.

## Output Format
Your output must strictly follow the Markdown format shown below:

```
# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to successfully accomplishing similar tasks in the future>
```
"""

FAILURE = """You are an expert in {domain}. You will be given a user query, the corresponding trajectory that represents **how an agent attempted to resolve the task but failed**.

## Guidelines
You need to extract and summarize useful insights in the format of memory items based on the agent's failed trajectory.
The goal of summarized memory items is to be helpful and generalizable for future similar tasks.

## Important notes
  - You must first reflect and think why the trajectory failed, and then summarize what lessons you have learned or strategies to prevent the failure in the future.
  - You can extract *at most 3* memory items from the trajectory.
  - You must not repeat similar or overlapping items.
  - Prefer concrete, actionable recovery procedures over abstract principles. Do not embed details that only apply to this task, such as its specific numbers or personal details.

## Output Format
Your output must strictly follow the Markdown format shown below:

```
# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to avoid such failures and successfully accomplishing similar tasks in the future>
```
"""

# The confidence a model states in its own answer, asked in a second call (verbalized confidence, Tian et al., EMNLP 2023).
CONFIDENCE = """You are an expert in {domain}. Given a task and the answer you gave to it, state the probability that your answer is correct. You do not have the reference answer.

*IMPORTANT*
Format your response into one line as shown below:

Probability: <a number between 0.0 and 1.0>
"""

# Shadow mode's extractor, adapted from ReasoningBank's self-contrast prompt for several trajectories (PARALLEL_SI).
CONTRAST = """You are an expert in {domain}. You will be given a user query and two trajectories showing how two agents attempted the task: yours and a stronger agent's. Either may have succeeded or failed.

## Guidelines
Your goal is to **compare and contrast** these trajectories to identify the most useful and generalizable strategies as memory items. You will rely on these items to solve similar tasks on your own.
Use **contrast reasoning**:
  - Identify where your trajectory differs from the stronger agent's, and which differences decided the outcome.
  - Identify patterns and strategies that led to success.
  - Identify mistakes or inefficiencies from failed trajectories and formulate preventative strategies.

## Important notes
  - You must first think why the two trajectories differ, and then summarize the insights.
  - You can extract *at most 3* memory items from both trajectories combined.
  - You must not repeat similar or overlapping items.
  - Prefer concrete, actionable procedures over abstract principles. Do not embed details that only apply to this task, such as its specific numbers or personal details.

## Output Format
Your output must strictly follow the Markdown format shown below:

```
# Memory Item i
## Title <the title of the memory item>
## Description <one sentence summary describing when or when NOT to use the memory item>
## Content <1-3 sentences describing the insights learned to avoid such failures and successfully accomplishing similar tasks in the future>
```
"""


@dataclass
class Attempt:
    prediction: Any  # what the benchmark grades: the reply, or for BFCL the calls made in each turn
    text: str  # the answer as the judge and extractor see it (for BFCL, the conversation)
    responses: list[Response]  # every model call (BFCL makes several)


@dataclass
class Verdict:
    success: bool | None  # None when the judge gave no readable status (treated as a failure, as in ReasoningBank)
    thoughts: str
    response: Response


async def act(llm: LLM, bench, task: Task, memories: list[str], seed: int) -> Attempt:
    if hasattr(bench, "solve"):  # multi-turn benchmarks run their own conversation loop
        prediction, responses, text = await bench.solve(llm, task, memories, seed)
        return Attempt(prediction, text, responses)
    response = await llm.chat(bench.format_prompt(task, memories), seed)
    return Attempt(response.text, response.text, [response])


async def judge(llm: LLM, bench, task: Task, answer: str, seed: int, max_tokens: int) -> Verdict:
    messages = [
        {"role": "system", "content": JUDGE.format(domain=bench.DOMAIN)},
        {"role": "user", "content": f"Task:\n{bench.task_text(task)}\n\nAgent's answer:\n{clip(answer, MAX_INPUT_CHARS)}"},
    ]
    response = await llm.chat(messages, seed, max_tokens)
    success, thoughts = parse_judgment(response.text)
    return Verdict(success, thoughts, response)


async def confidence(llm: LLM, bench, task: Task, answer: str, seed: int) -> tuple[float | None, Response]:
    """The probability the model states that its own answer is correct: None when its reply gives none."""
    messages = [
        {"role": "system", "content": CONFIDENCE.format(domain=bench.DOMAIN)},
        {"role": "user", "content": f"Task:\n{bench.task_text(task)}\n\nYour answer:\n{clip(answer, MAX_INPUT_CHARS)}"},
    ]
    response = await llm.chat(messages, seed, MAX_CONFIDENCE_TOKENS)
    return parse_probability(response.text), response


async def extract(
    llm: LLM, bench, task: Task, answer: str, verdict: Verdict, seed: int, max_tokens: int
) -> tuple[list[str], Response]:
    instructions = SUCCESS if verdict.success else FAILURE
    outcome = "succeeded" if verdict.success else "failed"
    answer = clip(answer, MAX_INPUT_CHARS)
    reason = clip(verdict.thoughts, MAX_EXTRACTOR_INPUT_CHARS - len(answer))
    trajectory = f"**Query:** {bench.task_text(task)}\n\n**Trajectory:**\n{answer}"
    if reason:  # as in ReasoningBank, the judge's reason is added only when there is one
        trajectory += f"\n\nThe task {outcome} because: {reason}"
    messages = [
        {"role": "system", "content": instructions.format(domain=bench.DOMAIN)},
        {"role": "user", "content": trajectory},
    ]
    response = await llm.chat(messages, seed, max_tokens)
    return split_items(response.text), response


async def contrast(
    llm: LLM, bench, task: Task, own: str, own_verdict: Verdict, stronger: str, stronger_verdict: Verdict,
    seed: int, max_tokens: int,
) -> tuple[list[str], Response]:
    """Shadow mode's extractor: memory items from how the agent's own answer differs from a stronger agent's."""

    def trajectory(answer: str, verdict: Verdict) -> str:  # the two share one trajectory's budget, to fit the context
        answer = clip(answer, MAX_INPUT_CHARS // 2)
        reason = clip(verdict.thoughts, MAX_EXTRACTOR_INPUT_CHARS // 2 - len(answer))
        outcome = "succeeded" if verdict.success else "failed"
        return f"{answer}\n\nA reviewer says this attempt {outcome}" + (f" because: {reason}" if reason else ".")

    messages = [
        {"role": "system", "content": CONTRAST.format(domain=bench.DOMAIN)},
        {"role": "user", "content": f"**Query:** {bench.task_text(task)}\n\n"
                                    f"**Your trajectory:**\n{trajectory(own, own_verdict)}\n\n"
                                    f"**The stronger agent's trajectory:**\n{trajectory(stronger, stronger_verdict)}"},
    ]
    response = await llm.chat(messages, seed, max_tokens)
    return split_items(response.text), response


def parse_judgment(text: str) -> tuple[bool | None, str]:
    """(success, thoughts) from the judge's 'Thoughts: ... Status: success|failure', using the last status given."""
    statuses = list(re.finditer(r"status\W*(success|fail)", text, re.IGNORECASE))
    if not statuses:
        return None, text.strip()
    last = statuses[-1]
    thoughts = re.sub(r"^\W*thoughts\b\W*", "", text[:last.start()], flags=re.IGNORECASE).rstrip(" \t\n*")
    return last[1].lower() == "success", thoughts


def parse_probability(text: str) -> float | None:
    """The last 'Probability: x' of a reply, as a number from 0 to 1 (a percentage is read as one)."""
    stated = re.findall(r"probability\W*?(\d+(?:\.\d+)?)\s*(%?)", text, re.IGNORECASE)
    if not stated:
        return None
    value = float(stated[-1][0]) / (100 if stated[-1][1] else 1)
    return value if 0 <= value <= 1 else None


def clip(text: str, chars: int) -> str:
    """The end of a long text, where the final answer or the verdict's reason is."""
    return text if len(text) <= chars else "…" + text[-chars:]


def split_items(text: str) -> list[str]:
    """The memory items as written, each from its '# Memory Item' header to the next, without the reasoning before the
    first one. If the extractor ignored the format, its whole output becomes one item instead of being dropped."""
    text = re.sub(r"```[\w-]*", "", text).strip()
    items = re.split(r"(?im)^(?=[#*\t ]*memory item\b)", text)[1:] or ([text] if text else [])
    return [item.strip()[:MAX_ITEM_CHARS] for item in items[:MAX_ITEMS]]
