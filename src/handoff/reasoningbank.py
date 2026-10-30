"""ReasoningBank's LLM components (Ouyang et al., ICLR 2026): the actor answers with retrieved memory items, the
judge labels the answer a success or failure without the gold answer, and the extractor turns it into memory items.
Each takes the LLM it runs on. Prompts follow github.com/google-research/reasoning-bank (WebArena), adapted from
agent trajectories to one-shot answers. `bench` is a benchmark module from handoff.bench."""

import re
from dataclasses import dataclass

from handoff.bench.base import Task
from handoff.llm import LLM, Response

# Bounds that keep every prompt within a 32k context, even after runaway outputs. Typical texts are far below them.
MAX_INPUT_CHARS = 12000  # of the answer shown to the judge and extractor
MAX_EXTRACTOR_INPUT_CHARS = 15000  # of the answer plus the judge's reason shown to the extractor
MAX_ITEMS = 3  # what the extraction prompts ask for
MAX_ITEM_CHARS = 1000  # per stored memory item (well-formed items are ~500)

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


@dataclass
class Verdict:
    success: bool | None  # None when the judge gave no readable status (treated as a failure, as in ReasoningBank)
    thoughts: str
    response: Response


async def act(llm: LLM, bench, task: Task, memories: list[str], seed: int) -> Response:
    return await llm.chat(bench.format_prompt(task, memories), seed)


async def judge(llm: LLM, bench, task: Task, answer: str, seed: int, max_tokens: int) -> Verdict:
    messages = [
        {"role": "system", "content": JUDGE.format(domain=bench.DOMAIN)},
        {"role": "user", "content": f"Task:\n{bench.task_text(task)}\n\nAgent's answer:\n{clip(answer, MAX_INPUT_CHARS)}"},
    ]
    response = await llm.chat(messages, seed, max_tokens)
    success, thoughts = parse_judgment(response.text)
    return Verdict(success, thoughts, response)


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


def parse_judgment(text: str) -> tuple[bool | None, str]:
    """(success, thoughts) from the judge's 'Thoughts: ... Status: success|failure'. Reads the last line that starts with
    'Status' and its last success/failure word, so a judge that echoes the template ('"success" or "failure"') before
    its verdict, or only echoes it, isn't read as a success."""
    lines = list(re.finditer(r"(?im)^[\W_]*status\b.*$", text))
    if not lines:
        return None, text.strip()
    last = lines[-1]
    words = re.findall(r"success|fail", last[0], re.IGNORECASE)
    if not words:
        return None, text.strip()
    thoughts = re.sub(r"^\W*thoughts\b\W*", "", text[:last.start()], flags=re.IGNORECASE).rstrip(" \t\n*")
    return words[-1].lower() == "success", thoughts


def clip(text: str, chars: int) -> str:
    """The end of a long text, where the final answer or the verdict's reason is."""
    return text if len(text) <= chars else "…" + text[-chars:]


def split_items(text: str) -> list[str]:
    """The memory items as written, each from its '# Memory Item' header to the next, without the reasoning before the
    first one. If the extractor ignored the format, its whole output is one item, so nothing it learned is lost."""
    text = re.sub(r"```[\w-]*", "", text).strip()
    items = [item.strip() for item in re.split(r"(?im)^(?=[#*\t ]*memory item\b)", text)[1:]]
    items = [item for item in items if item] or ([text] if text else [])
    return [item[:MAX_ITEM_CHARS] for item in items[:MAX_ITEMS]]
