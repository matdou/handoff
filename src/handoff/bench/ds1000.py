"""DS-1000 (xlangai/DS-1000): 1,000 data-science problems over NumPy, pandas, Matplotlib, scikit-learn, SciPy,
PyTorch and TensorFlow. Each problem shows code with a gap, and the model writes the missing code.

Graded as in DS-1000's test_ds1000.py: the answer goes into the problem's test harness (`code_context`), which must
run without error, 120 s at most. The harness runs in its own Python with DS-1000's pinned library versions
(infra/ds1000-requirements.txt, set up by infra/slurm/setup_ds1000.sbatch, found through $HANDOFF_DS1000_PYTHON), one
process per task, in an empty temp directory and without this process's environment (so no API keys). Like
DS-1000's own harness, it's not a security sandbox: the model's code runs with your account's permissions.

Check the test environment with `python -m handoff.bench.ds1000 [n]`: every reference solution must pass.
"""

import asyncio
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from datasets import load_dataset

from handoff.bench.base import GradeResult, Task, with_memories
from handoff.config import BenchmarkConfig, load as load_config

DOMAIN = "data-science programming in Python"
TIMEOUT_S = 120  # as DS-1000's test_ds1000.py
PARALLEL = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))  # harness processes at once
INSTRUCTION = (
    "Write only the missing code, the part that goes where the solution starts above. Don't repeat the code that's "
    "already given and don't redefine its variables. Reply with the missing code in one ```python code block."
)


def code_indent(lines: list[str]) -> int:
    """The smallest indentation of the lines that hold code (not blank, not comments)."""
    code = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    return min((len(line) - len(line.lstrip()) for line in code), default=0)


def insert_point(code_context: str, reference: str) -> tuple[str, str | None]:
    """(indentation, function name) where the harness inserts the answer: inside a function for some problems.
    The indentation is the reference solution's, which was written to fit the harness."""
    indent = code_indent(reference.split("\n"))
    if not indent:
        return "", None
    head = re.search(r'exec_context = r"""(.*?)"""', code_context, re.DOTALL).group(1).split("[insert]")[0]
    defs = [m for m in re.finditer(r"^( *)def (\w+)\s*\(", head, re.MULTILINE) if len(m.group(1)) < indent]
    return " " * indent, defs[-1].group(2) if defs else None


def load() -> list[Task]:
    cfg = load_config(BenchmarkConfig, "benchmarks", "ds1000")
    rows = load_dataset(cfg.dataset, cfg.subset, split=cfg.split)
    tasks = []
    for r in rows:
        indent, function = insert_point(r["code_context"], r["reference_code"])
        tasks.append(Task(
            id=f"ds1000-{r['metadata']['problem_id']}", prompt=r["prompt"], gold=r["reference_code"],
            meta={"code_context": r["code_context"], "indent": indent, "function": function,
                  "library": r["metadata"]["library"], "perturbation_type": r["metadata"]["perturbation_type"]},
        ))
    return tasks


def task_text(task: Task) -> str:
    """The task as the ReasoningBank judge and extractor see it."""
    return task.prompt


def format_prompt(task: Task, memories: list[str]) -> list[dict]:
    return [{"role": "user", "content": with_memories(f"{task.prompt}\n\n{INSTRUCTION}", memories)}]


def fit_indent(code: str, indent: str, function: str | None) -> str:
    """Indent the answer for where the harness inserts it. When that is inside a function and the answer repeats
    the function's `def` line, keep only its body."""
    lines = code.split("\n")
    if function:
        starts = [i for i, line in enumerate(lines) if re.match(rf"def {re.escape(function)}\s*\(", line)]
        if starts:
            body = []
            for line in lines[starts[-1] + 1:]:
                if line.strip() and not line[0].isspace() and not line.startswith("#"):
                    break  # back at the top level: the function ended
                body.append(line)
            lines = body
    cut = code_indent(lines)
    dedented = [line[cut:] if not line[:cut].strip() else line.lstrip() for line in lines]
    return textwrap.indent("\n".join(dedented), indent)


def extract_code(task: Task, output: str) -> str | None:
    """The answer's code: the last fenced block (or the whole reply), cleaned with DS-1000's own postprocess steps."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", output, re.DOTALL)
    code = blocks[-1] if blocks else output
    code = code.split("</code>")[0].split("\nEND SOLUTION")[0].replace("<code>", "")
    code = code.rstrip()  # one harness continues the answer's last line: `[insert].numpy()`
    if not code:
        return None
    return fit_indent(code, task.meta["indent"], task.meta["function"])


def python() -> str:
    path = os.environ.get("HANDOFF_DS1000_PYTHON")
    if not path or not Path(path).exists():
        raise RuntimeError(
            f"DS-1000's tests need their own Python with DS-1000's library versions, not found at {path!r}: "
            "source infra/env.sh (it sets HANDOFF_DS1000_PYTHON) and run infra/slurm/setup_ds1000.sbatch once"
        )
    return path


def passes(task: Task, code: str) -> bool:
    """Run the problem's harness on the answer, as test_ds1000.py does, in a fresh process and directory."""
    context = task.meta["code_context"]
    program = (
        f"{context}\ncode = {code!r}\ntest_execution(code)\n" + ("test_string(code)\n" if "test_string(" in context else "")
    )
    with tempfile.TemporaryDirectory(prefix="ds1000-") as tmp:  # the harness writes files (e.g. plots) here
        Path(tmp, "test.py").write_text(program)
        env = {
            "PATH": os.environ.get("PATH", ""), "HOME": tmp, "LANG": "C.UTF-8", "MPLBACKEND": "Agg", "MPLCONFIGDIR": tmp,
            "TF_CPP_MIN_LOG_LEVEL": "3", "CUDA_VISIBLE_DEVICES": "-1",  # as test_ds1000.py: CPU only
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",  # many harnesses run at once
        }
        proc = subprocess.Popen([python(), "test.py"], cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            return proc.wait(TIMEOUT_S) == 0
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)  # the whole process group, in case the code started others
            proc.wait()
            return False


def grade(task: Task, output: str) -> GradeResult:
    """`extracted` is the code that was tested, or None when the reply had none."""
    code = extract_code(task, output)
    if code is None:
        return GradeResult(correct=False, extracted=None)
    return GradeResult(correct=passes(task, code), extracted=code)


_slots: asyncio.Semaphore | None = None


async def grade_async(task: Task, output: str) -> GradeResult:
    """grade() without blocking the run's other tasks while the harness runs (up to 120 s)."""
    global _slots
    _slots = _slots or asyncio.Semaphore(PARALLEL)
    async with _slots:
        return await asyncio.to_thread(grade, task, output)


if __name__ == "__main__":
    tasks = load()[:int(sys.argv[1])] if len(sys.argv) > 1 else load()

    async def check():
        return await asyncio.gather(*(grade_async(t, f"```python\n{t.gold}\n```") for t in tasks))

    failed = [t.id for t, result in zip(tasks, asyncio.run(check())) if not result.correct]
    print(f"{len(tasks) - len(failed)}/{len(tasks)} reference solutions pass" + (f"; failed: {failed}" if failed else ""))
