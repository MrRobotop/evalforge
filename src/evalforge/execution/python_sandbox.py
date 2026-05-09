"""Subprocess-isolated Python sandbox for running LLM-generated code.

Why a subprocess? LLM-generated code can contain anything -- accidental
``shutil.rmtree``, hallucinated network calls, infinite loops, fork
bombs. Running it in-process via the Python ``exec`` builtin would let
any of those reach the parent harness. Each candidate runs in a fresh
``sys.executable`` child with:

- A wall-clock timeout (the primary safety wall -- never disabled).
- Best-effort ``RLIMIT_AS`` and ``RLIMIT_CPU`` limits via
  ``preexec_fn``. These are POSIX-only and macOS' enforcement is
  inconsistent, so the wall-clock timeout is what we actually rely on.
- Captured stdout / stderr (truncated) for diagnostics -- not used for
  the verdict.

The verdict is purely a function of:

1. Did the subprocess exit cleanly (returncode == 0)? -> ``passed``
2. Did the subprocess time out? -> ``timed_out``
3. Otherwise the stderr tail is surfaced as ``error`` for debugging.

This is intentionally smaller than a full security boundary. A
malicious payload designed to escape ``RLIMIT_AS`` or burn the
timeout's worth of CPU cycles still has those resources to play
with. For *evaluation* of plausible code-generation outputs (the
HumanEval setting), the model is not adversarial in the security
sense and the wall-clock + working-dir scoping is sufficient.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Callable
from dataclasses import dataclass

# Truncate captured output so a runaway ``print()`` loop doesn't blow
# up parent memory while we're trying to read its stderr.
_OUTPUT_LIMIT = 8192


@dataclass(frozen=True)
class CodeRunResult:
    """Outcome of running one (candidate, test) pair in the sandbox."""

    passed: bool
    timed_out: bool
    error: str | None
    elapsed_ms: float
    stdout: str
    stderr: str


def run_python_tests(
    *,
    candidate_code: str,
    test_code: str,
    entry_point: str,
    timeout_s: float = 10.0,
    memory_mb: int = 256,
) -> CodeRunResult:
    """Run ``candidate_code`` then ``test_code`` in a subprocess.

    The subprocess defines ``candidate_code`` in a fresh module
    namespace, asserts ``entry_point`` is callable, then executes
    ``test_code`` against that namespace. Any exception, timeout,
    or non-zero exit is a fail.

    Returns ``CodeRunResult``: never raises. Sandbox bugs should
    surface as ``passed=False`` with an informative ``error``, not
    by crashing the parent.
    """
    runner_source = _runner_template(
        candidate_code=candidate_code,
        test_code=test_code,
        entry_point=entry_point,
    )

    # Write the runner to a temp file rather than passing -c on the
    # command line: long candidates blow past argv limits and triple-
    # quoted strings interact badly with shell escaping.
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        delete=False,
        encoding="utf-8",
    ) as f:
        f.write(runner_source)
        runner_path = f.name

    t0 = time.perf_counter()
    timed_out = False
    stdout = ""
    stderr = ""
    returncode = -1
    try:
        proc = subprocess.run(  # noqa: S603 -- argv is harness-controlled
            [sys.executable, runner_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            preexec_fn=_preexec_limits(memory_mb),
        )
        stdout = proc.stdout[:_OUTPUT_LIMIT]
        stderr = proc.stderr[:_OUTPUT_LIMIT]
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = (exc.stdout or b"").decode("utf-8", errors="replace")[:_OUTPUT_LIMIT]
        stderr = (exc.stderr or b"").decode("utf-8", errors="replace")[:_OUTPUT_LIMIT]
    finally:
        try:
            os.unlink(runner_path)
        except OSError:
            pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if timed_out:
        return CodeRunResult(
            passed=False,
            timed_out=True,
            error=f"timed out after {timeout_s}s",
            elapsed_ms=elapsed_ms,
            stdout=stdout,
            stderr=stderr,
        )

    passed = returncode == 0
    error: str | None
    if passed:
        error = None
    elif stderr.strip():
        error = stderr.strip()
    else:
        error = f"non-zero exit ({returncode}) without stderr"

    return CodeRunResult(
        passed=passed,
        timed_out=False,
        error=error,
        elapsed_ms=elapsed_ms,
        stdout=stdout,
        stderr=stderr,
    )


def _runner_template(*, candidate_code: str, test_code: str, entry_point: str) -> str:
    """Generate the Python source the subprocess actually runs.

    The candidate / test / entry-point strings are JSON-encoded into
    the template so that any quoting characters in the LLM output
    (triple quotes, backticks, etc.) cannot break out of the string
    literal. The subprocess decodes them back via ``json.loads``.
    """
    cand = json.dumps(candidate_code)
    test = json.dumps(test_code)
    ep = json.dumps(entry_point)
    return textwrap.dedent(
        f"""\
        import json, sys

        # User code lives in a fresh module namespace so it doesn't pollute
        # the runner script's locals.
        ns: dict = {{"__name__": "__candidate__"}}

        candidate_src = json.loads({cand!r})
        test_src = json.loads({test!r})
        entry_point = json.loads({ep!r})

        try:
            exec(candidate_src, ns)
        except SyntaxError as e:
            sys.stderr.write(f"SyntaxError in candidate: {{e}}\\n")
            sys.exit(2)
        except BaseException as e:
            sys.stderr.write(f"{{type(e).__name__}} during candidate import: {{e}}\\n")
            sys.exit(2)

        if entry_point not in ns or not callable(ns[entry_point]):
            sys.stderr.write(
                f"entry_point {{entry_point!r}} not defined as callable in candidate\\n"
            )
            sys.exit(3)

        try:
            exec(test_src, ns)
        except BaseException as e:
            import traceback
            sys.stderr.write(f"{{type(e).__name__}}: {{e}}\\n")
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)

        sys.exit(0)
        """
    )


def _preexec_limits(memory_mb: int) -> Callable[[], None] | None:
    """Return a preexec function that applies POSIX resource limits.

    Returns ``None`` on platforms that don't support ``setrlimit``
    (Windows). The wall-clock timeout in ``run_python_tests`` is the
    primary safety wall; these limits are belt-and-suspenders.
    """
    if not hasattr(resource, "setrlimit"):
        return None

    bytes_cap = memory_mb * 1024 * 1024

    def _apply() -> None:
        # RLIMIT_AS caps virtual address space. macOS' enforcement is
        # inconsistent; treat any setrlimit failure as non-fatal.
        try:
            resource.setrlimit(resource.RLIMIT_AS, (bytes_cap, bytes_cap))
        except (ValueError, OSError):
            pass
        # Soft CPU cap as a second line of defense; the wall-clock
        # timeout fires first under normal operation.
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
        except (ValueError, OSError):
            pass

    return _apply
