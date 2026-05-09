"""Tests for the Python code sandbox.

The sandbox runs LLM-generated Python in a subprocess with a wall-clock
timeout. Tests cover:

- The happy path (correct candidate passes the test).
- Wrong-answer (candidate returns the wrong value).
- Syntax error in the candidate.
- Infinite loop (timeout fires).
- Missing entry_point (clear error, not a silent pass).
- Subprocess isolation (state from one run doesn't leak to the next).
- Captured stdout doesn't affect the verdict.

Sandbox bugs are silent until they're catastrophic, so every claim
about isolation must have a test that would fail loudly if the claim
broke.
"""

from __future__ import annotations

import pytest


@pytest.mark.fast
def test_correct_candidate_passes() -> None:
    from evalforge.execution.python_sandbox import run_python_tests

    candidate = "def add(a, b):\n    return a + b\n"
    test = (
        "def check(add):\n"
        "    assert add(1, 2) == 3\n"
        "    assert add(0, 0) == 0\n"
        "    assert add(-1, 1) == 0\n"
        "check(add)\n"
    )
    result = run_python_tests(candidate_code=candidate, test_code=test, entry_point="add")
    assert result.passed is True
    assert result.timed_out is False
    assert result.error is None


@pytest.mark.fast
def test_wrong_candidate_fails_with_error_message() -> None:
    from evalforge.execution.python_sandbox import run_python_tests

    candidate = "def add(a, b):\n    return a - b  # wrong\n"
    test = "def check(add):\n    assert add(1, 2) == 3\ncheck(add)\n"
    result = run_python_tests(candidate_code=candidate, test_code=test, entry_point="add")
    assert result.passed is False
    assert result.timed_out is False
    assert result.error is not None
    assert "AssertionError" in result.error


@pytest.mark.fast
def test_syntax_error_in_candidate_is_a_fail_not_a_crash() -> None:
    from evalforge.execution.python_sandbox import run_python_tests

    candidate = "def add(a, b)\n    return a + b\n"  # missing colon
    test = "check(add)\n"
    result = run_python_tests(candidate_code=candidate, test_code=test, entry_point="add")
    assert result.passed is False
    assert result.error is not None
    assert "SyntaxError" in result.error


@pytest.mark.fast
def test_infinite_loop_in_candidate_times_out() -> None:
    """The wall-clock timeout is the primary safety wall. If it
    doesn't fire on a `while True: pass` loop, the sandbox is broken."""
    from evalforge.execution.python_sandbox import run_python_tests

    candidate = "def add(a, b):\n    while True: pass\n"
    test = "add(1, 2)\n"
    result = run_python_tests(
        candidate_code=candidate, test_code=test, entry_point="add", timeout_s=1.5
    )
    assert result.passed is False
    assert result.timed_out is True
    # Elapsed should be near the timeout, not far over.
    assert result.elapsed_ms < 5000  # generous; CI variance


@pytest.mark.fast
def test_missing_entry_point_is_a_fail_with_clear_error() -> None:
    """If the candidate doesn't define ``entry_point``, the run must
    fail with a clear error -- not silently pass because no test ran."""
    from evalforge.execution.python_sandbox import run_python_tests

    candidate = "def subtract(a, b):\n    return a - b\n"
    test = "check(add)\n"
    result = run_python_tests(candidate_code=candidate, test_code=test, entry_point="add")
    assert result.passed is False
    assert result.error is not None
    assert "add" in result.error.lower() or "entry_point" in result.error.lower()


@pytest.mark.fast
def test_runtime_exception_in_test_is_a_fail() -> None:
    from evalforge.execution.python_sandbox import run_python_tests

    candidate = "def divide(a, b):\n    return a / b\n"
    test = "divide(1, 0)\n"  # ZeroDivisionError
    result = run_python_tests(candidate_code=candidate, test_code=test, entry_point="divide")
    assert result.passed is False
    assert result.error is not None
    assert "ZeroDivisionError" in result.error


@pytest.mark.fast
def test_stdout_pollution_does_not_affect_verdict() -> None:
    """Candidates often print debug output. We capture it but the
    verdict is driven by exception/assertion behaviour, not output."""
    from evalforge.execution.python_sandbox import run_python_tests

    candidate = "def f():\n    print('hello from candidate')\n    return 42\n"
    test = "assert f() == 42\n"
    result = run_python_tests(candidate_code=candidate, test_code=test, entry_point="f")
    assert result.passed is True
    assert "hello from candidate" in result.stdout


@pytest.mark.fast
def test_subprocess_isolation_between_runs() -> None:
    """One run mutating a global must NOT affect the next run -- each
    run gets a fresh subprocess + namespace. If this fails, candidate
    code can poison later examples in the same eval."""
    from evalforge.execution.python_sandbox import run_python_tests

    poisoner = "import builtins\nbuiltins.__SANDBOX_POISON = 'present'\ndef f():\n    return 1\n"
    test1 = "assert f() == 1\n"
    result1 = run_python_tests(candidate_code=poisoner, test_code=test1, entry_point="f")
    assert result1.passed is True

    # Second run: builtins should NOT carry __SANDBOX_POISON because
    # the first run's subprocess died and a new one started fresh.
    candidate2 = (
        "import builtins\n"
        "def f():\n"
        "    return 1 if not hasattr(builtins, '__SANDBOX_POISON') else 0\n"
    )
    test2 = "assert f() == 1\n"
    result2 = run_python_tests(candidate_code=candidate2, test_code=test2, entry_point="f")
    assert result2.passed is True


@pytest.mark.fast
def test_passed_field_is_strictly_bool_for_dashboard() -> None:
    """The dashboard sums passed-as-int. Make sure it's a real bool,
    not an arbitrary truthy value (a stray string would crash sums)."""
    from evalforge.execution.python_sandbox import run_python_tests

    result = run_python_tests(
        candidate_code="def f():\n    return 1\n",
        test_code="assert f() == 1\n",
        entry_point="f",
    )
    assert isinstance(result.passed, bool)
    assert isinstance(result.timed_out, bool)
