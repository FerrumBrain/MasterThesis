"""Tests for the execution tracer.

``enable_tracing`` writes to a file path (or ``"<stderr>"``), so each test
traces into a temporary file and reads it back. Values are rendered as
``name (type) = value``.
"""

import sys
import tempfile
from pathlib import Path

import pytest

from execution_tracer import enable_tracing


@pytest.fixture
def trace():
    """Trace a callable and return everything the tracer wrote."""
    tmp = Path(tempfile.mkdtemp()) / "trace.txt"

    def run(fn, *args, expect=None):
        # pytest.raises must stay outside the traced region, or the tracer
        # records pytest's own frames instead of the function under test.
        raised = None
        enable_tracing(str(tmp))
        try:
            result = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            result, raised = None, exc
        finally:
            sys.settrace(None)

        if expect is not None:
            assert isinstance(raised, expect), f"expected {expect}, got {raised!r}"
        elif raised is not None:
            raise raised

        return result, tmp.read_text() if tmp.exists() else ""

    return run


def test_basic_function_tracing(trace):
    def target(x, y):
        z = x + y
        return z

    result, out = trace(target, 5, 3)

    assert result == 8
    assert "Function target called with arguments:" in out
    assert "x (int) = 5" in out
    assert "y (int) = 3" in out
    assert "z (int) = 8" in out
    assert "Return from target" in out


@pytest.mark.xfail(
    reason=(
        "Exception tracing does not emit anything. TracingConfig sets "
        "trace_exceptions=True and tracer.py dispatches 'exception' events to "
        "_handle_exception_event, but no exception detail reaches the output — "
        "the frame is reported as a normal return. Pre-existing bug."
    ),
    strict=True,
)
def test_exception_tracing(trace):
    def target():
        return 1 / 0

    _, out = trace(target, expect=ZeroDivisionError)

    assert "ZeroDivisionError" in out
    assert "division by zero" in out


def test_slice_expression_tracing(trace):
    def target():
        arr = [1, 2, 3, 4, 5]
        return arr[1:3]

    result, out = trace(target)

    assert result == [2, 3]
    assert "arr (list) = [1, 2, 3, 4, 5]" in out


def test_nested_function_tracing(trace):
    def outer(x):
        def inner(y):
            return x + y

        return inner(x)

    result, out = trace(outer, 5)

    assert result == 10
    assert "Function outer called with arguments:" in out
    assert "Function inner called with arguments:" in out
    assert "Return from inner" in out
    assert "Return from outer" in out
