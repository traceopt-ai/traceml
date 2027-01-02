"""Regression coverage for graceful launcher-owned aggregator shutdown."""

import subprocess
import sys
from unittest.mock import Mock

from traceml_ai.launcher import process


def test_windows_aggregator_shutdown_closes_watchdog_pipe(monkeypatch):
    # Exercise the actual watchdog with a child that records successful EOF.
    child = subprocess.Popen(
        [sys.executable, "-c", (
            "import sys\n"
            "from traceml_ai.aggregator.aggregator_main import _wait_for_launcher_eof\n"
            "try: _wait_for_launcher_eof(sys.stdin.fileno())\n"
            "except BrokenPipeError: pass\n"
        )],
        stdin=subprocess.PIPE,
    )
    monkeypatch.setattr(process, "_IS_WINDOWS", True)
    kill = Mock()
    monkeypatch.setattr(process, "_taskkill_tree", kill)
    try:
        process.terminate_process_group(child, timeout_sec=15, graceful_stdin=True)
        assert child.returncode == 0
        kill.assert_not_called()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_windows_aggregator_falls_back_when_eof_does_not_stop_it(monkeypatch):
    child = Mock(pid=123)
    child.poll.return_value = None
    child.wait.side_effect = [subprocess.TimeoutExpired("aggregator", 1), 0]
    kill = Mock(return_value=True)
    monkeypatch.setattr(process, "_IS_WINDOWS", True)
    monkeypatch.setattr(process, "_taskkill_tree", kill)

    process.terminate_process_group(child, timeout_sec=1, graceful_stdin=True)

    child.stdin.close.assert_called_once()
    kill.assert_called_once_with(123, force=True)
    assert child.wait.call_count == 2


def test_watchdog_stderr_preserves_diagnostics_until_pipe_breaks():
    from io import StringIO
    from traceml_ai.aggregator.aggregator_main import _PipeSafeStderr

    class Reader(StringIO):
        broken = False

        def write(self, text):
            if self.broken:
                raise BrokenPipeError()
            return super().write(text)

    reader = Reader()
    stream = _PipeSafeStderr(reader)
    stream.write("finalizing")
    stream.flush()
    assert reader.getvalue() == "finalizing"
    reader.broken = True
    stream.write("after close")
    assert stream.stream is not reader
    stream.stream.close()
