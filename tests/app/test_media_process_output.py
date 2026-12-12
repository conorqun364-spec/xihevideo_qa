import os
import subprocess
import sys
import tempfile
import time
from threading import Event

import pytest

from xihevideo_causal_qa.app.media import MediaError, MediaProcessor
from xihevideo_causal_qa.app.preprocessing_adapter import run_process
from xihevideo_causal_qa.app.settings import Settings


@pytest.fixture(params=["preprocessing", "media"])
def runner_name(request):
    return request.param


@pytest.fixture
def children(monkeypatch):
    real_popen = subprocess.Popen
    processes = []

    def tracked_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", tracked_popen)
    yield processes
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)


def _run(runner_name, command):
    if runner_name == "preprocessing":
        return run_process(command, timeout=3, cancel_event=Event())
    return MediaProcessor(Settings())._run(command, deadline=time.monotonic() + 3)


class _ChildOwnedOutput:
    def __init__(self, stream, children):
        self.stream = stream
        self.children = children

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stream.__exit__(*args)

    def fileno(self):
        return self.stream.fileno()

    def _assert_child_finished(self, operation):
        assert all(child.poll() is not None for child in self.children), (
            f"parent {operation} on child-owned output"
        )

    def tell(self):
        self._assert_child_finished("tell")
        return self.stream.tell()

    def seek(self, *args):
        self._assert_child_finished("seek")
        return self.stream.seek(*args)

    def read(self, *args):
        self._assert_child_finished("read")
        return self.stream.read(*args)


def test_output_polling_does_not_seek_or_tell_while_child_runs(
    runner_name, monkeypatch, children
):
    real_temporary_file = tempfile.TemporaryFile
    real_fstat = os.fstat
    streams = []
    actively_polled = set()

    def guarded_temporary_file(*args, **kwargs):
        stream = _ChildOwnedOutput(real_temporary_file(*args, **kwargs), children)
        streams.append(stream)
        return stream

    def tracked_fstat(fd):
        if any(child.poll() is None for child in children):
            actively_polled.add(fd)
        return real_fstat(fd)

    monkeypatch.setattr(tempfile, "TemporaryFile", guarded_temporary_file)
    monkeypatch.setattr(os, "fstat", tracked_fstat)
    result = _run(runner_name, [sys.executable, "-c", (
        "import os, time; "
        "os.write(1, b'out-before\\n'); os.write(2, b'err-before\\n'); "
        "time.sleep(0.2); "
        "os.write(1, b'out-after\\n'); os.write(2, b'err-after\\n')"
    )])

    assert len(streams) == 2
    assert len(actively_polled) == 2
    assert len(children) == 1 and children[0].returncode == 0
    if runner_name == "preprocessing":
        assert result.returncode == 0
        assert result.stdout == b"out-before\nout-after\n"
        assert result.stderr == b"err-before\nerr-after\n"
    else:
        assert result == b"out-before\nout-after\n"


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_output_size_limit_is_enforced_even_when_file_offset_is_zero(
    runner_name, stream, children
):
    limits = {"preprocessing": (64, 2), "media": (32, 1)}
    fd = 1 if stream == "stdout" else 2
    limit = limits[runner_name][fd - 1] * 1024 * 1024
    error = ValueError if runner_name == "preprocessing" else MediaError
    code = "media_process_output_limit" if runner_name == "preprocessing" else "process_output_limit"
    # Extending the file leaves its shared offset at zero, so tell() misses it.
    command = [sys.executable, "-c", (
        "import os, sys, time; "
        "fd, size = map(int, sys.argv[1:]); "
        "os.ftruncate(fd, size); "
        "assert os.lseek(fd, 0, os.SEEK_CUR) == 0; "
        "time.sleep(10)"
    ), str(fd), str(limit + 1)]

    with pytest.raises(error, match=code):
        _run(runner_name, command)

    assert len(children) == 1
    assert children[0].poll() is not None
    assert children[0].returncode != 0
