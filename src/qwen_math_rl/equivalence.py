"""Math-Verify equivalence checks in a child process that can be killed.

Math-Verify 0.9.0 bounds `parse` and `verify` with `signal.alarm`: whole
seconds, main thread only, and a timeout is logged and returned as a plain
`False` or `[]`, so a caller cannot tell a timeout from a wrong answer. Here
each check runs in a persistent spawned worker; if it does not answer within
`timeout_seconds`, the worker is killed, the check reports `TIMEOUT`, and the
next check starts a fresh worker. Start-up (importing SymPy and one warm-up
comparison per parse mode) is waited for separately, so it never counts
against a check.
"""

import logging
import os
import subprocess
import sys
from enum import StrEnum
from multiprocessing.connection import Connection
from types import TracebackType
from typing import Final, Self

from math_verify import parse, verify

LOGGER = logging.getLogger(__name__)
SHUTDOWN: Final = None
READY: Final = "ready"
STARTUP_TIMEOUT_SECONDS: Final = 120.0
WARM_UP_PAIR: Final = ("18", "\\frac{36}{2}")


class Equivalence(StrEnum):
    """Outcome of one equivalence check."""

    EQUAL = "equal"
    DIFFERENT = "different"
    TIMEOUT = "timeout"


class ParseMode(StrEnum):
    """How the two strings are handed to Math-Verify.

    `DEFAULTS` passes the gold string and the full response to `parse` with
    every Math-Verify default, as a user of the library would. `ANSWER` wraps
    both in `$...$` so they are read as one LaTeX expression each, and turns
    Math-Verify's own signal timeouts off so the worker timeout is the only one.
    """

    DEFAULTS = "defaults"
    ANSWER = "answer"


def compare(mode: ParseMode, gold: str, target: str) -> bool:
    """Run Math-Verify on one pair inside the worker process."""
    if mode is ParseMode.DEFAULTS:
        return bool(verify(parse(gold), parse(target)))
    return bool(
        verify(
            parse(f"${gold}$", parsing_timeout=None),
            parse(f"${target}$", parsing_timeout=None),
            timeout_seconds=None,
        )
    )


def warm_up() -> None:
    """Run one comparison per parse mode so lazy initialisation happens before `READY`.

    The first comparison in a fresh process pays Math-Verify's lazy
    initialisation: 1.2 s and 5.3 s in two runs at a load average of 17,
    against under 50 ms for the checks after it. Without this, the first check
    after every restart is charged that cost and can be reported as a spurious
    timeout.
    """
    for mode in ParseMode:
        compare(mode, WARM_UP_PAIR[0], WARM_UP_PAIR[1])


def serve(requests: Connection, replies: Connection) -> None:
    """Answer `(mode, gold, target)` requests until the shutdown sentinel arrives."""
    while (request := requests.recv()) is not SHUTDOWN:
        mode, gold, target = request
        replies.send(compare(ParseMode(mode), gold, target))


def worker_main() -> None:
    """Entry point of the worker process: `python -m qwen_math_rl.equivalence READ_FD WRITE_FD`."""
    read_fd, write_fd = (int(argument) for argument in sys.argv[1:3])
    replies = Connection(write_fd, readable=False)
    logging.getLogger("math_verify").setLevel(logging.ERROR)
    warm_up()
    replies.send(READY)
    serve(Connection(read_fd, writable=False), replies)


class MathVerifyWorker:
    """A Math-Verify process with a hard per-check timeout.

    Use as a context manager so the process is shut down. The process starts on
    the first check, so a run that never needs symbolic equivalence never spawns it.
    """

    def __init__(self, timeout_seconds: float) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds
        self.timeouts = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._requests: Connection | None = None
        self._replies: Connection | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def check(self, mode: ParseMode, gold: str, target: str) -> Equivalence:
        """Compare `target` against `gold`; count and report a timeout as `TIMEOUT`."""
        requests, replies = self._ensure_started()
        requests.send((mode.value, gold, target))
        if not replies.poll(self.timeout_seconds):
            self._kill()
            self.timeouts += 1
            LOGGER.warning("equivalence check exceeded %.1f s", self.timeout_seconds)
            return Equivalence.TIMEOUT
        return Equivalence.EQUAL if replies.recv() else Equivalence.DIFFERENT

    def close(self) -> None:
        """Stop the worker process if it is running."""
        if self._requests is not None and self._process is not None:
            self._requests.send(SHUTDOWN)
            try:
                self._process.wait(self.timeout_seconds)
            except subprocess.TimeoutExpired:
                LOGGER.warning("equivalence worker did not stop; killing it")
        self._kill()

    def _ensure_started(self) -> tuple[Connection, Connection]:
        if self._requests is not None and self._replies is not None:
            return self._requests, self._replies
        child_reads, parent_writes = os.pipe()
        parent_reads, child_writes = os.pipe()
        self._process = subprocess.Popen(
            [sys.executable, "-m", __name__, str(child_reads), str(child_writes)],
            pass_fds=(child_reads, child_writes),
        )
        os.close(child_reads)
        os.close(child_writes)
        self._requests = Connection(parent_writes, readable=False)
        self._replies = Connection(parent_reads, writable=False)
        if not self._replies.poll(STARTUP_TIMEOUT_SECONDS) or self._replies.recv() != READY:
            self._kill()
            raise RuntimeError(f"equivalence worker did not start in {STARTUP_TIMEOUT_SECONDS} s")
        return self._requests, self._replies

    def _kill(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        for connection in (self._requests, self._replies):
            if connection is not None:
                connection.close()
        self._process = None
        self._requests = None
        self._replies = None


if __name__ == "__main__":
    worker_main()
