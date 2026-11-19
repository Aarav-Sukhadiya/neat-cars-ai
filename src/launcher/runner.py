"""Run training or a track tool as a separate process and collect its output.

Training runs exactly as from the command line (``python main.py ...``). Output is read
on a background thread: plain lines are kept (the last ``max_lines``), and the headless
dashboard, which redraws the terminal with an ANSI clear code, is kept as its latest
complete screen. :meth:`Runner.stop` sends Ctrl+C (SIGINT), so training saves the best
brain before it exits, and kills the process if it hasn't stopped after a timeout.
"""

import codecs
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from typing import List, Optional

_CLEAR = "\033[H\033[2J\033[3J"


class Runner:
    def __init__(self, max_lines: int = 400):
        self.proc: Optional[subprocess.Popen] = None
        self.lines = deque(maxlen=max_lines)
        self.screen: List[str] = []          # latest full dashboard screen (headless training)
        self.label = ""
        self.started = 0.0
        self.returncode: Optional[int] = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, argv: List[str], label: str, cwd: Optional[str] = None) -> None:
        if self.running:
            raise RuntimeError(f"'{self.label}' is still running")
        self.lines.clear()
        self.screen = []
        self.label, self.started, self.returncode = label, time.time(), None
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, bufsize=0, **kwargs)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc) -> None:
        """Split the output into plain lines and dashboard screens (each starts with a clear)."""
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        fd = proc.stdout.fileno()
        pending = ""
        while True:
            data = os.read(fd, 65536)
            if not data:
                break
            pending += decoder.decode(data)
            pending = self._consume(pending)
        pending += decoder.decode(b"", final=True)
        if pending.startswith(_CLEAR):                 # the last screen (plus anything after it)
            self._set_screen(pending[len(_CLEAR):])
        elif pending:
            self._add_lines(pending)
        self.returncode = proc.wait()

    def _consume(self, pending: str) -> str:
        """Take everything complete out of ``pending``; return the incomplete rest."""
        if _CLEAR in pending:
            parts = pending.split(_CLEAR)
            if parts[0]:
                self._add_lines(parts[0])
            for screen in parts[1:-1]:                 # each followed by another clear: complete
                self._set_screen(screen)
            return _CLEAR + parts[-1]
        if pending.startswith(_CLEAR):
            return pending                             # a screen still being written
        *lines, rest = pending.split("\n")
        if lines:
            self._add_lines("\n".join(lines))
        return rest

    def _add_lines(self, text: str) -> None:
        with self._lock:
            self.lines.extend(line for line in text.replace("\r", "").split("\n") if line.strip())

    def _set_screen(self, text: str) -> None:
        if text.strip():
            with self._lock:
                self.screen = text.rstrip("\n").split("\n")

    def output(self, n: int) -> List[str]:
        """What to show: the latest dashboard screen if there is one, else the last ``n`` lines."""
        with self._lock:
            if self.screen:
                return list(self.screen)[-n:]
            return list(self.lines)[-n:]

    def stop(self, timeout: float = 15.0) -> None:
        """Ask the process to stop like Ctrl+C would (training saves its best brain), and kill
        it if it is still running after ``timeout`` seconds (from a background thread)."""
        if not self.running:
            return
        proc = self.proc
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.send_signal(signal.SIGINT)

        def reap():
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
        threading.Thread(target=reap, daemon=True).start()

    def elapsed(self) -> float:
        return time.time() - self.started if self.started else 0.0


def python() -> str:
    return sys.executable
