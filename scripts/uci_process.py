#!/usr/bin/env python3
"""Buffered-safe subprocess transport for UCI engines.

A dedicated reader thread continuously drains stdout into a Queue. Do not mix
selectors with TextIOWrapper.readline(): readline may prefetch several lines,
leaving the selector waiting even though complete lines are already buffered.
"""
from __future__ import annotations

import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Sequence


class UciProcess:
    def __init__(self, command: Sequence[str] | str | Path):
        if isinstance(command, (str, Path)):
            argv = [str(command)]
        else:
            argv = [str(part) for part in command]
        if not argv:
            raise ValueError("comando do engine vazio")
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if self.proc.stdin is None or self.proc.stdout is None:
            self.proc.kill()
            raise RuntimeError("não foi possível abrir os pipes do engine")
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._drain_stdout, name="uci-stdout-reader", daemon=True)
        self._reader.start()

    def _drain_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for raw in self.proc.stdout:
                self._lines.put(raw.rstrip("\r\n"))
        finally:
            self._lines.put(None)

    def send(self, line: str) -> None:
        if self.proc.poll() is not None:
            raise RuntimeError(f"engine já terminou (código {self.proc.returncode}) ao enviar {line!r}")
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"falha ao enviar comando UCI {line!r}") from exc

    def until(
        self,
        predicate: Callable[[str], bool],
        timeout: float,
        description: str = "resposta UCI",
    ) -> list[str]:
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timeout esperando {description}; linhas recentes={lines[-20:]!r}")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(f"timeout esperando {description}; linhas recentes={lines[-20:]!r}") from exc
            if line is None:
                code = self.proc.poll()
                raise RuntimeError(
                    f"engine encerrou antes de {description} (código {code}); linhas={lines[-20:]!r}"
                )
            lines.append(line)
            if predicate(line):
                return lines

    def close(self, timeout: float = 3.0) -> None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=timeout)
            except (BrokenPipeError, RuntimeError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait(timeout=timeout)
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._reader.join(timeout=1.0)
