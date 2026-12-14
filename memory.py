"""256-byte shared memory and program loader for the COE101 Vole Machine Simulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

HEX_CHARS = frozenset("0123456789abcdefABCDEF")


@dataclass(frozen=True)
class MemoryParseError:
    """Represents a single invalid line encountered while loading a program."""

    line_no: int
    line: str
    reason: str

    def format(self) -> str:
        return f"Line {self.line_no}: {self.reason} -> {self.line!r}"


def _is_hex(text: str) -> bool:
    return bool(text) and all(ch in HEX_CHARS for ch in text)


def parse_program_lines(
    lines: Iterable[str],
) -> tuple[list[tuple[int, list[int]]], list[MemoryParseError]]:
    """Parse ADDRESS: VALUE lines with optional ';' comments.

    Validates every line and collects all MemoryParseError entries without
    raising or stopping on the first error.
    """
    writes: list[tuple[int, list[int]]] = []
    errors: list[MemoryParseError] = []

    for line_no, raw_line in enumerate(lines, start=1):
        stripped_raw = raw_line.rstrip("\r\n")
        code_part = stripped_raw.split(";", 1)[0].strip()
        if not code_part:
            continue

        if ":" not in code_part:
            errors.append(
                MemoryParseError(line_no, stripped_raw, "missing ':' separator")
            )
            continue

        addr_part, val_part = code_part.split(":", 1)
        if ":" in val_part:
            errors.append(
                MemoryParseError(line_no, stripped_raw, "multiple ':' separators")
            )
            continue

        addr_str = addr_part.strip()
        val_str = val_part.strip()

        if not _is_hex(addr_str) or len(addr_str) > 2:
            errors.append(
                MemoryParseError(
                    line_no,
                    stripped_raw,
                    f"invalid address {addr_str!r} (expected 1-2 hex digits 00-FF)",
                )
            )
            continue

        addr = int(addr_str, 16)
        if not (0 <= addr <= 0xFF):
            errors.append(
                MemoryParseError(
                    line_no,
                    stripped_raw,
                    f"address {addr_str!r} out of range 00-FF",
                )
            )
            continue

        if not _is_hex(val_str) or len(val_str) not in (2, 4):
            errors.append(
                MemoryParseError(
                    line_no,
                    stripped_raw,
                    f"invalid value {val_str!r} (expected 2 or 4 hex digits)",
                )
            )
            continue

        if len(val_str) == 2:
            writes.append((addr, [int(val_str, 16)]))
        else:
            if addr >= 0xFF:
                errors.append(
                    MemoryParseError(
                        line_no,
                        stripped_raw,
                        f"2-byte instruction at address {addr:02X} exceeds memory bound FF",
                    )
                )
                continue
            hi = int(val_str[:2], 16)
            lo = int(val_str[2:], 16)
            writes.append((addr, [hi, lo]))

    return writes, errors


class Memory:
    """256-byte shared instruction and data memory (addresses 00-FF)."""

    CELL_COUNT = 256

    def __init__(self) -> None:
        self._cells: list[int] = [0] * self.CELL_COUNT
        self._initial: list[int] = [0] * self.CELL_COUNT

    def clear(self) -> None:
        """Reset all 256 memory cells and initial snapshot to 0."""
        self._cells = [0] * self.CELL_COUNT
        self._initial = [0] * self.CELL_COUNT

    def read(self, addr: int) -> int:
        """Read 1 byte from address (masked to 00-FF)."""
        return self._cells[addr & 0xFF]

    def write(self, addr: int, value: int) -> None:
        """Write 1 byte to address (masked to 00-FF and 00-FF)."""
        self._cells[addr & 0xFF] = value & 0xFF

    def read_word(self, addr: int) -> int:
        """Read 2 big-endian bytes starting at addr (wrapping at FF -> 00)."""
        hi = self.read(addr)
        lo = self.read((addr + 1) & 0xFF)
        return (hi << 8) | lo

    def snapshot_initial(self) -> None:
        """Capture current memory contents as the baseline for changed-cell tracking."""
        self._initial = self._cells.copy()

    def changed_cells(self) -> list[tuple[int, int]]:
        """Return sorted (addr, value) pairs for every cell whose value changed."""
        return [
            (addr, val)
            for addr, val in enumerate(self._cells)
            if val != self._initial[addr]
        ]

    def load_lines(self, lines: Iterable[str]) -> list[MemoryParseError]:
        """Validate and load program lines into memory.

        If any line is invalid, memory is left unchanged and all errors are returned.
        """
        writes, errors = parse_program_lines(lines)
        if errors:
            return errors

        self.clear()
        for addr, data_bytes in writes:
            for offset, byte_val in enumerate(data_bytes):
                self._cells[(addr + offset) & 0xFF] = byte_val
        self.snapshot_initial()
        return []

    def load_file(self, path: str | Path) -> list[MemoryParseError]:
        """Validate and load a program text file into memory."""
        text = Path(path).read_text(encoding="utf-8")
        return self.load_lines(text.splitlines())

