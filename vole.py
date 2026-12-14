"""CLI entry point for the COE101 Vole Machine Simulator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cpu import CPU, ExecutionResult
from memory import HEX_CHARS, Memory


def parse_start_address(raw: str) -> int:
    """Validate and parse --start XY as an 8-bit hex address (00-FF)."""
    text = raw.strip()
    if not text or len(text) > 2 or not all(ch in HEX_CHARS for ch in text):
        raise ValueError(f"Invalid --start address {raw!r}: expected 1-2 hex digits (00-FF).")
    return int(text, 16) & 0xFF


def format_result(result: ExecutionResult, show_trace: bool = False) -> str:
    """Format OUTPUT, optional TRACE, and FINAL STATE in required order."""
    sections: list[str] = []

    # 1) OUTPUT
    out_lines = ["=== OUTPUT ==="]
    if result.outputs:
        out_lines.extend(result.outputs)
    else:
        out_lines.append("(none)")
    sections.append("\n".join(out_lines))

    # 2) TRACE (only with --trace)
    if show_trace:
        trace_lines = ["=== TRACE ==="]
        if result.trace:
            for entry in result.trace:
                trace_lines.append(
                    f"Step {entry.step:>4} | PC={entry.pc:02X} | IR={entry.ir:04X} | "
                    f"{entry.disassembly:<22} | {entry.changes}"
                )
        else:
            trace_lines.append("(none)")
        sections.append("\n".join(trace_lines))

    # 3) FINAL STATE
    state_lines = [
        "=== FINAL STATE ===",
        f"Stop Reason: {result.stop_reason}",
        f"PC: {result.pc:02X}  (IR: {result.ir:04X}, Steps: {result.steps})",
        "Registers:",
        "  " + "  ".join(f"R{i:X}={result.registers[i]:02X}" for i in range(8)),
        "  " + "  ".join(f"R{i:X}={result.registers[i]:02X}" for i in range(8, 16)),
        "Changed Memory:",
    ]
    if result.changed_memory:
        for addr, val in result.changed_memory:
            state_lines.append(f"  {addr:02X}: {val:02X}")
    else:
        state_lines.append("  (none)")
    sections.append("\n".join(state_lines))

    return "\n\n".join(sections)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vole.py",
        description="COE101 Vole Machine Simulator (Brookshear Appendix C + D, E, F)",
    )
    parser.add_argument("program", help="Path to the Vole program text file")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print step-by-step execution trace",
    )
    parser.add_argument(
        "--start",
        default="00",
        metavar="XY",
        help="Starting PC address in hex (00-FF, default: 00)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        start_pc = parse_start_address(args.start)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    program_path = Path(args.program)
    if not program_path.is_file():
        print(f"Error: Program file not found: {program_path}", file=sys.stderr)
        return 1

    memory = Memory()
    errors = memory.load_file(program_path)
    if errors:
        print(f"Found {len(errors)} invalid line(s) in {program_path}:", file=sys.stderr)
        for err in errors:
            print(f"  {err.format()}", file=sys.stderr)
        return 1

    cpu = CPU(memory)
    result = cpu.run(start_pc=start_pc, trace=args.trace)
    print(format_result(result, show_trace=args.trace))
    return 0


if __name__ == "__main__":
    sys.exit(main())

