"""Comprehensive unit and integration tests for the COE101 Vole simulator."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import vole  # noqa: E402
from cpu import CPU  # noqa: E402
from float8 import FloatOverflowError, float8_add, float8_to_float  # noqa: E402
from memory import Memory  # noqa: E402


def run_program(lines: list[str], start_pc: int = 0, trace: bool = False, max_steps: int = 1000):
    mem = Memory()
    errors = mem.load_lines(lines)
    assert not errors, f"Unexpected parse errors: {errors}"
    cpu = CPU(mem)
    return cpu.run(start_pc=start_pc, trace=trace, max_steps=max_steps), mem


class TestFloat8(unittest.TestCase):
    def test_float8_decode_brookshear_examples(self) -> None:
        self.assertEqual(float8_to_float(0x00), 0.0)
        self.assertEqual(float8_to_float(0x80), 0.0)
        self.assertEqual(float8_to_float(0x48), 0.5)
        self.assertEqual(float8_to_float(0x6B), 2.75)
        self.assertEqual(float8_to_float(0x3C), 0.375)
        self.assertEqual(float8_to_float(0xC8), -0.5)
        self.assertEqual(float8_to_float(0x7F), 7.5)

    def test_float8_add_normal_cases(self) -> None:
        # 0.75 (0x4C) + 0.75 (0x4C) = 1.5 (0x5C)
        self.assertEqual(float8_add(0x4C, 0x4C), 0x5C)
        # 2.75 (0x6B) + (-0.5) (0xC8) = 2.25 (0x69)
        self.assertEqual(float8_add(0x6B, 0xC8), 0x69)
        # 1.5 (0x5C) + (-1.5) (0xDC) = 0 (0x00)
        self.assertEqual(float8_add(0x5C, 0xDC), 0x00)

    def test_float8_add_truncates_never_rounds(self) -> None:
        # 0x49 = 0.1001 * 2^0 = 9/16; 0x0C = 0.1100 * 2^-4 = 12/256
        # Exact sum = (144 + 12)/256 = 156/256 = 0.10011100_2 * 2^0
        # Truncated to 4 bits -> 0.1001 * 2^0 = 0x49 (must NOT round up to 0x4A)
        self.assertEqual(float8_add(0x49, 0x0C), 0x49)

    def test_float8_add_underflow_returns_zero(self) -> None:
        # 0.1001 * 2^-4 (0x09) + (-0.1000 * 2^-4) (0x88) = 0.0001 * 2^-4 = 0.1000 * 2^-7
        # exp = -7 < -4 -> 0x00
        self.assertEqual(float8_add(0x09, 0x88), 0x00)

    def test_float8_add_overflow_raises(self) -> None:
        # 7.5 (0x7F) + 4.0 (0x78) -> exp = 4 > 3 -> FloatOverflowError
        with self.assertRaises(FloatOverflowError):
            float8_add(0x7F, 0x78)


class TestMemoryLoader(unittest.TestCase):
    def test_valid_loading_and_comments(self) -> None:
        mem = Memory()
        errors = mem.load_lines([
            "; comment only",
            "   ",
            "00: 20FF ; load FF into R0",
            "02: AB",
        ])
        self.assertEqual(errors, [])
        self.assertEqual(mem.read(0x00), 0x20)
        self.assertEqual(mem.read(0x01), 0xFF)
        self.assertEqual(mem.read(0x02), 0xAB)

    def test_lists_all_invalid_lines_with_line_numbers(self) -> None:
        sample = Path(__file__).resolve().parent / "sample_invalid.txt"
        mem = Memory()
        errors = mem.load_file(sample)
        self.assertEqual([e.line_no for e in errors], [3, 4, 5, 6])


class TestCPUInstructions(unittest.TestCase):
    def test_fetch_pc_plus_2_before_execute_jump_to_self(self) -> None:
        # B000 at 00: PC becomes 02 before execute, then B000 sets PC=00.
        # Hits 1000 step limit while looping at PC=00.
        res, _ = run_program(["00: B000"], trace=True)
        self.assertEqual(res.stop_reason, "STEP LIMIT REACHED")
        self.assertEqual(res.steps, 1000)
        self.assertEqual(res.trace[0].pc, 0x00)
        self.assertEqual(res.trace[1].pc, 0x00)

    def test_op0_invalid_instruction(self) -> None:
        res, _ = run_program([
            "00: 2001",
            "02: 0000",
        ])
        self.assertEqual(res.stop_reason, "INVALID INSTRUCTION at PC=02")
        self.assertEqual(res.pc, 0x04)

    def test_opcode_c_halts_regardless_of_operand(self) -> None:
        res, _ = run_program(["00: CABC"])
        self.assertEqual(res.stop_reason, "HALT")
        self.assertEqual(res.steps, 1)

    def test_load_store_move_and_self_modifying_code(self) -> None:
        # Store C000 into 06/07 using op-code 3 to overwrite an invalid 0000 before executing it
        res, mem = run_program([
            "00: 21C0",  # R1 = C0
            "02: 3106",  # MEM[06] = C0
            "04: 4012",  # MOVE R1 -> R2 (R2 = C0)
            "06: 0000",  # overwritten to C000 before fetch!
            "08: 1306",  # unreachable
        ])
        self.assertEqual(res.stop_reason, "HALT")
        self.assertEqual(res.registers[2], 0xC0)
        self.assertEqual(mem.read(0x06), 0xC0)
        self.assertEqual(res.changed_memory, [(0x06, 0xC0)])

    def test_signed_add_and_overflow_trace_does_not_stop(self) -> None:
        res, _ = run_program([
            "00: 217F",  # R1 = +127
            "02: 2201",  # R2 = +1
            "04: 5312",  # R3 = -128 (0x80), signed overflow
            "06: 24FF",  # R4 = -1
            "08: 5542",  # R5 = 0x00, no signed overflow
            "0A: C000",
        ], trace=True)
        self.assertEqual(res.stop_reason, "HALT")
        self.assertEqual(res.registers[3], 0x80)
        self.assertEqual(res.registers[5], 0x00)
        self.assertIn("OVERFLOW", res.trace[2].changes)
        self.assertNotIn("OVERFLOW", res.trace[4].changes)

    def test_float_overflow_stops_execution(self) -> None:
        res, _ = run_program([
            "00: 217F",  # 7.5
            "02: 2278",  # 4.0
            "04: 6312",  # FLOAT OVERFLOW
            "06: C000",
        ])
        self.assertEqual(res.stop_reason, "FLOAT OVERFLOW")
        self.assertEqual(res.steps, 3)

    def test_bitwise_and_rotate(self) -> None:
        res, _ = run_program([
            "00: 21A5",  # 1010_0101
            "02: 220F",  # 0000_1111
            "04: 7312",  # OR  -> AF
            "06: 8412",  # AND -> 05
            "08: 9512",  # XOR -> AA
            "0A: A101",  # ROR A5 by 1 -> D2 (1101_0010)
            "0C: A208",  # ROR 0F by 8 -> 0F
            "0E: C000",
        ])
        self.assertEqual(res.registers[3], 0xAF)
        self.assertEqual(res.registers[4], 0x05)
        self.assertEqual(res.registers[5], 0xAA)
        self.assertEqual(res.registers[1], 0xD2)
        self.assertEqual(res.registers[2], 0x0F)

    def test_indirect_d_e_and_output_f_modes(self) -> None:
        res, mem = run_program([
            "00: 2140",  # R1 = 40
            "02: 22FE",  # R2 = FE (-2)
            "04: E021",  # MEM[R1=40] = R2 (FE)
            "06: D031",  # R3 = MEM[R1=40] (FE)
            "08: F300",  # hex: FE
            "0A: F301",  # signed dec: -2
            "0C: 2441",  # R4 = 41 ('A')
            "0E: F402",  # ASCII: A
            "10: 256B",  # R5 = 6B (2.75)
            "12: F503",  # float: 2.75
            "14: C000",
        ])
        self.assertEqual(res.stop_reason, "HALT")
        self.assertEqual(mem.read(0x40), 0xFE)
        self.assertEqual(res.registers[3], 0xFE)
        self.assertEqual(res.outputs, ["FE", "-2", "A", "2.75"])

    def test_step_limit_boundary(self) -> None:
        # 999 NOP-like instructions (2000) + C000 on step 1000 should HALT cleanly.
        lines = [f"{2 * i:02X}: 2000" for i in range(10)]
        # Test exact max_steps=10 boundary via CPU.run
        lines.append("14: C000")  # step 11
        res_limit, _ = run_program(lines, max_steps=10)
        self.assertEqual(res_limit.stop_reason, "STEP LIMIT REACHED")
        self.assertEqual(res_limit.steps, 10)

        res_halt, _ = run_program(lines, max_steps=11)
        self.assertEqual(res_halt.stop_reason, "HALT")
        self.assertEqual(res_halt.steps, 11)

    def test_pc_wraps_around_ff_boundary(self) -> None:
        res, _ = run_program([
            "FE: 2142",
            "00: C000",
        ], start_pc=0xFE)
        self.assertEqual(res.stop_reason, "HALT")
        self.assertEqual(res.registers[1], 0x42)
        self.assertEqual(res.pc, 0x02)


class TestCLIIntegration(unittest.TestCase):
    def test_cli_sample_add_loop_with_trace_and_order(self) -> None:
        sample = Path(__file__).resolve().parent / "sample_add_loop.txt"
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            code = vole.main([str(sample), "--trace"])

        self.assertEqual(code, 0)
        self.assertEqual(stderr_buf.getvalue(), "")
        out = stdout_buf.getvalue()
        idx_output = out.index("=== OUTPUT ===")
        idx_trace = out.index("=== TRACE ===")
        idx_final = out.index("=== FINAL STATE ===")
        self.assertTrue(idx_output < idx_trace < idx_final)
        self.assertIn("1C\n28\n!", out)
        self.assertIn("60: 1C", out)
        self.assertIn("Stop Reason: HALT", out)

    def test_cli_sample_float8_without_trace(self) -> None:
        sample = Path(__file__).resolve().parent / "sample_float8.txt"
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            code = vole.main([str(sample)])
        self.assertEqual(code, 0)
        out = stdout_buf.getvalue()
        self.assertNotIn("=== TRACE ===", out)
        self.assertIn("1.5\n1.0\n0F", out)

    def test_cli_start_address(self) -> None:
        sample = Path(__file__).resolve().parent / "sample_add_loop.txt"
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            code = vole.main([str(sample), "--start", "20"])
        self.assertEqual(code, 0)
        self.assertIn("PC: 22  (IR: C000, Steps: 1)", stdout_buf.getvalue())

    def test_cli_invalid_lines_reports_all_without_crashing(self) -> None:
        sample = Path(__file__).resolve().parent / "sample_invalid.txt"
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            code = vole.main([str(sample)])
        self.assertEqual(code, 1)
        self.assertEqual(stdout_buf.getvalue(), "")
        err = stderr_buf.getvalue()
        for line_no in (3, 4, 5, 6):
            self.assertIn(f"Line {line_no}:", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)

