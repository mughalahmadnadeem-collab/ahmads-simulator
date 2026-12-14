"""CPU execution engine, disassembler, and trace/result models for the Vole simulator."""

from __future__ import annotations

from dataclasses import dataclass

from float8 import FloatOverflowError, float8_add, float8_to_float
from memory import Memory


def to_signed8(byte: int) -> int:
    """Interpret an unsigned 8-bit integer (0..255) as signed two's complement (-128..127)."""
    b = byte & 0xFF
    return b - 256 if b >= 128 else b


def format_float8_value(byte: int) -> str:
    """Format an 8-bit float's decimal value cleanly without '-0.0'."""
    val = float8_to_float(byte)
    if val == 0.0:
        return "0.0"
    return str(val)


def disassemble(ir: int) -> str:
    """Return a human-readable mnemonic for a 16-bit Vole instruction."""
    word = ir & 0xFFFF
    op = (word >> 12) & 0xF
    r = (word >> 8) & 0xF
    s = (word >> 4) & 0xF
    t = word & 0xF
    xy = word & 0xFF

    if op == 0x0:
        return f"INVALID {word:04X}"
    if op == 0x1:
        return f"LOAD R{r:X}, [{xy:02X}]"
    if op == 0x2:
        return f"LOAD R{r:X}, #{xy:02X}"
    if op == 0x3:
        return f"STORE R{r:X}, [{xy:02X}]"
    if op == 0x4:
        return f"MOVE R{s:X} -> R{t:X}"
    if op == 0x5:
        return f"ADD R{r:X}, R{s:X}, R{t:X}"
    if op == 0x6:
        return f"ADDF R{r:X}, R{s:X}, R{t:X}"
    if op == 0x7:
        return f"OR R{r:X}, R{s:X}, R{t:X}"
    if op == 0x8:
        return f"AND R{r:X}, R{s:X}, R{t:X}"
    if op == 0x9:
        return f"XOR R{r:X}, R{s:X}, R{t:X}"
    if op == 0xA:
        return f"ROR R{r:X}, {t:X}"
    if op == 0xB:
        return f"JUMP {xy:02X} IF R{r:X}==R0"
    if op == 0xC:
        return "HALT"
    if op == 0xD:
        return f"LOAD R{s:X}, [R{t:X}]"
    if op == 0xE:
        return f"STORE R{s:X}, [R{t:X}]"
    # op == 0xF
    mode_names = {0: "HEX", 1: "DEC", 2: "ASCII", 3: "FLOAT"}
    mode = mode_names.get(t, f"BAD_MODE_{t:X}")
    return f"OUT R{r:X}, {mode}"


@dataclass(frozen=True)
class TraceEntry:
    """Single step execution record for --trace output."""

    step: int
    pc: int
    ir: int
    disassembly: str
    changes: str


@dataclass
class ExecutionResult:
    """Complete result of running a loaded Vole program."""

    stop_reason: str
    stop_pc: int
    pc: int
    ir: int
    steps: int
    registers: list[int]
    outputs: list[str]
    trace: list[TraceEntry]
    changed_memory: list[tuple[int, int]]


class CPU:
    """Brookshear Vole CPU with 16 8-bit registers, PC, IR, and Appendix C + D/E/F ops."""

    NUM_REGISTERS = 16
    STEP_LIMIT = 1000

    def __init__(self, memory: Memory) -> None:
        self.memory = memory
        self.registers: list[int] = [0] * self.NUM_REGISTERS
        self.pc: int = 0
        self.ir: int = 0

    def reset(self, start_pc: int = 0) -> None:
        """Reset all registers and IR, and set PC to start_pc."""
        self.registers = [0] * self.NUM_REGISTERS
        self.pc = start_pc & 0xFF
        self.ir = 0

    def _execute_ir(self, instr_pc: int) -> tuple[str | None, str, str | None]:
        """Execute current IR. Returns (stop_reason, trace_changes, output_text)."""
        op = (self.ir >> 12) & 0xF
        r = (self.ir >> 8) & 0xF
        s = (self.ir >> 4) & 0xF
        t = self.ir & 0xF
        xy = self.ir & 0xFF

        if op == 0x0:
            return f"INVALID INSTRUCTION at PC={instr_pc:02X}", "INVALID INSTRUCTION", None

        if op == 0x1:
            val = self.memory.read(xy)
            self.registers[r] = val
            return None, f"R{r:X}={val:02X}", None

        if op == 0x2:
            self.registers[r] = xy
            return None, f"R{r:X}={xy:02X}", None

        if op == 0x3:
            val = self.registers[r]
            self.memory.write(xy, val)
            return None, f"MEM[{xy:02X}]={val:02X}", None

        if op == 0x4:
            val = self.registers[s]
            self.registers[t] = val
            return None, f"R{t:X}={val:02X}", None

        if op == 0x5:
            a = to_signed8(self.registers[s])
            b = to_signed8(self.registers[t])
            signed_sum = a + b
            overflow = signed_sum < -128 or signed_sum > 127
            res = (self.registers[s] + self.registers[t]) & 0xFF
            self.registers[r] = res
            note = " (OVERFLOW)" if overflow else ""
            return None, f"R{r:X}={res:02X}{note}", None

        if op == 0x6:
            try:
                res = float8_add(self.registers[s], self.registers[t])
            except FloatOverflowError:
                return "FLOAT OVERFLOW", "FLOAT OVERFLOW", None
            self.registers[r] = res
            return None, f"R{r:X}={res:02X}", None

        if op == 0x7:
            res = self.registers[s] | self.registers[t]
            self.registers[r] = res
            return None, f"R{r:X}={res:02X}", None

        if op == 0x8:
            res = self.registers[s] & self.registers[t]
            self.registers[r] = res
            return None, f"R{r:X}={res:02X}", None

        if op == 0x9:
            res = self.registers[s] ^ self.registers[t]
            self.registers[r] = res
            return None, f"R{r:X}={res:02X}", None

        if op == 0xA:
            val = self.registers[r]
            for _ in range(t):
                val = ((val & 0x01) << 7) | (val >> 1)
            self.registers[r] = val
            return None, f"R{r:X}={val:02X}", None

        if op == 0xB:
            if self.registers[r] == self.registers[0]:
                self.pc = xy
                return None, f"PC={xy:02X} (jumped)", None
            return None, f"no jump (PC={self.pc:02X})", None

        if op == 0xC:
            return "HALT", "HALT", None

        if op == 0xD:
            addr = self.registers[t]
            val = self.memory.read(addr)
            self.registers[s] = val
            return None, f"R{s:X}={val:02X} (from MEM[{addr:02X}])", None

        if op == 0xE:
            addr = self.registers[t]
            val = self.registers[s]
            self.memory.write(addr, val)
            return None, f"MEM[{addr:02X}]={val:02X}", None

        # op == 0xF
        val = self.registers[r]
        if t == 0:
            out_text = f"{val:02X}"
        elif t == 1:
            out_text = str(to_signed8(val))
        elif t == 2:
            out_text = chr(val)
        elif t == 3:
            out_text = format_float8_value(val)
        else:
            return f"INVALID INSTRUCTION at PC={instr_pc:02X}", f"INVALID OUTPUT MODE {t:X}", None

        return None, f"OUTPUT={out_text!r}", out_text

    def run(
        self,
        start_pc: int = 0,
        trace: bool = False,
        max_steps: int = STEP_LIMIT,
    ) -> ExecutionResult:
        """Run the fetch-PC+2-execute loop until halt, error, or step limit."""
        self.reset(start_pc=start_pc)
        outputs: list[str] = []
        trace_entries: list[TraceEntry] = []
        steps = 0
        stop_reason = ""
        stop_pc = self.pc

        while True:
            if steps >= max_steps:
                stop_reason = "STEP LIMIT REACHED"
                stop_pc = self.pc
                break

            steps += 1
            instr_pc = self.pc

            # 1) Fetch 2 bytes at PC and PC+1 into IR
            self.ir = self.memory.read_word(instr_pc)
            # 2) Increment PC by 2 (8-bit wrap)
            self.pc = (instr_pc + 2) & 0xFF
            # 3) Execute IR
            halt_reason, trace_change, out_text = self._execute_ir(instr_pc)

            if out_text is not None:
                outputs.append(out_text)

            if trace:
                trace_entries.append(
                    TraceEntry(
                        step=steps,
                        pc=instr_pc,
                        ir=self.ir,
                        disassembly=disassemble(self.ir),
                        changes=trace_change,
                    )
                )

            if halt_reason is not None:
                stop_reason = halt_reason
                stop_pc = instr_pc
                break

        return ExecutionResult(
            stop_reason=stop_reason,
            stop_pc=stop_pc,
            pc=self.pc,
            ir=self.ir,
            steps=steps,
            registers=self.registers.copy(),
            outputs=outputs,
            trace=trace_entries,
            changed_memory=self.memory.changed_cells(),
        )
