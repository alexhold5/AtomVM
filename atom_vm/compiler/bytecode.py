from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Union


class CpuOpcode(Enum):
    """Classical control-flow and register opcodes executed by the Virtual CPU"""
    LOAD_IMM = auto()
    MOV = auto()
    ADD = auto()
    SUB = auto()
    AND = auto()
    OR = auto()
    XOR = auto()
    NOT = auto()
    CMP_EQ = auto()
    CMP_NEQ = auto()
    CMP_LT = auto()
    CMP_LE = auto()
    JMP = auto()
    JMP_IF = auto()
    HALT = auto()


@dataclass(frozen=True) # instructions represent static compiled code
class CpuOp:
    """A single classical instruction for Virtual CPU"""
    opcode: CpuOpcode
    dst: int = 0
    src1: int = 0
    src2: int | None = None
    imm: int | None = None
    target: int = 0


@dataclass(frozen=True)
class QpuGateOp:
    """Standard 1-qubit or 2-qubit quantum gate"""
    gate: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()


@dataclass(frozen=True)
class QpuLossOp:
    """Models heralded neutral-atom loss (erasure channel) with probability 'prob'"""
    qubit: int
    prob: float


@dataclass(frozen=True)
class QpuMeasureOp:
    """Ternary projective measurement: writes 0 (|0>), 1 (|1>), or 2 (atom lost) into 'dst_reg'"""
    qubit: int
    dst_reg: int


@dataclass(frozen=True)
class QpuReloadOp:
    """Simulates shuttling a fresh |0> atom from the optical tweezer resevoir into 'qubit'"""
    qubit: int

@dataclass(frozen=True)
class BatchQpuBlock:
    """
    Compiler optimization artifact: fuses contiguous, branch-free QPU operations
    into a single dispatch packet so the Virtual CPU avoids per-gate overhead
    """
    ops: tuple[Union[QpuGateOp, QpuLossOp, QpuReloadOp], ...]


# Union type representing any valid instruction in an AtomVM program
Instruction = Union[
    CpuOp,
    QpuGateOp,
    QpuLossOp,
    QpuReloadOp,
    QpuMeasureOp,
    BatchQpuBlock,
]


@dataclass
class BytecodeModule:
    """A compiled, executable hybrid program"""
    name: str
    num_qubits: int
    num_regs: int
    instructions: list[Instruction] = field(default_factory=list)
    output_regs: dict[str, int] = field(default_factory=dict)

    def disassemble(self) -> str:
        """Formats the bytecode into human-readable assembly for debudding and demos"""
        lines = [
            f"=== BytecodeModule: {self.name} (qubit={self.num_qubits}, regs={self.num_regs} ===)"
        ]
        for pc, inst in enumerate(self.instructions):
            if isinstance(inst, BatchQpuBlock):
                lines.append(f"  {pc:03d}: BATCH_QPU ({len(inst.ops)} ops)")
                for sub in inst.ops:
                    lines.append(f"     -> {sub}")
            else:
                lines.append(f"  {pc:03d}: {inst}")
        lines.append(f"Outputs: {self.output_regs}")
        return "\n".join(lines)