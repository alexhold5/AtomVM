from __future__ import annotations
from dataclasses import dataclass
from atom_vm.compiler.bytecode import (
    BatchQpuBlock,
    BytecodeModule,
    CpuOp,
    CpuOpcode,
    QpuGateOp,
    QpuLossOp,
    QpuMeasureOp,
    QpuReloadOp,
)
from atom_vm.vm.messages import (
    AckEffect,
    ExecuteBatchMsg,
    MeasureTernaryMsg,
    QpuDevice,
    TernaryOutcomeEffect,
)

@dataclass
class ExecutionTrace:
    """Telemetry and classical register outputs produced by running a single shot"""
    outputs: dict[str, int]
    total_cycles: int
    qpu_dispatches: int
    reloads_triggered: int


class HybridVM:
    """vihaco-inspired Virtual CPU + QPU Message/Effect execution runtime"""

    def __init__(self, device: QpuDevice, classical_branch_latency: int = 5) -> None:
        self.device = device
        self.classical_branch_latency = classical_branch_latency

    def run_shot(self, module: BytecodeModule) -> ExecutionTrace:
        self.device.reset(module.num_qubits)
        regs = [0] * module.num_regs
        pc = 0
        total_cycles = 0
        qpu_dispatches = 0
        reloads_triggered = 0

        code = module.instructions
        while pc < len(code):
            inst = code[pc]

            if isinstance(inst, CpuOp):
                total_cycles += 1
                if inst.opcode == CpuOpcode.LOAD_IMM:
                    regs[inst.dst] = inst.imm
                    pc += 1
                elif inst.opcode == CpuOpcode.XOR:
                    regs[inst.dst] = regs[inst.src1] ^ regs[inst.src2]
                    pc += 1
                elif inst.opcode == CpuOpcode.CMP_EQ:
                    regs[inst.dst] = int(regs[inst.src1] == inst.imm)
                    pc += 1
                elif inst.opcode == CpuOpcode.JMP:
                    pc = inst.target
                elif inst.opcode == CpuOpcode.JMP_IF:
                    total_cycles += self.classical_branch_latency # mid-circuit measurement readout/real-time branching latency require extra clock cycles
                    pc = inst.target if regs[inst.src1] != 0 else pc + 1
                elif inst.opcode == CpuOpcode.HALT:
                    break
            
            elif isinstance(inst, BatchQpuBlock):
                qpu_dispatches += 1
                reloads_triggered += sum(1 for op in inst.ops if isinstance(op, QpuReloadOp))
                effect = self.device.dispatch(ExecuteBatchMsg(inst.ops))
                assert isinstance(effect, AckEffect)
                total_cycles += effect.cycles
                pc += 1

            elif isinstance(inst, (QpuGateOp, QpuLossOp, QpuReloadOp)):
                qpu_dispatches+=1
                if isinstance(inst, QpuReloadOp):
                    reloads_triggered += 1
                effect = self.device.dispatch(ExecuteBatchMsg((inst,)))
                assert isinstance(effect, AckEffect)
                total_cycles += effect.cycles
                pc += 1

            elif isinstance(inst, QpuMeasureOp):
                qpu_dispatches+=1
                effect = self.device.dispatch(MeasureTernaryMsg(inst.qubit))
                assert isinstance(effect, TernaryOutcomeEffect)
                regs[inst.dst_reg] = effect.outcome
                total_cycles += effect.cycles
                pc += 1
        
        outputs = {name: regs[reg_idx] for name, reg_idx in module.output_regs.items()}
        return ExecutionTrace(
            outputs=outputs,
            total_cycles=total_cycles,
            qpu_dispatches=qpu_dispatches,
            reloads_triggered=reloads_triggered
        )

    def run_shots(self, module: BytecodeModule, shots: int) -> list[ExecutionTrace]:
        return [self.run_shot(module) for _ in range(shots)]
