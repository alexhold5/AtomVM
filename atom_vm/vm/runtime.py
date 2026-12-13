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
import math

@dataclass
class ExecutionTrace:
    """Telemetry and classical register outputs produced by running a single shot"""
    outputs: dict[str, int]
    total_cycles: int
    qpu_dispatches: int
    reloads_triggered: int


class HybridVM:
    """vihaco-inspired Virtual CPU + QPU Message/Effect execution runtime"""

    def __init__(
            self,
            device: QpuDevice,
            classical_branch_latency: int = 5,
            enable_idle_loss: bool = False,
            cycle_time_s: float = 1e-6,      # 1 µs per VM cycle
            vacuum_lifetime_s: float = 10.0, # 10 s UHV trap lifetime 
        ) -> None:
        self.device = device
        self.classical_branch_latency = classical_branch_latency
        self.enable_idle_loss = enable_idle_loss
        self.cycle_time_s = cycle_time_s
        self.vacuum_lifetime_s = vacuum_lifetime_s

    def run_shot(self, module: BytecodeModule) -> ExecutionTrace:
        self.device.reset(module.num_qubits)
        regs = [0] * module.num_regs
        pc = 0
        total_cycles = 0
        last_loss_cycle = 0
        qpu_dispatches = 0
        reloads_triggered = 0

        def apply_elapsed_idle_loss() -> None:
            nonlocal last_loss_cycle
            if not self.enable_idle_loss:
                return
            delta_cycles = total_cycles - last_loss_cycle
            if delta_cycles <= 0:
                return
            dt = delta_cycles * self.cycle_time_s
            p_idle = 1.0 - math.exp(-dt / self.vacuum_lifetime_s) # Background vacuum loss p = 1 - exp(-delta_t/tau)
            if p_idle > 0.0:
                idle_ops = tuple(
                    QpuLossOp(qubit=q, prob=p_idle)
                    for q in range(module.num_qubits)
                )
                self.device.dispatch(ExecuteBatchMsg(idle_ops)) # injects passive noise, do not increment qpu_dispatches (normally this happens natively)
            last_loss_cycle = total_cycles
        
        code = module.instructions
        while pc < len(code):
            inst = code[pc]

            if isinstance(inst, CpuOp):
                op = inst.opcode
                total_cycles += 1  # 1 cycle per classical CPU op

                def rhs() -> int:
                    if inst.src2 is not None:
                        return regs[inst.src2]
                    if inst.imm is not None:
                        return inst.imm
                    raise ValueError(f"CpuOp {op} requires src2 or imm")

                if op == CpuOpcode.LOAD_IMM:
                    regs[inst.dst] = inst.imm
                elif op == CpuOpcode.MOV:
                    regs[inst.dst] = regs[inst.src1]
                elif op == CpuOpcode.ADD:
                    regs[inst.dst] = regs[inst.src1] + rhs()
                elif op == CpuOpcode.SUB:
                    regs[inst.dst] = regs[inst.src1] - rhs()
                elif op == CpuOpcode.AND:
                    regs[inst.dst] = regs[inst.src1] & rhs()
                elif op == CpuOpcode.OR:
                    regs[inst.dst] = regs[inst.src1] | rhs()
                elif op == CpuOpcode.XOR:
                    regs[inst.dst] = regs[inst.src1] ^ rhs()
                elif op == CpuOpcode.NOT:
                    regs[inst.dst] = int(not regs[inst.src1])
                elif op == CpuOpcode.CMP_EQ:
                    regs[inst.dst] = int(regs[inst.src1] == rhs())
                elif op == CpuOpcode.CMP_NEQ:
                    regs[inst.dst] = int(regs[inst.src1] != rhs())
                elif op == CpuOpcode.CMP_LT:
                    regs[inst.dst] = int(regs[inst.src1] < rhs())
                elif op == CpuOpcode.CMP_LE:
                    regs[inst.dst] = int(regs[inst.src1] <= rhs())
                elif op == CpuOpcode.JMP:
                    pc = inst.target
                    continue
                elif op == CpuOpcode.JMP_IF:
                    if regs[inst.src1]:
                        pc = inst.target
                        continue
                elif op == CpuOpcode.HALT:
                    break
                else:
                    raise ValueError(f"Unsupported CpuOp: {op}")
                pc += 1
            
            else:
                apply_elapsed_idle_loss()
                if isinstance(inst, QpuMeasureOp):
                    effect = self.device.dispatch(MeasureTernaryMsg(inst.qubit))
                    assert isinstance(effect, TernaryOutcomeEffect)
                    regs[inst.dst_reg] = effect.outcome
                elif isinstance(inst, (BatchQpuBlock, QpuGateOp, QpuLossOp, QpuReloadOp)):
                    ops = inst.ops if isinstance(inst, BatchQpuBlock) else (inst,)
                    reloads_triggered += sum(isinstance(op, QpuReloadOp) for op in ops)
                    effect = self.device.dispatch(ExecuteBatchMsg(ops))
                    assert isinstance(effect, AckEffect)
                else:
                    raise ValueError(f"Unsupported instruction: {inst}")

                qpu_dispatches += 1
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
