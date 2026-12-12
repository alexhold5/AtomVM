from __future__ import annotations
from collections import Counter
import pytest

from atom_vm.backends.ppvm_backend import PPVMBackend
from atom_vm.backends.statevector_backend import StateVectorBackend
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
from atom_vm.compiler.dialect import cx, h, hybrid, loss, measure, reload
from atom_vm.compiler.lowering import lower_to_bytecode
from atom_vm.compiler.passes import run_ssa_optimizations
from atom_vm.vm.runtime import HybridVM


def _build_bell_erasure_bytecode(loss_prob: float = 0.2) -> BytecodeModule:
    return BytecodeModule(
        name="bell_erasure",
        num_qubits=2,
        num_regs=3,
        instructions=[
            BatchQpuBlock(
                (
                    QpuGateOp("H", (0,)),
                    QpuGateOp("CX", (0, 1)),
                    QpuLossOp(0, loss_prob),
                )
            ),
            QpuMeasureOp(0, dst_reg=0),
            CpuOp(CpuOpcode.CMP_EQ, dst=2, src1=0, imm=2),
            CpuOp(CpuOpcode.JMP_IF, src1=2, target=5),
            CpuOp(CpuOpcode.JMP, target=6),
            QpuReloadOp(0),
            QpuMeasureOp(1, dst_reg=1),
            CpuOp(CpuOpcode.HALT),
        ],
        output_regs={"m0": 0, "m1": 1},
    )


def test_differential_bell_erasure_ppvm_vs_statevector() -> None:
    """PPVMBackend and StateVectorBackend must agree on Bell correlations and erasure rates."""
    mod = _build_bell_erasure_bytecode(loss_prob=0.2)
    shots = 400

    ppvm_traces = HybridVM(PPVMBackend(seed=101)).run_shots(mod, shots=shots)
    sv_traces = HybridVM(StateVectorBackend(seed=101)).run_shots(mod, shots=shots)

    ppvm_counts = Counter((t.outputs["m0"], t.outputs["m1"]) for t in ppvm_traces)
    sv_counts = Counter((t.outputs["m0"], t.outputs["m1"]) for t in sv_traces)

    # Zero unphysical anti-correlated Bell outcomes when qubit 0 is not lost
    for counts in (ppvm_counts, sv_counts):
        assert counts[(0, 1)] == 0
        assert counts[(1, 0)] == 0

    # Reloads trigger exclusively on erasure outcomes (m0 == 2)
    assert sum(t.reloads_triggered for t in ppvm_traces) == ppvm_counts[(2, 0)] + ppvm_counts[(2, 1)]
    assert sum(t.reloads_triggered for t in sv_traces) == sv_counts[(2, 0)] + sv_counts[(2, 1)]

    # Statistical agreement on total erasure rate (within 10% tolerance for 400 shots)
    ppvm_loss_rate = sum(t.reloads_triggered for t in ppvm_traces) / shots
    sv_loss_rate = sum(t.reloads_triggered for t in sv_traces) / shots
    assert abs(ppvm_loss_rate - 0.2) < 0.08
    assert abs(sv_loss_rate - 0.2) < 0.08
    assert abs(ppvm_loss_rate - sv_loss_rate) < 0.10


def test_deterministic_seeding() -> None:
    """Identical seeds must produce bit-for-bit identical execution traces."""
    mod = _build_bell_erasure_bytecode(loss_prob=0.3)
    run_a = HybridVM(PPVMBackend(seed=42)).run_shots(mod, shots=50)
    run_b = HybridVM(PPVMBackend(seed=42)).run_shots(mod, shots=50)

    assert [t.outputs for t in run_a] == [t.outputs for t in run_b]
    assert [t.total_cycles for t in run_a] == [t.total_cycles for t in run_b]


def test_kirin_pipeline_and_block_fusion_reduces_dispatches() -> None:
    """Block fusion must reduce QPU dispatches while preserving exact output distribution."""

    @hybrid
    def ghz3_with_recovery() -> int:
        dead_const = 10 + 20
        h(0)
        cx(0, 1)
        cx(1, 2)
        loss(0, 0.25)
        m0 = measure(0)
        if m0 == 2:
            reload(0)
        m2 = measure(2)
        return m2

    opt_ir = run_ssa_optimizations(ghz3_with_recovery)
    mod_unfused = lower_to_bytecode(opt_ir, num_qubits=3, enable_block_fusion=False)
    mod_fused = lower_to_bytecode(opt_ir, num_qubits=3, enable_block_fusion=True)

    # Fused module must contain at least one BatchQpuBlock and fewer instructions
    assert any(isinstance(inst, BatchQpuBlock) for inst in mod_fused.instructions)
    assert not any(isinstance(inst, BatchQpuBlock) for inst in mod_unfused.instructions)
    assert len(mod_fused.instructions) < len(mod_unfused.instructions)

    traces_unfused = HybridVM(PPVMBackend(seed=7)).run_shots(mod_unfused, shots=100)
    traces_fused = HybridVM(PPVMBackend(seed=7)).run_shots(mod_fused, shots=100)

    avg_disp_unfused = sum(t.qpu_dispatches for t in traces_unfused) / len(traces_unfused)
    avg_disp_fused = sum(t.qpu_dispatches for t in traces_fused) / len(traces_fused)

    assert avg_disp_fused < avg_disp_unfused
    assert [t.outputs for t in traces_fused] == [t.outputs for t in traces_unfused]