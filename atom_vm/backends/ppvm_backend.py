from __future__ import annotations
import ppvm
from atom_vm.compiler.bytecode import QpuGateOp, QpuLossOp, QpuReloadOp
from atom_vm.vm.messages import (
    AckEffect,
    ExecuteBatchMsg,
    MeasureTernaryMsg,
    QpuEffect,
    QpuMessage,
    TernaryOutcomeEffect,
)


class PPVMBackend:
    """QuEra PPVM GeneralizedTableau backend with heralded nautral-atom loss"""

    def __init__(self, seed: int = 42) -> None:
        self._base_seed = seed
        self._shot_counter = 0
        self.num_qubits = 0
        self.tab: ppvm.GeneralizedTableau | None = None

    def reset(self, num_qubits: int) -> None:
        self.num_qubits = num_qubits
        self.tab = ppvm.GeneralizedTableau(
            num_qubits,
            seed=self._base_seed + self._shot_counter # guarantees indpendent stochastic measurement and erasure trajectories per shot, but deterministic per run
        )
        self._shot_counter += 1

    def dispatch(self, msg: QpuMessage) -> QpuEffect:
        assert self.tab is not None, "Call reset(num_qubits) before dispatching messages."

        if isinstance(msg, ExecuteBatchMsg):
            cycles = 0
            for op in msg.ops:
                if isinstance(op, QpuGateOp):
                    self._apply_gate(op)
                    cycles += 2 if len(op.qubits) > 1 else 1
                elif isinstance(op, QpuLossOp):
                    self.tab.loss_channel(op.qubit, op.prob)
                elif isinstance(op, QpuReloadOp):
                    self.tab.reset_loss_channel(op.qubit)
                    self.tab.reset(op.qubit)
                    cycles += 10
            return AckEffect(cycles=cycles)

        if isinstance(msg, MeasureTernaryMsg):
            raw = self.tab.measure(msg.qubit)
            outcome = int(raw.value)
            return TernaryOutcomeEffect(outcome=outcome, cycles=4)

        raise TypeError(f"Unsupported QPU message: {msg!r}")

    def _apply_gate(self, op: QpuGateOp) -> None:
        assert self.tab is not None
        name = op.gate.upper()
        qs = op.qubits

        if name == "H":
            self.tab.h(qs[0])
        elif name == "X":
            self.tab.x(qs[0])
        elif name == "Y":
            self.tab.y(qs[0])
        elif name == "Z":
            self.tab.z(qs[0])
        elif name == "S":
            self.tab.s(qs[0])
        elif name == "SDG":
            self.tab.s_dag(qs[0])
        elif name in ("CX", "CNOT"):
            self.tab.cx(qs[0], qs[1])
        elif name == "CZ":
            self.tab.cz(qs[0], qs[1])
        else:
            raise ValueError(f"Unsupported Clifford Gate in PPVM Backend: {op}")