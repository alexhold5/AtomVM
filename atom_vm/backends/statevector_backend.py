from __future__ import annotations
import numpy as np
from atom_vm.compiler.bytecode import QpuGateOp, QpuLossOp, QpuReloadOp
from atom_vm.vm.messages import (
    AckEffect,
    ExecuteBatchMsg,
    MeasureTernaryMsg,
    QpuMessage,
    QpuEffect,
    TernaryOutcomeEffect,
)

_GATES_1Q: dict[str, np.ndarray] = {
    "H": np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    "S": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "SDG": np.array([[1, 0], [0, -1j]], dtype=np.complex128),
}


class StateVectorBackend:
    """Exact NumPy statevector reference simulator with heralded atom loss"""

    def __init__(self, seed: int=42) -> None:
        self.rng = np.random.default_rng(seed)
        self.num_qubits = 0
        self.state = np.array([1.0 + 0j], dtype=np.complex128)
        self.lost: list[bool] = []

    def reset(self, num_qubits: int) -> None:
        self.num_qubits = num_qubits
        self.state = np.zeros(1 << num_qubits, dtype=np.complex128)
        self.state[0] = 1.0 + 0j
        self.lost = [False] * num_qubits

    def dispatch(self, msg: QpuMessage) -> QpuEffect:
        if isinstance(msg, ExecuteBatchMsg):
            cycles = 0
            for op in msg.ops:
                if isinstance(op, QpuGateOp):
                    self._apply_gate(op)
                    cycles += 2 if len(op.qubits) > 1 else 1 # 2 qubit ops -> 2 cycles; 1 qubit op -> 1 cycle
                elif isinstance(op, QpuLossOp):
                    if not self.lost[op.qubit] and self.rng.random() < op.prob:
                        self.lost[op.qubit] = True
                        self._reset_qubit_to_zero(op.qubit)
                elif isinstance(op, QpuReloadOp):
                    self.lost[op.qubit] = False
                    self._reset_qubit_to_zero(op.qubit)
                    cycles += 10
            return AckEffect(cycles=cycles)

        if isinstance(msg, MeasureTernaryMsg):
            q = msg.qubit
            if self.lost[q]:
                return TernaryOutcomeEffect(outcome=2, cycles=4) # measurement takes 4 cycles
            outcome = self._measure_z(q)
            return TernaryOutcomeEffect(outcome=outcome, cycles=4)

        raise TypeError(f"Unsupported QPU Message: {msg!r}")

    def _apply_gate(self, op: QpuGateOp) -> None:
        if any(self.lost[q] for q in op.qubits):
            return
        name = op.gate.upper()
        if name in _GATES_1Q:
            self._apply_1q(_GATES_1Q[name], op.qubits[0])
        elif name in ("CX", "CNOT"):
            self._apply_2q_controlled(op.qubits[0], op.qubits[1], _GATES_1Q["X"])
        elif name == "CZ":
            self._apply_2q_controlled(op.qubits[0], op.qubits[1], _GATES_1Q["Z"])
        else:
            raise ValueError(f"Unsupported gate in StateVectorBackend {op.gate}")

    def _apply_1q(self, mat: np.ndarray, target: int) -> None:
        psi = self.state.reshape([2] * self.num_qubits)
        psi = np.tensordot(mat, psi, axes=([1], [target]))
        psi = np.moveaxis(psi, 0, target)
        self.state = psi.reshape(-1)

    def _apply_2q_controlled(self, control: int, target: int, mat: np.ndarray) -> None:
        psi = self.state.reshape([2] * self.num_qubits)
        slc_one = [slice(None)] * self.num_qubits
        slc_one[control] = 1
        sub = psi[tuple(slc_one)]
        adj_target = target if target < control else target - 1
        sub = np.tensordot(mat, sub, axes=([1], [adj_target]))
        sub = np.moveaxis(sub, 0, adj_target)
        psi[tuple(slc_one)] = sub
        self.state = psi.reshape(-1)

    def _measure_z(self, target: int) -> int:
        psi = self.state.reshape([2] * self.num_qubits)
        slc_zero = [slice(None)] * self.num_qubits
        slc_zero[target] = 0
        p0 = float(np.sum(np.abs(psi[tuple(slc_zero)]) ** 2))
        outcome = 0 if self.rng.random() < p0 else 1
        slc_keep = [slice(None)] * self.num_qubits
        slc_keep[target] = outcome
        slc_drop = [slice(None)] * self.num_qubits
        slc_drop[target] = 1 - outcome
        psi[tuple(slc_drop)] = 0.0
        norm = np.linalg.norm(psi)
        if norm > 0:
            psi /= norm
        self.state = psi.reshape(-1)
        return outcome

    def _reset_qubit_to_zero(self, target: int) -> None:
        if self._measure_z(target) == 1:
            self._apply_1q(_GATES_1Q["X"], target)