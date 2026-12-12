from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Union
from atom_vm.compiler.bytecode import QpuGateOp, QpuLossOp, QpuReloadOp


@dataclass(frozen=True)
class ExecuteBatchMsg:
    """Request sent from VirtualCPU to QPU to execute 1 or more branch-free QPU ops"""
    ops: tuple[Union[QpuGateOp, QpuLossOp, QpuReloadOp], ...]



@dataclass(frozen=True)
class MeasureTernaryMsg:
    """Request sent from VirtualCPU to QPU to measure a qubit and return {0, 1, 2}"""
    qubit: int


QpuMessage = Union[ExecuteBatchMsg, MeasureTernaryMsg]


@dataclass(frozen=True)
class AckEffect:
    """Confirmation from QPU that a batch finished, along with elapsed hardware cycles"""
    cycles: int


@dataclass(frozen=True)
class TernaryOutcomeEffect:
    """Measurement result return to VirtualCPU: 0 = |0>, 1 = |1>, 2 = atom lost"""
    outcome: int
    cycles: int


QpuEffect = Union[AckEffect, TernaryOutcomeEffect]


class QpuDevice(Protocol): # Chosen rather than abstract base class so that any class with reset(num_qubits) and dispatch(msg) satisfy as a device
    """Structural interface that every backend (PPVM, StateVector, Hardware) must satisfy"""
    def reset(self, num_qubits: int) -> None: ...
    def dispatch(self, msg: QpuMessage) -> QpuEffect: ...