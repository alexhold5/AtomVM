from __future__ import annotations
from kirin import ir, types
from kirin.decl import info, statement
from kirin.lowering import wraps
from kirin.prelude import basic_no_opt
from kirin.lowering import FromPythonCall, wraps

dialect = ir.Dialect("atom_qpu")


@statement(dialect=dialect)
class Gate1Q(ir.Statement):
    name = "gate_1q"
    traits = frozenset({FromPythonCall()})
    gate: ir.SSAValue = info.argument(types.String)
    qubit: ir.SSAValue = info.argument(types.Int)


@statement(dialect=dialect)
class Gate2Q(ir.Statement):
    name = "gate_2q"
    traits = frozenset({FromPythonCall()})
    gate: ir.SSAValue = info.argument(types.String)
    control: ir.SSAValue = info.argument(types.Int)
    target: ir.SSAValue = info.argument(types.Int)


@statement(dialect=dialect)
class Loss(ir.Statement):
    name = "loss"
    traits = frozenset({FromPythonCall()})
    qubit: ir.SSAValue = info.argument(types.Int)
    prob: ir.SSAValue = info.argument(types.Float)


@statement(dialect=dialect)
class Reload(ir.Statement):
    name = "reload"
    traits = frozenset({FromPythonCall()})
    qubit: ir.SSAValue = info.argument(types.Int)


@statement(dialect=dialect)
class Measure(ir.Statement):
    name = "measure"
    traits = frozenset({FromPythonCall()})
    qubit: ir.SSAValue = info.argument(types.Int)
    result: ir.ResultValue = info.result(types.Int)


# Compose atom_qpu with Kirin's base Python + control-flow dialects
hybrid = basic_no_opt.add(dialect)

# Python-facing eDSL operations lowered into atom_qpu SSA statements
@wraps(Gate1Q)
def _gate_1q(gate: str, qubit: int) -> None: ...

@wraps(Gate2Q)
def _gate_2q(gate: str, control: int, target: int) -> None: ...

@hybrid
def h(qubit: int) -> None:
    _gate_1q("H", qubit)


@hybrid
def x(qubit: int) -> None:
    _gate_1q("X", qubit)


@hybrid
def y(qubit: int) -> None:
    _gate_1q("Y", qubit)


@hybrid
def z(qubit: int) -> None:
    _gate_1q("Z", qubit)


@hybrid
def s(qubit: int) -> None:
    _gate_1q("S", qubit)


@hybrid
def cx(control: int, target: int) -> None:
    _gate_2q("CX", control, target)


@hybrid
def cz(control: int, target: int) -> None:
    _gate_2q("CZ", control, target)


@wraps(Loss)
def loss(qubit: int, prob: float) -> None: ...


@wraps(Reload)
def reload(qubit: int) -> None: ...


@wraps(Measure)
def measure(qubit: int) -> int: ...