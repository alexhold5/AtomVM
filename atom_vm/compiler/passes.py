from __future__ import annotations
from kirin import ir, rewrite
from kirin.dialects import py
from atom_vm.compiler.dialect import Gate1Q, Gate2Q, Loss

from kirin import ir
from kirin.dialects import py
from atom_vm.compiler.dialect import Gate1Q, Gate2Q, Loss


def inject_gate_loss(
    method: ir.Method,
    p_1q: float = 0.002,
    p_2q: float = 0.01,
) -> ir.Method:
    """Insert operation-triggered Loss ops after every Gate1Q and Gate2Q."""
    if p_1q <= 0.0 and p_2q <= 0.0:
        return method

    for block in method.callable_region.blocks:
        for stmt in list(block.stmts):
            if isinstance(stmt, Gate1Q) and p_1q > 0.0:
                prob_const = py.Constant(p_1q)
                loss_op = Loss(qubit=stmt.qubit, prob=prob_const.result)
                prob_const.insert_after(stmt)
                loss_op.insert_after(prob_const)

            elif isinstance(stmt, Gate2Q) and p_2q > 0.0:
                prob_const = py.Constant(p_2q)
                loss_ctrl = Loss(qubit=stmt.control, prob=prob_const.result)
                loss_tgt = Loss(qubit=stmt.target, prob=prob_const.result)
                prob_const.insert_after(stmt)
                loss_ctrl.insert_after(prob_const)
                loss_tgt.insert_after(loss_ctrl)

    return method


def run_ssa_optimizations(
    method: ir.Method,
    enable_gate_loss: bool = False,
    p_1q: float = 0.002,
    p_2q: float = 0.01,
) -> ir.Method:
    opt = method.similar()
    
    # Apply constant folding, dead-code elimination, and CFG cleanup
    rewrite.Walk(rewrite.Inline(lambda _: True)).rewrite(opt.code)
    rewrite.Fixpoint(
        rewrite.Walk(
            rewrite.Chain(
                rewrite.ConstantFold(),
                rewrite.DeadCodeElimination(),
            )
        )
    ).rewrite(opt.code)
    rewrite.CFGCompactify().rewrite(opt.code)
    
    if enable_gate_loss:
        inject_gate_loss(opt, p_1q=p_1q, p_2q=p_2q)

    return opt