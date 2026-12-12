from __future__ import annotations
from kirin import ir, rewrite


def run_ssa_optimizations(method: ir.Method) -> ir.Method:
    """Apply constant folding, dead-code elimination, and CFG cleanup."""
    rewrite.Walk(rewrite.Inline(lambda _: True)).rewrite(method.code)
    rewrite.Fixpoint(
        rewrite.Walk(
            rewrite.Chain(
                rewrite.ConstantFold(),
                rewrite.DeadCodeElimination(),
            )
        )
    ).rewrite(method.code)
    rewrite.CFGCompactify().rewrite(method.code)
    return method