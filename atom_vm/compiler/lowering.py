from __future__ import annotations
from kirin import ir
from kirin.dialects import cf, func, py
from atom_vm.compiler.bytecode import (
    BatchQpuBlock,
    BytecodeModule,
    CpuOp,
    CpuOpcode,
    Instruction,
    QpuGateOp,
    QpuLossOp,
    QpuMeasureOp,
    QpuReloadOp,
)
from atom_vm.compiler.dialect import Gate1Q, Gate2Q, Loss, Measure, Reload
from typing import Union


def lower_to_bytecode(
    method: ir.Method,
    *,
    num_qubits: int,
    enable_block_fusion: bool = True,
) -> BytecodeModule:
    """Lower a Kirin SSA Method into an executable AtomVM BytecodeModule"""
    func_op = method.code
    assert isinstance(func_op, func.Function), f"Expected func.Function, got {type(func_op)}"

    reg_map: dict[ir.SSAValue, int] = {}
    const_ints: dict[ir.SSAValue, int] = {}
    next_reg = 0

    def alloc_reg(val: ir.SSAValue) -> int:
        nonlocal next_reg
        if val not in reg_map:
            reg_map[val] = next_reg
            next_reg += 1 # currently just incremented indefinitely
        return reg_map[val]

    def resolve_const_int(val: ir.SSAValue) -> int:
        if val in const_ints:
            return const_ints[val]
        owner = getattr(val, "owner", None)
        if isinstance(owner, py.Constant) and isinstance(owner.value.unwrap(), (int, bool)):
            c = int(owner.value.unwrap())
            const_ints[val] = c
            return c
        raise ValueError(f"Qubit index must resolve to a compile-time constant int, got {val!r}")

    def resolve_const_float(val: ir.SSAValue) -> float:
        owner = getattr(val, "owner", None)
        if isinstance(owner, py.Constant) and isinstance(owner.value.unwrap(), (int, float)):
            return float(owner.value.unwrap())
        raise ValueError(f"Loss probability must resolve to a compile-time constant float, got {val!r}")

    def resolve_const_str(val: ir.SSAValue) -> str:
        owner = getattr(val, "owner", None)
        if isinstance(owner, py.Constant) and isinstance(owner.value.unwrap(), str):
            return str(owner.value.unwrap())
        raise ValueError(f"Gate name must resolve to a compile-time constant str, got {val!r}")

    instructions: list[Instruction] = []
    block_starts: dict[ir.Block, int] = {}
    pending_jumps: list[tuple[int, ir.Block, CpuOpcode, int]] = []
    output_regs: dict[str, int] = {}

    def emit_block_moves(args: tuple[ir.SSAValue, ...], target_block: ir.Block) -> None:
        for src_val, dst_arg in zip(args, target_block.args):
            src_r = alloc_reg(src_val)
            dst_r = alloc_reg(dst_arg)
            if src_r != dst_r:
                # Copy via LOAD_IMM + XOR
                zero_r = next_reg
                instructions.append(CpuOp(CpuOpcode.LOAD_IMM, dst=zero_r, imm=0))
                instructions.append(CpuOp(CpuOpcode.XOR, dst=dst_r, src1=src_r, src2=zero_r))

    for block in func_op.body.blocks:
        block_starts[block] = len(instructions)
        qpu_buffer: list[Union[QpuGateOp, QpuLossOp, QpuReloadOp]] = []

        def flush_qpu_buffer() -> None:
            nonlocal qpu_buffer
            if not qpu_buffer:
                return
            if enable_block_fusion and len(qpu_buffer) > 1:
                instructions.append(BatchQpuBlock(tuple(qpu_buffer)))
            else:
                instructions.extend(qpu_buffer)
            qpu_buffer = []

        for stmt in block.stmts:
            # --- QPU Dialect Statements ---
            if isinstance(stmt, Gate1Q):
                gate = resolve_const_str(stmt.gate)
                q = resolve_const_int(stmt.qubit)
                qpu_buffer.append(QpuGateOp(gate, (q,)))
            elif isinstance(stmt, Gate2Q):
                gate = resolve_const_str(stmt.gate)
                c = resolve_const_int(stmt.control)
                t = resolve_const_int(stmt.target)
                qpu_buffer.append(QpuGateOp(gate, (c, t)))
            elif isinstance(stmt, Loss):
                q = resolve_const_int(stmt.qubit)
                p = resolve_const_float(stmt.prob)
                qpu_buffer.append(QpuLossOp(q, p))
            elif isinstance(stmt, Reload):
                q = resolve_const_int(stmt.qubit)
                qpu_buffer.append(QpuReloadOp(q))
            elif isinstance(stmt, Measure):
                flush_qpu_buffer()
                q = resolve_const_int(stmt.qubit)
                dst = alloc_reg(stmt.result)
                instructions.append(QpuMeasureOp(q, dst_reg=dst))

            # --- Classical Python Dialect Statements
            elif isinstance(stmt, py.Constant):
                raw = stmt.value.unwrap()
                if isinstance(raw, (int, bool)):
                    val_int = int(raw)
                    const_ints[stmt.result] = val_int
                    dst = alloc_reg(stmt.result)
                    instructions.append(CpuOp(CpuOpcode.LOAD_IMM, dst=dst, imm=val_int))
            elif isinstance(stmt, py.Eq):
                flush_qpu_buffer()
                lhs = alloc_reg(stmt.lhs)
                rhs_val = alloc_reg(stmt.rhs)
                dst = alloc_reg(stmt.result)
                instructions.append(CpuOp(CpuOpcode.CMP_EQ, dst=dst, src1=lhs, imm=rhs_val))
            elif isinstance(stmt, py.BitXor):
                flush_qpu_buffer()
                lhs = alloc_reg(stmt.lhs)
                rhs = alloc_reg(stmt.rhs)
                dst = alloc_reg(stmt.result)
                instructions.append(CpuOp(CpuOpcode.XOR, dst=dst, src1=lhs, src2=rhs))                

            # --- Control Flow and Terminators ---
            elif isinstance(stmt, cf.Branch):
                flush_qpu_buffer()
                emit_block_moves(stmt.arguments, stmt.successor)
                idx = len(instructions)
                instructions.append(CpuOp(CpuOpcode.JMP, target=0))
                pending_jumps.append((idx, stmt.successor, CpuOpcode.JMP, -1))
            elif isinstance(stmt, cf.ConditionalBranch):
                flush_qpu_buffer()
                cond_r = alloc_reg(stmt.cond)
                emit_block_moves(stmt.then_arguments, stmt.then_successor)
                then_idx = len(instructions)
                instructions.append(CpuOp(CpuOpcode.JMP_IF, src1=cond_r, target=0))
                pending_jumps.append((then_idx, stmt.then_successor, CpuOpcode.JMP_IF, cond_r))

                emit_block_moves(stmt.else_arguments, stmt.else_successor)
                else_idx = len(instructions)
                instructions.append(CpuOp(CpuOpcode.JMP, target=0))
                pending_jumps.append((else_idx, stmt.else_successor, CpuOpcode.JMP_IF, -1))
            elif isinstance(stmt, func.Return):
                flush_qpu_buffer()
                if stmt.value is not None and stmt.value in reg_map:
                    output_regs["ret"] = reg_map[stmt.value]
                instructions.append(CpuOp(CpuOpcode.HALT))

        flush_qpu_buffer()

    # Path jump targets now that all basic-block offsets are final
    for idx, target_block, opcode, src1 in pending_jumps:
        target_pc = block_starts[target_block]
        if opcode == CpuOpcode.JMP_IF:
            instructions[idx] = CpuOp(CpuOpcode.JMP_IF, src1=src1, target=target_pc)
        else:
            instructions[idx] = CpuOp(CpuOpcode.JMP, target=target_pc)

    # Reserve 1 extra scratch regist for block-arg moves
    return BytecodeModule(
        name=method.sym_name,
        num_qubits=num_qubits,
        num_regs=next_reg + 1,
        instructions=instructions,
        output_regs=output_regs,
    )    