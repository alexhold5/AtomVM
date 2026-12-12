from __future__ import annotations
from atom_vm.backends.ppvm_backend import PPVMBackend
from atom_vm.compiler.dialect import cx, h, hybrid, loss, measure, reload, s, z
from atom_vm.compiler.lowering import lower_to_bytecode
from atom_vm.compiler.passes import run_ssa_optimizations
from atom_vm.vm.runtime import HybridVM


@hybrid
def bell_recovery() -> int:
    h(0)
    cx(0, 1)
    loss(0, 0.20)
    m0 = measure(0)
    if m0 == 2:
        reload(0)
    return measure(1)


@hybrid
def ghz4_clifford_layer() -> int:
    h(0)
    s(0)
    cx(0, 1)
    cx(1, 2)
    cx(2, 3)
    z(3)
    loss(0, 0.15)
    loss(1, 0.15)
    m0 = measure(0)
    if m0 == 2:
        reload(0)
    m1 = measure(1)
    if m1 == 2:
        reload(1)
    return measure(3)


def run_benchmark(name: str, method, num_qubits: int, shots: int = 200) -> None:
    opt_ir = run_ssa_optimizations(method)
    mod_off = lower_to_bytecode(opt_ir, num_qubits=num_qubits, enable_block_fusion=False)
    mod_on = lower_to_bytecode(opt_ir, num_qubits=num_qubits, enable_block_fusion=True)

    tr_off = HybridVM(PPVMBackend(seed=123)).run_shots(mod_off, shots=shots)
    tr_on = HybridVM(PPVMBackend(seed=123)).run_shots(mod_on, shots=shots)

    disp_off = sum(t.qpu_dispatches for t in tr_off) / shots
    disp_on = sum(t.qpu_dispatches for t in tr_on) / shots
    cyc_off = sum(t.total_cycles for t in tr_off) / shots
    cyc_on = sum(t.total_cycles for t in tr_on) / shots
    reduction = (1.0 - disp_on / disp_off) * 100.0

    print(
        f"{name:20s} | "
        f"dispatches: {disp_off:5.2f} -> {disp_on:5.2f} (-{reduction:4.1f}%) | "
        f"cycles: {cyc_off:5.2f} -> {cyc_on:5.2f}"
    )


if __name__ == "__main__":
    print("=== AtomVM QPU Block-Fusion Benchmark (PPVMBackend, 200 shots) ===")
    run_benchmark("bell_recovery", bell_recovery, num_qubits=2)
    run_benchmark("ghz4_clifford_layer", ghz4_clifford_layer, num_qubits=4)