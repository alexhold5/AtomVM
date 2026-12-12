from atom_vm.compiler.dialect import hybrid, h, cx, loss, reload, measure
from atom_vm.compiler.passes import run_ssa_optimizations
from atom_vm.compiler.lowering import lower_to_bytecode
from atom_vm.backends.ppvm_backend import PPVMBackend
from atom_vm.vm.runtime import HybridVM

@hybrid
def bell_with_recovery() -> int:
    dead_var = 10 + 20
    h(0)
    cx(0, 1)
    loss(0, 0.25)
    m0 = measure(0)
    if m0 == 2:
        reload(0)
    m1 = measure(1)
    return m1

opt_ir = run_ssa_optimizations(bell_with_recovery)
opt_ir.print()

for fusion in (False, True):
    mod = lower_to_bytecode(opt_ir, num_qubits=2, enable_block_fusion=fusion)
    traces = HybridVM(PPVMBackend(seed=11)).run_shots(mod, shots=100)
    avg_disp = sum(t.qpu_dispatches for t in traces) / len(traces)
    avg_cyc = sum(t.total_cycles for t in traces) / len(traces)
    print(f"fusion={fusion!s:5s} -> avg_dispatches={avg_disp:.2f}, avg_cycles={avg_cyc:.2f}")
