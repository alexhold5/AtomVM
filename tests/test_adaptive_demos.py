from atom_vm.backends.ppvm_backend import PPVMBackend
from atom_vm.compiler.lowering import lower_to_bytecode
from atom_vm.compiler.passes import run_ssa_optimizations
from atom_vm.vm.runtime import HybridVM
from examples.adaptive_demos import (
    adaptive_teleport_feedforward,
    bounded_erasure_recovery,
    repetition_code_decode,
)


def test_bounded_erasure_recovery_retries_under_noise() -> None:
    """RUS loop must succeed on attempt 1 when clean and trigger retries under gate loss."""
    # Clean: always finishes on attempt 1 with 0 reloads
    opt_clean = run_ssa_optimizations(bounded_erasure_recovery, enable_gate_loss=False)
    mod_clean = lower_to_bytecode(opt_clean, num_qubits=1, enable_block_fusion=True)
    traces_clean = HybridVM(PPVMBackend(seed=10)).run_shots(mod_clean, shots=30)
    assert all(t.outputs["ret"] == 1 for t in traces_clean)
    assert all(t.reloads_triggered == 0 for t in traces_clean)

    # High 1Q gate loss: must trigger reloads and take >1 attempt on at least some shots
    opt_noisy = run_ssa_optimizations(
        bounded_erasure_recovery, enable_gate_loss=True, p_1q=0.5
    )
    mod_noisy = lower_to_bytecode(opt_noisy, num_qubits=1, enable_block_fusion=True)
    traces_noisy = HybridVM(PPVMBackend(seed=10)).run_shots(mod_noisy, shots=60)
    assert any(t.reloads_triggered > 0 for t in traces_noisy)
    assert any(t.outputs["ret"] > 1 for t in traces_noisy)


def test_repetition_code_corrects_bit_flip_and_fuses_syndrome_layer() -> None:
    """3-qubit repetition code must decode (s0=1, s1=1) and restore qubit 1 to |0>."""
    opt = run_ssa_optimizations(repetition_code_decode, enable_gate_loss=False)
    mod_unfused = lower_to_bytecode(opt, num_qubits=5, enable_block_fusion=False)
    mod_fused = lower_to_bytecode(opt, num_qubits=5, enable_block_fusion=True)

    traces_unfused = HybridVM(PPVMBackend(seed=21)).run_shots(mod_unfused, shots=30)
    traces_fused = HybridVM(PPVMBackend(seed=21)).run_shots(mod_fused, shots=30)

    # Exact bit-flip correction in both modes
    assert all(t.outputs["ret"] == 0 for t in traces_unfused)
    assert all(t.outputs["ret"] == 0 for t in traces_fused)

    # Fusion must strictly reduce QPU dispatches on the encode + syndrome layers
    assert traces_fused[0].qpu_dispatches < traces_unfused[0].qpu_dispatches


def test_adaptive_teleportation_with_full_noise_stack() -> None:
    """Teleportation must output |1> when clean and degrade gracefully under gate + idle loss."""
    opt_clean = run_ssa_optimizations(adaptive_teleport_feedforward, enable_gate_loss=False)
    mod_clean = lower_to_bytecode(opt_clean, num_qubits=3, enable_block_fusion=True)
    traces_clean = HybridVM(PPVMBackend(seed=7)).run_shots(mod_clean, shots=30)
    assert all(t.outputs["ret"] == 1 for t in traces_clean)

    # Full Phase 2.2 noise stack: post-gate compiler loss + cycle-accurate runtime idle loss
    opt_noisy = run_ssa_optimizations(
        adaptive_teleport_feedforward,
        enable_gate_loss=True,
        p_1q=0.05,
        p_2q=0.15,
    )
    mod_noisy = lower_to_bytecode(opt_noisy, num_qubits=3, enable_block_fusion=True)
    vm_noisy = HybridVM(
        PPVMBackend(seed=7),
        enable_idle_loss=True,
        cycle_time_s=1e-4,
        vacuum_lifetime_s=1.0,
    )
    traces_noisy = vm_noisy.run_shots(mod_noisy, shots=100)
    outcomes = {t.outputs["ret"] for t in traces_noisy}
    assert 1 in outcomes  # Majority still teleport |1>
    assert 2 in outcomes  # Erasures surface cleanly as ternary outcome 2