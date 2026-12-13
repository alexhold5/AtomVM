from atom_vm.compiler.dialect import cx, h, hybrid, loss, measure, reload, x, z


@hybrid
def bounded_erasure_recovery() -> int:
    """
    Demo 1: Repeat-Until-Success (RUS) bounded erasure recovery.
    Attempts up to 3 rounds to obtain a non-erased measurement on qubit 0.
    Returns the number of attempts taken (1..3) if recovered, or 0 if all failed.
    """
    recovered = 0
    attempts = 0
    for _ in range(3):
        if recovered == 0:
            attempts = attempts + 1
            h(0)
            m = measure(0)
            if m == 2:
                reload(0)
            else:
                recovered = 1
    if recovered == 0:
        return 0
    return attempts


@hybrid
def repetition_code_decode() -> int:
    """
    Demo 2: 3-qubit bit-flip repetition code with real-time syndrome decoding.
    Data qubits: 0, 1, 2. Syndrome ancillas: 3 (Z0Z1), 4 (Z1Z2).
    Injects a deterministic bit-flip on qubit 1, decodes (s0, s1), and corrects it.
    Returns final logical readout on qubit 1 (should be 0 when noiseless).
    """
    # Encode |0>_L = |000>
    cx(0, 1)
    cx(0, 2)

    # Simulate a single-qubit bit-flip error on data qubit 1
    x(1)

    # Extract parity syndromes onto ancillas 3 and 4
    cx(0, 3)
    cx(1, 3)
    cx(1, 4)
    cx(2, 4)

    s0 = measure(3)
    s1 = measure(4)

    # Reload erased ancillas if needed (erasure-aware fallback)
    if s0 == 2:
        reload(3)
    if s1 == 2:
        reload(4)

    # Classical lookup table:
    # (s0=1, s1=0) -> flip q0 | (s0=1, s1=1) -> flip q1 | (s0=0, s1=1) -> flip q2
    if s0 == 1:
        if s1 == 1:
            x(1)
        else:
            x(0)
    else:
        if s1 == 1:
            x(2)

    return measure(1)


@hybrid
def adaptive_teleport_feedforward() -> int:
    """
    Demo 3: Quantum teleportation of |1> from qubit 0 to qubit 2
    using mid-circuit Bell measurement and real-time Pauli feed-forward.
    Returns final measurement of qubit 2 (1 when noiseless).
    """
    # Prepare |1> on qubit 0
    x(0)

    # Create Bell pair on (1, 2)
    h(1)
    cx(1, 2)

    # Bell-basis measurement on (0, 1)
    cx(0, 1)
    h(0)
    m0 = measure(0)
    m1 = measure(1)

    # Real-time classical feed-forward on qubit 2
    if m1 == 1:
        x(2)
    if m0 == 1:
        z(2)

    return measure(2)