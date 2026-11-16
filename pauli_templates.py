"""
Compile once, bind many: circuits that differ by one local Pauli.

The idea
--------
Every variant has the form   C_k = BACK . P_k . FRONT,   where P_k is a single
local Pauli on some qubit. Instead of compiling each C_k, put a PARAMETERIZED
"Pauli slot" on every qubit at that position:

        slot(q) = rx(b_q) . rz(a_q)          (a_q, b_q) in {0, pi}^2

    (0, 0)   -> I
    (0, pi)  -> X        (rx(pi)          = -i X)
    (pi, 0)  -> Z        (rz(pi)          = -i Z)
    (pi, pi) -> Y        (rx(pi) rz(pi)   =  i Y)     all up to global phase

Compile the template ONCE. The symbolic parameters survive compilation and act
as markers: the compiler tracks where each slot ends up through layout,
routing and basis translation. Each variant is then just a parameter binding,
plus a cheap linear-time 1q cleanup to remove the now-trivial slot gates.
That cleanup is a separate PassManager.run(), which silently drops the
circuit's layout metadata -- see compile_as_template() for the fix.

Why this is legitimate: layout, routing and two-qubit optimization -- the
expensive parts -- depend only on the two-qubit interaction structure, and a
local Pauli never changes that. Only single-qubit content differs between
variants.
"""
import time
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.transpiler import PassManager, generate_preset_pass_manager, CouplingMap
from qiskit.transpiler.passes import Optimize1qGatesDecomposition
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator

PAULI_ANGLES = {"I": (0.0, 0.0), "X": (0.0, np.pi), "Z": (np.pi, 0.0), "Y": (np.pi, np.pi)}


# ---------------------------------------------------------------------------
# Circuit construction
# ---------------------------------------------------------------------------
def random_layers(n, num_layers, seed):
    """Non-Clifford layers with non-local CX pairs, so routing has real work."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(num_layers):
        for q in range(n):
            qc.ry(rng.uniform(0, 2 * np.pi), q)
            qc.rz(rng.uniform(0, 2 * np.pi), q)
        perm = rng.permutation(n)
        for a, b in zip(perm[::2], perm[1::2]):
            qc.cx(int(a), int(b))
    return qc


def build_variant(front, back, qubit, pauli):
    """A concrete circuit: FRONT, then one local Pauli, then BACK."""
    qc = front.copy()
    getattr(qc, pauli.lower())(qubit)
    return qc.compose(back)


def build_template(front, back):
    """FRONT, then a parameterized Pauli slot on EVERY qubit, then BACK."""
    n = front.num_qubits
    a, b = ParameterVector("a", n), ParameterVector("b", n)
    qc = front.copy()
    for q in range(n):
        qc.rz(a[q], q)
        qc.rx(b[q], q)
    return qc.compose(back), a, b


def binding_for(a, b, qubit, pauli):
    """All slots set to identity except the chosen qubit."""
    values = {}
    for q in range(len(a)):
        av, bv = PAULI_ANGLES[pauli] if q == qubit else PAULI_ANGLES["I"]
        values[a[q]], values[b[q]] = av, bv
    return values


# ---------------------------------------------------------------------------
# The two strategies
# ---------------------------------------------------------------------------
def compile_separately(pm, front, back, variants):
    t0 = time.perf_counter()
    out = [pm.run(build_variant(front, back, q, p)) for q, p in variants]
    return out, {"total": time.perf_counter() - t0}


def compile_separately_batched(pm, front, back, variants):
    """Same work, but handed to PassManager.run as a list (it parallelises)."""
    circs = [build_variant(front, back, q, p) for q, p in variants]
    t0 = time.perf_counter()
    out = pm.run(circs)
    return out, {"total": time.perf_counter() - t0}


def compile_as_template(pm, target, front, back, variants):
    template, a, b = build_template(front, back)

    t0 = time.perf_counter()
    compiled = pm.run(template)                       # the ONE expensive call
    t_compile = time.perf_counter() - t0

    cleanup = PassManager([Optimize1qGatesDecomposition(target=target)])
    out, t_bind, t_clean = [], 0.0, 0.0
    for q, p in variants:
        t1 = time.perf_counter()
        bound = compiled.assign_parameters(binding_for(a, b, q, p), strict=False)
        t2 = time.perf_counter()
        cleaned = cleanup.run(bound)                  # linear-time 1q cleanup
        # A fresh PassManager.run() DROPS the layout metadata (initial layout,
        # final permutation). The gates are still right, but nothing downstream
        # could map physical qubits back to logical ones. Re-attach it.
        # (_layout is private; there is no public setter in Qiskit 2.5.)
        cleaned._layout = bound.layout
        out.append(cleaned)
        t3 = time.perf_counter()
        t_bind += t2 - t1
        t_clean += t3 - t2
    return out, {"compile_once": t_compile, "bind": t_bind, "cleanup": t_clean,
                 "total": t_compile + t_bind + t_clean}


def split_pass_manager(backend, level=3, seed=7):
    """Split the preset into a Pauli-INDEPENDENT front and a per-variant back.

    front = init + layout + routing + translation   (the expensive part:
            SabreLayout alone was ~56% of a level-3 compile in our profile)
    back  = only the fixed-point optimization loop  (TwoQubitPeephole etc.)

    The level-3 optimization stage also ends with VF2PostLayout -> ApplyLayout,
    a noise-aware re-placement that needs layout state a standalone run lacks,
    so it is dropped from the per-variant part.
    """
    front = generate_preset_pass_manager(level, backend=backend, seed_transpiler=seed)
    front.optimization = None
    tasks = generate_preset_pass_manager(level, backend=backend,
                                         seed_transpiler=seed).optimization.to_flow_controller().tasks
    assert [type(t).__name__ for t in tasks[:4]] == ["Size", "Depth", "MinimumPoint", "DoWhileController"]
    return front, PassManager(list(tasks[:4]))


def compile_hybrid(front_pm, back_pm, front, back, variants):
    """Bind AFTER routing, then run only the optimization loop per variant.

    Recovers the two-qubit optimizations that symbolic slots block, while
    still skipping layout and routing for every variant.
    """
    template, a, b = build_template(front, back)
    t0 = time.perf_counter()
    routed = front_pm.run(template)                   # the ONE expensive call
    t_once = time.perf_counter() - t0
    out = []
    for q, p in variants:
        bound = routed.assign_parameters(binding_for(a, b, q, p), strict=False)
        opt = back_pm.run(bound)
        opt._layout = bound.layout                    # same layout-drop fix as above
        out.append(opt)
    total = time.perf_counter() - t0
    return out, {"compile_once": t_once, "per_variant_total": total - t_once, "total": total}


# ---------------------------------------------------------------------------
def make_backend(rows, cols):
    edges = list(CouplingMap.from_grid(rows, cols).get_edges())
    return GenericBackendV2(rows * cols, basis_gates=["rz", "sx", "x", "cx"],
                            coupling_map=edges, seed=1)


def make_variants(n, count):
    paulis = ["X", "Y", "Z"]
    return [(k % n, paulis[k % 3]) for k in range(count)]


def quality(circs):
    cx = [c.count_ops().get("cx", 0) for c in circs]
    depth = [c.depth() for c in circs]
    size = [c.size() for c in circs]
    return np.mean(cx), np.min(cx), np.max(cx), np.mean(depth), np.mean(size)


if __name__ == "__main__":
    # ------------------------------------------------------------------ 1
    print("1. CORRECTNESS (8 qubits, every variant checked against its logical circuit)")
    be = make_backend(2, 4)
    pm = generate_preset_pass_manager(3, backend=be, seed_transpiler=7)
    front, back = random_layers(8, 6, seed=0), random_layers(8, 6, seed=1)
    variants = make_variants(8, 24)
    templ, _ = compile_as_template(pm, be.target, front, back, variants)
    ok = all(Operator.from_circuit(c).equiv(Operator(build_variant(front, back, q, p)))
             for c, (q, p) in zip(templ, variants))
    print(f"   template: all {len(variants)} variants equivalent: {ok}")
    fpm, bpm = split_pass_manager(be)
    hyb, _ = compile_hybrid(fpm, bpm, front, back, variants)
    ok = all(Operator.from_circuit(c).equiv(Operator(build_variant(front, back, q, p)))
             for c, (q, p) in zip(hyb, variants))
    print(f"   hybrid:   all {len(variants)} variants equivalent: {ok}\n")

    # ------------------------------------------------------------------ 2
    ROWS, COLS, L, N = 5, 6, 20, 60
    n = ROWS * COLS
    print(f"2. COST ({n} qubits on a {ROWS}x{COLS} grid, {L} layers, {N} variants, "
          f"optimization_level=3)")
    be = make_backend(ROWS, COLS)
    pm = generate_preset_pass_manager(3, backend=be, seed_transpiler=7)
    front, back = random_layers(n, L // 2, seed=0), random_layers(n, L - L // 2, seed=1)
    variants = make_variants(n, N)

    sep, t_sep = compile_separately(pm, front, back, variants)
    bat, t_bat = compile_separately_batched(pm, front, back, variants)
    tem, t_tem = compile_as_template(pm, be.target, front, back, variants)
    fpm, bpm = split_pass_manager(be)
    hyb, t_hyb = compile_hybrid(fpm, bpm, front, back, variants)

    print(f"\n   {'strategy':34s} {'wall time':>10s} {'per variant':>12s}")
    for name, t in [("separate, sequential", t_sep), ("separate, batched pm.run(list)", t_bat),
                    ("template: compile once + bind", t_tem),
                    ("hybrid: route once, optimize each", t_hyb)]:
        print(f"   {name:34s} {t['total']:9.2f}s {1000*t['total']/N:10.1f}ms")
    print(f"\n   template breakdown: compile once {t_tem['compile_once']:.2f}s | "
          f"bind {1000*t_tem['bind']/N:.1f}ms/variant | "
          f"1q cleanup {1000*t_tem['cleanup']/N:.1f}ms/variant")

    import os
    print(f"   (cpu cores visible to this process: {os.cpu_count()})")
    print(f"\n   {'strategy':34s} {'cx mean':>8s} {'cx min':>7s} {'cx max':>7s} "
          f"{'depth':>7s} {'size':>7s}")
    for name, circs in [("separate", sep), ("template", tem), ("hybrid", hyb)]:
        m, lo, hi, d, s = quality(circs)
        print(f"   {name:34s} {m:8.1f} {lo:7d} {hi:7d} {d:7.1f} {s:7.1f}")

    # ------------------------------------------------------------------ 3
    T = t_sep["total"] / N                                   # one full compile
    t_tmpl = (t_tem["bind"] + t_tem["cleanup"]) / N          # per-variant, template
    t_hy = t_hyb["per_variant_total"] / N                    # per-variant, hybrid
    print("\n3. SPEEDUP OVER SEPARATE COMPILATION vs NUMBER OF VARIANTS")
    print("   (computed from the measured constants above: ratio = N*T / (T_once + N*t))")
    print(f"   {'N':>5s} {'template':>10s} {'hybrid':>10s}")
    for k in (1, 2, 5, 10, 60, 1000):
        r1 = k * T / (t_tem["compile_once"] + k * t_tmpl)
        r2 = k * T / (t_hyb["compile_once"] + k * t_hy)
        print(f"   {k:5d} {r1:9.1f}x {r2:9.1f}x")
    print(f"   {'inf':>5s} {T / t_tmpl:9.1f}x {T / t_hy:9.1f}x")
