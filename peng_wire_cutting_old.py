"""
Peng wire cutting with ONE cut, compiled two ways, checked against the exact answer.

    Peng, Harrow, Ozols, Wu, "Simulating Large Quantum Circuits on a Small
    Quantum Computer", arXiv:1904.00102

WHAT THE SCRIPT DOES
    1. EXACT       simulate the uncut circuit exactly                (the reference)
    2. PER-BRANCH  for each of the 8 terms of Peng's identity, compile both
                   fragments from scratch                            (16 compilations)
    3. TEMPLATE    compile each fragment ONCE, without its cut end point, then
                   bind the end point into the compiled circuit      (2 compilations)
    4. Run every branch, knit the results together, compare with 1.

    Every compilation uses the same compiler (same optimization level, backend,
    seed and options), so the compile times can be compared directly.

PENG'S IDENTITY, for the (unnormalized) state A of the cut wire
    A = 1/2 [ Tr(A I) I + Tr(A X) X + Tr(A Y) Y + Tr(A Z) Z ]
    and each Pauli is a difference of projectors onto its eigenstates:
        I = |0><0| + |1><1|        X = |+><+| - |-><-|
        Y = |+i><+i| - |-i><-i|    Z = |0><0| - |1><1|
    so A = sum over 8 terms of  c * Tr(A O) * rho,  with c = +1/2 or -1/2.
        Tr(A O)  ->  MEASURE O at the end of the upstream fragment
        rho      ->  PREPARE rho at the start of the downstream fragment

Tested with Qiskit 2.6.2.
"""
import statistics
import time

from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.primitives import StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap, PassManager, generate_preset_pass_manager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition


# ======================================================================================
# 1. SETTINGS
# ======================================================================================
OPT_LEVEL = 3
SEED = 11
REPEATS = 10        # every reported time: median of REPEATS runs +- their standard deviation
SHOTS = None       # None: exact probabilities.   e.g. 20000: sampled counts

# Ballast: NOT part of the cut. It only makes each compilation slow enough that
# operating-system noise is negligible. Measured at level 3 on 8-qubit fragments:
#     depth 150 -> ~0.3 s per compilation, spread ~9%
#     depth 300 -> ~0.9 s per compilation, spread ~2.5%
# Set BALLAST_DEPTH = 0 to get back the bare 3-qubit example.
BALLAST_QUBITS = 6     # extra qubits attached to EACH fragment
BALLAST_DEPTH = 300

def ballast(seed):
    """One random entangling block (1-, 2- and 3-qubit gates)."""
    return random_circuit(2 + BALLAST_QUBITS, BALLAST_DEPTH, max_operands=3, seed=seed)

UP_BALLAST = ballast(1234) if BALLAST_DEPTH else None
DOWN_BALLAST = ballast(5678) if BALLAST_DEPTH else None


# ======================================================================================
# 2. THE CIRCUIT AND WHERE IT IS CUT
# ======================================================================================
#
#   q0  --[ ballast A ]--o-----------X---M
#                        |
#   q1  --[ ballast A ]--X--  CUT  --o--[ ballast B ]--M
#                                    |
#   q2  -----------------------------X--[ ballast B ]--M
#
#   Ballast A also acts on its own extra qubits, ballast B on its own; they never
#   touch the other side of the cut, and the extra qubits are never measured.
#   Ballast A puts an entangled state on the cut wire, so all 8 terms of the
#   identity matter (in the bare example the X and Y terms vanish).

A_EXTRA = list(range(3, 3 + BALLAST_QUBITS))
B_EXTRA = list(range(3 + BALLAST_QUBITS, 3 + 2 * BALLAST_QUBITS))

def uncut_circuit():
    qc = QuantumCircuit(3 + 2 * BALLAST_QUBITS, 3)
    if UP_BALLAST:
        qc.compose(UP_BALLAST, qubits=[0, 1] + A_EXTRA, inplace=True)
    qc.cx(0, 1)
    #                                    <-- the cut: qubit 1, here
    qc.cx(1, 2)
    qc.x(0)
    if DOWN_BALLAST:
        qc.compose(DOWN_BALLAST, qubits=[1, 2] + B_EXTRA, inplace=True)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


# ======================================================================================
# 3. PENG'S IDENTITY: THE 8 TERMS
# ======================================================================================
#          observable  coefficient  prepared state
TERMS = [("I",        +0.5,        "0"),
         ("I",        +0.5,        "1"),
         ("X",        +0.5,        "+"),
         ("X",        -0.5,        "-"),
         ("Y",        +0.5,        "+i"),
         ("Y",        -0.5,        "-i"),
         ("Z",        +0.5,        "0"),
         ("Z",        -0.5,        "1")]

# To measure an observable: rotate it onto Z, then measure in the computational
# basis. Outcome 0 means eigenvalue +1. I and Z need no rotation.
ROTATE_TO_Z = {"I": [], "Z": [], "X": ["h"], "Y": ["sdg", "h"]}

# Gates that turn |0> into each prepared state.
PREPARE = {"0": [], "1": ["x"], "+": ["h"], "-": ["x", "h"], "+i": ["h", "s"], "-i": ["h", "sdg"]}


# ======================================================================================
# 4. THE TWO FRAGMENTS   (end point None = the TEMPLATE, compiled without it)
# ======================================================================================
# Each fragment is its own, smaller circuit, so its qubits are renumbered from 0.
# (With BALLAST_QUBITS = 6 the original circuit has 15 qubits: 0-2 are the example,
#  3-8 are ballast A, 9-14 are ballast B.)
#
#   UPSTREAM fragment
#     its qubit 0      = original q0
#     its qubit 1      = original q1, BEFORE the cut   (the cut wire)
#     its qubits 2..   = ballast A                     (never measured)
#     classical bit 0  = final value of q0      -> b0 of the answer
#     classical bit 1  = outcome on the cut wire -> only its sign is used, in knit()
#
#   DOWNSTREAM fragment
#     its qubit 0      = original q1, AFTER the cut    (starts from the prepared state)
#     its qubit 1      = original q2
#     its qubits 2..   = ballast B                     (never measured)
#     classical bit 0  = final value of q1      -> b1 of the answer
#     classical bit 1  = final value of q2      -> b2 of the answer

def upstream(observable=None):
    qc = QuantumCircuit(2 + BALLAST_QUBITS, 2)
    if UP_BALLAST:
        qc.compose(UP_BALLAST, qubits=range(2 + BALLAST_QUBITS), inplace=True)
    qc.cx(0, 1)
    if observable is not None:                     # end point: measure the cut wire
        for gate in ROTATE_TO_Z[observable]:
            getattr(qc, gate)(1)
        qc.measure(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    return qc

def downstream(state=None):
    qc = QuantumCircuit(2 + BALLAST_QUBITS, 2)
    if state is not None:                          # end point: prepare the cut wire
        for gate in PREPARE[state]:
            getattr(qc, gate)(0)
    qc.cx(0, 1)
    if DOWN_BALLAST:
        qc.compose(DOWN_BALLAST, qubits=range(2 + BALLAST_QUBITS), inplace=True)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc


# ======================================================================================
# 5. ONE COMPILER, USED FOR EVERY COMPILATION
# ======================================================================================
def make_compiler(num_qubits):
    """A device with line connectivity, so routing has real work to do."""
    backend = GenericBackendV2(num_qubits, basis_gates=["rz", "sx", "x", "cx"],
                               coupling_map=list(CouplingMap.from_line(num_qubits).get_edges()),
                               seed=3)
    compiler = generate_preset_pass_manager(OPT_LEVEL, backend=backend, seed_transpiler=SEED,
                                            qubits_initially_zero=False)
    return compiler, backend.target

# Why qubits_initially_zero=False: the downstream template is compiled WITHOUT
# its preparation, so the compiler must not assume the cut wire starts in |0>.
# Otherwise it may borrow that wire as a clean ancilla when synthesizing a wide
# gate, and every prepared branch becomes wrong. It is set for EVERY compilation,
# per-branch included, so that all of them run exactly the same passes.


# ======================================================================================
# 6. BINDING THE END POINTS INTO A COMPILED TEMPLATE
# ======================================================================================
def tidy(circ, target):
    """Finish what binding started, so the result is a device-ready circuit.

    1. Binding inserts gates such as h and sdg, which are not in the device's
       gate set. One cheap pass rewrites each run of single-qubit gates into
       device gates (two-qubit gates are untouched).
    2. Running any PassManager returns a NEW circuit without the layout record
       (which physical qubit holds which fragment qubit). We copy it back.
       Qiskit only lets you READ circuit.layout (it has no setter), so we write
       the private attribute _layout directly; this may break in a future
       Qiskit version.

    The simulation in this script would work without either step. They are here
    so that the template strategy outputs the same kind of circuit as per-branch
    compilation, and their cost is counted in the binding time."""
    out = PassManager([Optimize1qGatesDecomposition(target=target)]).run(circ)
    out._layout = circ.layout
    return out

def bind_measurement(compiled, observable, target):
    """Measure the cut wire on the physical qubit where it ENDS after routing."""
    qc = compiled.copy()
    wire = qc.layout.final_index_layout()[1]
    for gate in ROTATE_TO_Z[observable]:
        getattr(qc, gate)(wire)
    qc.measure(wire, 1)
    return tidy(qc, target)

def bind_preparation(compiled, state, target):
    """Prepare the cut wire on the physical qubit where it STARTS, before everything."""
    qc = compiled.copy()
    wire = qc.layout.initial_index_layout()[0]
    prep = QuantumCircuit(1)
    for gate in PREPARE[state]:
        getattr(prep, gate)(0)
    qc.compose(prep, qubits=[wire], front=True, inplace=True)
    return tidy(qc, target)


# ======================================================================================
# 7. RUNNING A CIRCUIT: the probabilities of its classical bits
# ======================================================================================
def run(circ, exact=False):
    """Returns {(clbit 0, clbit 1, ...): probability}. Exact unless SHOTS is set."""
    if SHOTS and not exact:
        result = StatevectorSampler(seed=7).run([circ], shots=SHOTS).result()[0]
        counts = next(iter(result.data.values())).get_counts()
        return {tuple(int(b) for b in reversed(key)): n / SHOTS for key, n in counts.items()}
    measured_into = {}                                     # physical qubit -> clbit
    for inst in circ.data:
        if inst.operation.name == "measure":
            measured_into[circ.find_bit(inst.qubits[0]).index] = circ.find_bit(inst.clbits[0]).index
    qubits = list(measured_into)
    probs = Statevector(circ.remove_final_measurements(inplace=False)).probabilities(qubits)
    out = {}
    for index, p in enumerate(probs):
        if p > 1e-15:
            bits = [0] * circ.num_clbits
            for k, q in enumerate(qubits):
                bits[measured_into[q]] = (index >> k) & 1
            out[tuple(bits)] = out.get(tuple(bits), 0.0) + p
    return out


# ======================================================================================
# 8. KNITTING: recombine the 8 branches into the uncut distribution
# ======================================================================================
def knit(upstream_results, downstream_results):
    """upstream_results[k], downstream_results[k]: results of the k-th term.

    p(b0, b1, b2) = sum over terms  c * u(b0) * d(b1, b2)
        u(b0)     = sum over m of  sign(m) * P_upstream(q0 = b0, cut = m)
                    sign = +1 always for I; +1 if m == 0 and -1 if m == 1 otherwise
        d(b1, b2) = P_downstream(q1 = b1, q2 = b2)
    """
    total = {}
    for k, (observable, c, state) in enumerate(TERMS):
        u = {0: 0.0, 1: 0.0}
        for (b0, m), p in upstream_results[k].items():
            sign = 1 if (observable == "I" or m == 0) else -1
            u[b0] += sign * p
        for b0, ub in u.items():
            for (b1, b2), pd in downstream_results[k].items():
                total[(b0, b1, b2)] = total.get((b0, b1, b2), 0.0) + c * ub * pd
    return total


# ======================================================================================
# 9. TIMING
# ======================================================================================
def timed(function, *args):
    """Run REPEATS times. Returns the last result, the median time and the
    standard deviation of the times, both in seconds (std is 0 if REPEATS < 2)."""
    times, result = [], None
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = function(*args)
        times.append(time.perf_counter() - start)
    spread = statistics.stdev(times) if len(times) > 1 else 0.0
    return result, statistics.median(times), spread

def ms(value, spread, decimals=0):
    """Format a time in seconds as 'value +- spread ms'."""
    return f"{1000 * value:.{decimals}f} +- {1000 * spread:.1f} ms"

def combined(spreads):
    """Spread of a SUM of independent timings: square root of the sum of squares."""
    return sum(s ** 2 for s in spreads) ** 0.5

def typical(spreads):
    """Typical spread of ONE timing among several: root mean square."""
    return (sum(s ** 2 for s in spreads) / len(spreads)) ** 0.5

def two_qubit_gates(circ):
    return sum(1 for inst in circ.data if inst.operation.num_qubits == 2)


# ======================================================================================
if __name__ == "__main__":
    print(f"optimization level {OPT_LEVEL}, times = median +- standard deviation of {REPEATS} runs, ballast "
          f"{BALLAST_QUBITS} qubits x depth {BALLAST_DEPTH} per fragment, "
          f"{'exact probabilities' if not SHOTS else f'{SHOTS} shots'}\n")

    up_compiler, up_target = make_compiler(2 + BALLAST_QUBITS)
    down_compiler, down_target = make_compiler(2 + BALLAST_QUBITS)

    # Build every circuit BEFORE timing anything: only compilation is timed.
    branch_up = [upstream(observable) for observable, c, state in TERMS]
    branch_down = [downstream(state) for observable, c, state in TERMS]
    template_up, template_down = upstream(), downstream()
    up_compiler.run(template_up)                   # warm-up, not timed
    down_compiler.run(template_down)

    # ---------------------------------------------------------------- 1. exact
    exact = run(uncut_circuit(), exact=True)

    # ---------------------------------------------------------------- 2. per-branch
    print("PER-BRANCH: both fragments compiled for every term")
    print(f"   {'term':>4s} {'O_i':>2s} {'rho_i':>3s} {'c_i':>5s} {'compile up':>18s} {'compile down':>18s}")
    perbranch_up, perbranch_down, perbranch_times, perbranch_spreads = [], [], [], []
    for k, (observable, c, state) in enumerate(TERMS):
        cu, tu, su = timed(up_compiler.run, branch_up[k])
        cd, td, sd = timed(down_compiler.run, branch_down[k])
        perbranch_up.append(cu); perbranch_down.append(cd)
        perbranch_times += [tu, td]; perbranch_spreads += [su, sd]
        print(f"   {k + 1:>4d} {observable:>2s} {state:>3s} {c:+8.1f} {ms(tu, su):>18s} {ms(td, sd):>18s}")
    perbranch_total, perbranch_total_spread = sum(perbranch_times), combined(perbranch_spreads)
    print(f"   total: 16 compilations = {perbranch_total:.2f} +- {perbranch_total_spread:.2f} s\n")

    # ---------------------------------------------------------------- 3. template
    print("TEMPLATE: each fragment compiled once, end points bound afterwards")
    compiled_up, t_up, s_up = timed(up_compiler.run, template_up)
    compiled_down, t_down, s_down = timed(down_compiler.run, template_down)
    print(f"   compile upstream template   {ms(t_up, s_up):>18s}   (once)")
    print(f"   compile downstream template {ms(t_down, s_down):>18s}   (once)")
    print(f"   {'term':>4s} {'O_i':>2s} {'rho_i':>3s} {'bind measurement':>18s} {'bind preparation':>18s}")
    template_up_runs, template_down_runs, bind_times, bind_spreads = [], [], [], []
    for k, (observable, c, state) in enumerate(TERMS):
        bu, tbu, sbu = timed(bind_measurement, compiled_up, observable, up_target)
        bd, tbd, sbd = timed(bind_preparation, compiled_down, state, down_target)
        template_up_runs.append(bu); template_down_runs.append(bd)
        bind_times += [tbu, tbd]; bind_spreads += [sbu, sbd]
        print(f"   {k + 1:>4d} {observable:>2s} {state:>3s} {ms(tbu, sbu, 1):>18s} {ms(tbd, sbd, 1):>18s}")
    template_total = t_up + t_down + sum(bind_times)
    template_total_spread = combined([s_up, s_down] + bind_spreads)
    print(f"   total: 2 compilations + 16 bindings = {template_total:.2f} +- {template_total_spread:.2f} s\n")

    # ---------------------------------------------------------------- comparison
    # For "one compilation", the +- is the typical spread of a SINGLE compilation
    # (root mean square of the individual spreads), not the error of the mean.
    # Totals and the speedup assume the individual timings are independent.
    print("COMPARISON")
    print(f"   one compilation, per-branch (mean of 16): "
          f"{ms(statistics.mean(perbranch_times), typical(perbranch_spreads))}")
    print(f"   one compilation, template   (mean of 2):  "
          f"{ms((t_up + t_down) / 2, typical([s_up, s_down]))}   <- same compiler, so these should match")
    print(f"   one binding (mean of 16):                 "
          f"{ms(statistics.mean(bind_times), typical(bind_spreads), 1)}")
    speedup = perbranch_total / template_total
    speedup_spread = speedup * ((perbranch_total_spread / perbranch_total) ** 2
                                + (template_total_spread / template_total) ** 2) ** 0.5
    print(f"   total: per-branch {perbranch_total:.2f} +- {perbranch_total_spread:.2f} s vs template "
          f"{template_total:.2f} +- {template_total_spread:.2f} s  ->  {speedup:.1f} +- {speedup_spread:.1f}x faster")
    gates_pb = statistics.mean(two_qubit_gates(a) + two_qubit_gates(b) for a, b in zip(perbranch_up, perbranch_down))
    gates_t = statistics.mean(two_qubit_gates(a) + two_qubit_gates(b) for a, b in zip(template_up_runs, template_down_runs))
    print(f"   two-qubit gates per branch: per-branch {gates_pb:.0f}, template {gates_t:.0f}\n")

    # ---------------------------------------------------------------- 4. results
    no_compiler = knit([run(c) for c in branch_up], [run(c) for c in branch_down])
    knit_perbranch = knit([run(c) for c in perbranch_up], [run(c) for c in perbranch_down])
    knit_template = knit([run(c) for c in template_up_runs], [run(c) for c in template_down_runs])

    print("RESULTS  (bit string b2 b1 b0)")
    print(f"   {'bits':>5s} {'exact':>9s} {'Peng, no compiler':>18s} {'per-branch':>11s} {'template':>9s}")
    shown = sorted({k for d in (exact, knit_perbranch, knit_template) for k, v in d.items() if abs(v) > 1e-12},
                   key=lambda bits: bits[::-1])
    for bits in shown:
        print(f"   {''.join(map(str, bits[::-1])):>5s} {exact.get(bits, 0):9.5f} {no_compiler.get(bits, 0):18.5f}"
              f" {knit_perbranch.get(bits, 0):11.5f} {knit_template.get(bits, 0):9.5f}")
    every = set(exact) | set(no_compiler) | set(knit_perbranch) | set(knit_template)
    for name, dist in [("Peng, no compiler", no_compiler), ("per-branch", knit_perbranch), ("template", knit_template)]:
        error = max(abs(dist.get(b, 0) - exact.get(b, 0)) for b in every)
        print(f"   {name:18s}  max |p - exact| = {error:.1e}")
