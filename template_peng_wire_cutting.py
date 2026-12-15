"""
Peng wire cutting with ONE cut, compiled two ways, checked against the exact answer.

    Peng, Harrow, Ozols, Wu, "Simulating Large Quantum Circuits on a Small
    Quantum Computer", arXiv:1904.00102

WHAT THE SCRIPT DOES
    1. EXACT       simulate the uncut circuit exactly                (the reference)
    2. PER-BRANCH  compile, from scratch, every different circuit that the 8 terms
                   of Peng's identity need: 3 upstream (one per measurement)
                   and 6 downstream (one per prepared state)         (9 compilations)
    3. TEMPLATE    compile each fragment ONCE, without its cut end point, then
                   bind the end point into the compiled circuit      (2 compilations)
    4. Run every circuit, knit the results together, compare with 1.

    Every compilation uses the same compiler (same optimization level, backend,
    seed and options), so the compile times can be compared directly.

HOW THE TIMES ARE MEASURED
    The work is repeated in ROUNDS rounds. In each round every task (each
    compilation, each binding) runs exactly once, in a fresh random order, so
    that periods in which the machine runs slower affect all tasks alike.
    Statistics are taken across rounds: the median, with a 95% confidence
    interval that assumes nothing about how the times are distributed
    (section 9). Qiskit is restricted to a single thread.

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
import os
os.environ["RAYON_NUM_THREADS"] = "1"    # one thread for Qiskit's compiled passes.
                                         # Must be set BEFORE qiskit is imported.
import math
import platform
import random
import statistics
import time

import qiskit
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
ROUNDS = 100     # timed rounds; every task runs once per round (at least ROUNDS = 6 for the confidence interval)
CLOCK = time.process_time   # time.perf_counter is the alternative: the time the process
                            # spent computing, not counting moments when the system paused it.
                            # wall clock is the alternative that counts the time actually elapsed.
SHOTS = None    # None: exact probabilities.   Specific_number: sampled counts

# Ballast: NOT part of the cut. It makes each compilation long, so that
# fixed overheads such as the timer and the function calls are negligible.
# It cannot remove noise that slows the whole machine down by some percentage:
# that is what the rounds and the confidence intervals are for.
# The script prints the run-to-run spread it actually observed.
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
#   Ballast A also acts on its own extra qubits, same for ballast B; they never
#   cross partitions, and the extra qubits are never measured.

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
#     observable  coefficient  prepared state
TERMS = [("I",        +0.5,        "0"),
         ("I",        +0.5,        "1"),
         ("X",        +0.5,        "+"),
         ("X",        -0.5,        "-"),
         ("Y",        +0.5,        "+i"),
         ("Y",        -0.5,        "-i"),
         ("Z",        +0.5,        "0"),
         ("Z",        -0.5,        "1")]

# The measurement basis for each observable. I and Z share the Z basis;
# the only difference is the sign of the |1> coefficient.
BASIS = {"I": "Z", "Z": "Z", "X": "X", "Y": "Y"}

# Each measurement is ultimately performed in Z, so we explicitly apply the
# local gates we need to change basis.
ROTATE_TO_Z = {"Z": [], "X": ["h"], "Y": ["sdg", "h"]}

# Each state is prepared in |0>, we achieve the rest by rotating it
PREPARE = {"0": [], "1": ["x"], "+": ["h"], "-": ["x", "h"], "+i": ["h", "s"], "-i": ["h", "sdg"]}

# The 16 terms need only 9 different circuits: 3 upstream, one per measurement
# basis, and 6 downstream, one per prepared state. The states 0 and 1 serve the
# I terms and the Z terms alike: it is the same circuit, so it is built and compiled once.
BASES = list(ROTATE_TO_Z)        # Z, X, Y
STATES = list(PREPARE)           # 0, 1, +, -, +i, -i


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

def upstream(basis=None):
    qc = QuantumCircuit(2 + BALLAST_QUBITS, 2)
    if UP_BALLAST:
        qc.compose(UP_BALLAST, qubits=range(2 + BALLAST_QUBITS), inplace=True)
    qc.cx(0, 1)
    if basis is not None:                          # end point: measure the cut wire
        for gate in ROTATE_TO_Z[basis]:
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

# We set qubits_initially_zero=False so that the downstream template is compiled WITHOUT
# its preparation, and the compiler must not assume the cut wire starts in |0>.
# Otherwise it may borrow that wire as a clean ancilla when synthesizing a wide
# gate, and every prepared branch becomes wrong. It is set for EVERY compilation,
# per-branch included, so that all of them run exactly the same passes.
# (The ballast has no gate wide enough to trigger this, so the script would give
#  the same results without it; a Toffoli with 5 controls does trigger it.)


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

def bind_measurement(compiled, basis, target):
    """Measure the cut wire on the physical qubit where it ENDS after routing."""
    qc = compiled.copy()
    wire = qc.layout.final_index_layout()[1]
    for gate in ROTATE_TO_Z[basis]:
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
# 8. KNITTING: recombine the 8 terms into the uncut distribution
# ======================================================================================
def knit(upstream_results, downstream_results):
    """upstream_results[basis]: results of the upstream circuit measured in that basis.
    downstream_results[state]: results of the downstream circuit prepared in that state.

    p(b0, b1, b2) = sum over terms  c * u(b0) * d(b1, b2)
        u(b0)     = sum over m of  sign(m) * P_upstream(q0 = b0, cut = m)
                    sign = always +1 for I; otherwise +1 if m=0 and -1 if m=1
        d(b1, b2) = P_downstream(q1 = b1, q2 = b2)
    """
    total = {}
    for observable, c, state in TERMS:
        u = {0: 0.0, 1: 0.0}
        for (b0, m), p in upstream_results[BASIS[observable]].items():
            sign = 1 if (observable == "I" or m == 0) else -1
            u[b0] += sign * p
        for b0, ub in u.items():
            for (b1, b2), pd in downstream_results[state].items():
                total[(b0, b1, b2)] = total.get((b0, b1, b2), 0.0) + c * ub * pd
    return total


# ======================================================================================
# 9. TIMING
# ======================================================================================
# Timings on a real machine are not independent draws from a bell curve: they are
# skewed, they drift, and consecutive runs resemble each other. In particular a
# machine goes through periods, lasting seconds, in which everything runs slower
# (another process is busy, the processor changes speed, ...).
# For this reasons, we perform the following:
#   * every task runs once per ROUND, in a random order that changes each round.
#     Such a slow period then falls on a random mix of per-branch and template
#     tasks, instead of penalizing whichever strategy happened to be timed then;
#   * one extra round is run first and discarded (warm-up);
#   * a total or a speedup is formed INSIDE each round, then summarized ACROSS rounds
#     by its median and a confidence interval for that median.

def measure(tasks):
    """tasks: {name: (function, argument, ...)}.
    Returns ({name: [seconds in round 1, round 2, ...]}, {name: result of the last call})."""
    order = list(tasks)
    shuffle = random.Random(SEED).shuffle          # fixed seed: the same orders on every execution
    times = {name: [] for name in tasks}
    results = {}
    for round_number in range(ROUNDS + 1):          # round 0 is the warm-up and is not recorded
        shuffle(order)
        for name in order:
            function, *arguments = tasks[name]
            start = CLOCK()
            results[name] = function(*arguments)
            elapsed = CLOCK() - start
            if round_number > 0:
                times[name].append(elapsed)
    return times, results

def median_ci(values, confidence=0.95): # 95% is roughly ±2σ for bell-shaped errors
    """The median of the measured values, and an interval that contains the TRUE
    median (the one infinitely many measurements would give) with probability
    at least `confidence`. Returns (median, low, high).

    How it works, for n = 10 values sorted as x(1) <= x(2) <= ... <= x(10):
      * The convention is to use the narrowest interval that reaches the stated confidence.
      * We set the stated confidence to be 95% (roughly ±2σ for bell-shaped errors)
      * For example, with one round, the interval [x(2), x(9)] contains the true median
        with probability 97.9%, [x(3), x(8)] with 89.1%, and [x(1), x(10)] with 99.8%
    [x(r), x(n+1-r)] still has probability >= `confidence`.

    The only assumption is that the n values are independent of each other."""
    x = sorted(values)
    n = len(x)
    r, tail = 0, 0.0
    for k in range(n // 2):
        tail += math.comb(n, k) / 2 ** n            # P(Binomial(n, 1/2) <= k)
        if 1 - 2 * tail < confidence:
            break
        r = k + 1
    if r == 0:
        raise ValueError(f"{n} values are too few for a {confidence:.0%} interval: use ROUNDS >= 6")
    return statistics.median(x), x[r - 1], x[n - r]

def show(values, unit=" ms", decimals=0):
    """'median [low, high]': the median and its 95% confidence interval."""
    scale = 1000 if unit == " ms" else 1
    m, low, high = median_ci(values)
    return f"{scale * m:.{decimals}f}{unit} [{scale * low:.{decimals}f}, {scale * high:.{decimals}f}]"

def spread(values):
    """How much single runs scatter, as a fraction of the median: the scaled median
    absolute deviation. The factor 1.4826 makes it equal to the standard deviation
    for normally distributed values, while a few stray runs barely move it."""
    m = statistics.median(values)
    return 1.4826 * statistics.median(abs(v - m) for v in values) / m

def two_qubit_gates(circ):
    return sum(1 for inst in circ.data if inst.operation.num_qubits == 2)


# ======================================================================================
if __name__ == "__main__":
    print(f"Python {platform.python_version()}, Qiskit {qiskit.__version__}, {platform.platform()}, single thread")
    print(f"optimization level {OPT_LEVEL}, ballast {BALLAST_QUBITS} qubits and depth={BALLAST_DEPTH} per fragment, "
          f"{'exact probabilities' if not SHOTS else f'{SHOTS} shots'}")
    print(f"times: {CLOCK.__name__}, median over {ROUNDS} rounds [95% confidence interval of the median]\n")

    print("THE 8 TERMS AND THE CIRCUITS THEY USE")
    print(f"   {'term':>4s} {'O_i':>3s} {'rho_i':>5s} {'c_i':>5s}   {'upstream circuit':<17s} downstream circuit")
    for k, (observable, c, state) in enumerate(TERMS):
        print(f"   {k + 1:>4d} {observable:>3s} {state:>5s} {c:+5.1f}   {'measure ' + BASIS[observable]:<17s} prepare {state}")
    print(f"   {len(BASES) + len(STATES)} different circuits: {len(BASES)} upstream + {len(STATES)} downstream"
          f" (Z and I share Z-basis measurement and eigenstates)\n")

    up_compiler, up_target = make_compiler(2 + BALLAST_QUBITS)
    down_compiler, down_target = make_compiler(2 + BALLAST_QUBITS)

    # Build every circuit BEFORE timing anything: only compilation and binding are timed.
    branch_up = {basis: upstream(basis) for basis in BASES}
    branch_down = {state: downstream(state) for state in STATES}
    template_up, template_down = upstream(), downstream()
    compiled_up = up_compiler.run(template_up)             # the bindings are timed on these two
    compiled_down = down_compiler.run(template_down)

    # ---------------------------------------------------------------- 1. exact
    exact = run(uncut_circuit(), exact=True)

    # ---------------------------------------------------------------- 2. time every task
    tasks = {("template", "up"): (up_compiler.run, template_up),
             ("template", "down"): (down_compiler.run, template_down)}
    for basis in BASES:
        tasks["branch", "up", basis] = (up_compiler.run, branch_up[basis])
        tasks["bind", "up", basis] = (bind_measurement, compiled_up, basis, up_target)
    for state in STATES:
        tasks["branch", "down", state] = (down_compiler.run, branch_down[state])
        tasks["bind", "down", state] = (bind_preparation, compiled_down, state, down_target)
    times, results = measure(tasks)

    # With a fixed seed the compiler is deterministic, so the templates compiled
    # during the timed rounds are identical to the ones the bindings were timed on.
    assert results["template", "up"] == compiled_up and results["template", "down"] == compiled_down
    perbranch_up = {basis: results["branch", "up", basis] for basis in BASES}
    perbranch_down = {state: results["branch", "down", state] for state in STATES}
    bound_up = {basis: results["bind", "up", basis] for basis in BASES}
    bound_down = {state: results["bind", "down", state] for state in STATES}

    # ---------------------------------------------------------------- 3. report the times
    print("LINE-CONNECTIVITY: one compilation for every different circuit")
    for basis in BASES:
        print(f"   upstream,   measure {basis:<3s} {show(times['branch', 'up', basis]):>24s}")
    for state in STATES:
        print(f"   downstream, prepare {state:<3s} {show(times['branch', 'down', state]):>24s}")

    print("\nLINE-CONNECTIVITY|TEMPLATE: each fragment compiled once, end points bound afterwards")
    print(f"   upstream template       {show(times['template', 'up']):>24s}")
    print(f"   downstream template     {show(times['template', 'down']):>24s}")
    for basis in BASES:
        print(f"   bind measure {basis:<3s}        {show(times['bind', 'up', basis], decimals=1):>24s}")
    for state in STATES:
        print(f"   bind prepare {state:<3s}        {show(times['bind', 'down', state], decimals=1):>24s}")

    # ----------------------------------------------------------- sanity checks
    def per_round(names):
        """The total time of the named tasks, separately in every round."""
        return [sum(times[name][r] for name in names) for r in range(ROUNDS)]

    compiling = [name for name in tasks if name[0] == "branch"]
    binding = [name for name in tasks if name[0] == "bind"]
    templates = [("template", "up"), ("template", "down")]
    slow, fast = per_round(compiling), per_round(templates + binding)
    speedup = [a / b for a, b in zip(slow, fast)]
    # we don't care about the fastest speedup, but if you really care you can print the following line:
    # quickest = sum(min(times[n]) for n in compiling) / sum(min(times[n]) for n in templates + binding)

    # Does a compilation take the same time with and without its end point?
    # Compare like with like: upstream with upstream, downstream with downstream.
    def branch_over_template(side, keys):
        mean_branch = [t / len(keys) for t in per_round([("branch", side, key) for key in keys])]
        return [b / t for b, t in zip(mean_branch, times["template", side])]

    one_binding = [t / len(binding) for t in per_round(binding)]
    one_compilation = [t / len(compiling) for t in slow]
    noise = statistics.median(spread(times[name]) for name in compiling + templates)

    print("\nSANITY CHECKS:")
    print(f"   ratio of (line)/(line|template) compile time. Same compiler, so should be compatible with 1:")
    print(f"      upstream:     {show(branch_over_template('up', BASES), '', 3)}")
    print(f"      downstream:   {show(branch_over_template('down', STATES), '', 3)}")
    print(f"   compilation times scatter around their median by typically: {100 * noise:.1f}%")
    half = ROUNDS // 2
    print(f"   drift check, first half of the rounds vs second half: \n"
          f"      time: {statistics.median(slow[:half]):.2f} s vs {statistics.median(slow[-half:]):.2f} s, "
          f"speedup: {statistics.median(speedup[:half]):.2f}x vs {statistics.median(speedup[-half:]):.2f}x")
    gates_pb = statistics.mean(two_qubit_gates(perbranch_up[BASIS[o]]) + two_qubit_gates(perbranch_down[s]) for o, c, s in TERMS)
    gates_t = statistics.mean(two_qubit_gates(bound_up[BASIS[o]]) + two_qubit_gates(bound_down[s]) for o, c, s in TERMS)
    print(f"   two-qubit gates per term: line {gates_pb:.0f}, line|template {gates_t:.0f}\n")


    # ----------------------------------------------- 4. probability check and results
    def run_all(circuits):
        return {key: run(circuit) for key, circuit in circuits.items()}

    no_compiler = knit(run_all(branch_up), run_all(branch_down))
    knit_perbranch = knit(run_all(perbranch_up), run_all(perbranch_down))
    knit_template = knit(run_all(bound_up), run_all(bound_down))

    print("PROBABILITIES:")
    print(f"   {'bits':>5s} {'exact':>9s} {'all-to-all':>18s} {'line':>11s} {'line|template':>9s}")
    shown = sorted({k for d in (exact, knit_perbranch, knit_template) for k, v in d.items() if abs(v) > 1e-12},
                   key=lambda bits: bits[::-1])
    for bits in shown:
        print(f"   {''.join(map(str, bits[::-1])):>5s} {exact.get(bits, 0):9.5f} {no_compiler.get(bits, 0):18.5f}"
              f" {knit_perbranch.get(bits, 0):11.5f} {knit_template.get(bits, 0):9.5f}")
    every = set(exact) | set(no_compiler) | set(knit_perbranch) | set(knit_template)
    for name, dist in [("all-to-all", no_compiler), ("line", knit_perbranch), ("line|template", knit_template)]:
        error = max(abs(dist.get(b, 0) - exact.get(b, 0)) for b in every)
        print(f"   {name:18s}  max |p - p_exact| = {error:.1e}")


    print(f"\n----------------- \n MAIN RESULTS:")
    print(f"   line:            {len(compiling)} compilations                {show(slow, ' s', 2)}")
    print(f"   line|template:   2 compilations + {len(binding)} bindings   {show(fast, ' s', 2)}")
    # One compilation of each fragment, pooling the line and line|template compilations of the
    # same fragment (only reasonable if ratio is compatible with 1, checked before)
    for side, keys, label in (("up", BASES, "upstream"), ("down", STATES, "downstream")):
        pooled = [("branch", side, key) for key in keys] + [("template", side)]
        one = [t / len(pooled) for t in per_round(pooled)]
        print(f"   {'one ' + label + ' compilation, pooled':49s}{show(one)}")
    print(f"   one binding:     {show(one_binding, decimals=1)}"
          f" = {100 * statistics.median(one_binding) / statistics.median(one_compilation):.1f}% of one compilation")
    print(f"   speedup:                                   {show(speedup, 'x', 2)}")
    print(f"-----------------")
