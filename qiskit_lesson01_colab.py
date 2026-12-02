# Lesson 01: all lecture code in one cell (Colab or Jupyter).
# Paste everything into ONE cell and run it.

%pip install -q qiskit sympy

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from IPython.display import display

def show(title):
    print("\n" + "=" * 60 + "\n" + title + "\n" + "=" * 60)


# ============================================================
# SITTING 1
# ============================================================
# ============================================================
# SITTING 1: classical states and probability vectors
# (runs after setup.py; uses only numpy, itertools and Statevector)
# ============================================================
show("Step 1: Classical state sets\n        a system X and its finite, nonempty set Σ of classical states")
from itertools import product as s1_product

s1_bit   = [0, 1]
s1_suits = ['♣', '♦', '♥', '♠']
s1_die   = [1, 2, 3, 4, 5, 6]
s1_fan   = ['high', 'medium', 'low', 'off']
for s1_name, s1_S in [("bit", s1_bit), ("suit", s1_suits), ("die", s1_die), ("fan switch", s1_fan)]:
    print(f"{s1_name:11s} Σ = {s1_S}   |Σ| = {len(s1_S)}")

# 'on' is not a classical state of the fan: it overlaps high, medium and low.
# It is an EVENT (a subset of Σ), not one more element.
s1_on = {'high', 'medium', 'low'}
print("'on' as a subset of the fan's Σ:", [s for s in s1_fan if s in s1_on], "-> 3 states, not a new one")

# checkpoint: a red die and a blue die, viewed as ONE system whose state is (red, blue)
s1_pair = list(s1_product(s1_die, s1_die))
print("(red, blue) dice as one system: |Σ| =", len(s1_pair), "= 6 × 6;  first three:", s1_pair[:3])
print("(3, 5) and (5, 3) are different states?", (3, 5) != (5, 3))
print("if the dice could not be told apart: |Σ| would be", len({tuple(sorted(p)) for p in s1_pair}))

show("Step 2: Probabilistic states as probability vectors\n        entries ≥ 0 and entries add to 1, ordered by Σ")
def s1_is_prob(v):
    # a probability vector: real, every entry >= 0, entries add to 1
    v = np.asarray(v, dtype=float)
    return bool(np.all(v >= -1e-12) and np.isclose(v.sum(), 1.0))

s1_v = np.array([3/4, 1/4])          # Pr(X=0) = 3/4 on top, Pr(X=1) = 1/4 below
print("v =", s1_v, "  probability vector?", s1_is_prob(s1_v))
print("same knowledge with the order (1, 0):", s1_v[::-1], " <- the order must be fixed first")
for s1_bad in ([1/2, 2/3], [5/4, -1/4]):
    print(np.round(s1_bad, 4), " sum =", round(sum(s1_bad), 4), "  probability vector?", s1_is_prob(s1_bad))

# checkpoint: suits in the order (♣, ♦, ♥, ♠), v = (1/4, 1/3, ?, 1/6)
s1_known = [1/4, 1/3, 1/6]
s1_heart = 1 - sum(s1_known)
s1_vs = np.array([1/4, 1/3, s1_heart, 1/6])
print("missing ♥ entry = 1 − (1/4 + 1/3 + 1/6) =", round(s1_heart, 4))
print("suit vector", np.round(s1_vs, 4), "  probability vector?", s1_is_prob(s1_vs))

show("Step 3: Dirac notation for classical states\n        |a> = column with a 1 in entry a,  <a| = the matching row")
def s1_ket(a, Sigma):
    # |a>: a column (n × 1) with 1 in the entry of a, 0 elsewhere
    k = np.zeros((len(Sigma), 1))
    k[Sigma.index(a), 0] = 1
    return k

def s1_bra(a, Sigma):
    # <a|: the row (1 × n) with 1 in the entry of a
    return s1_ket(a, Sigma).T

s1_k0, s1_k1 = s1_ket(0, s1_bit), s1_ket(1, s1_bit)
s1_b0, s1_b1 = s1_bra(0, s1_bit), s1_bra(1, s1_bit)
print("|0> =", s1_k0.ravel(), " shape", s1_k0.shape, "   <0| =", s1_b0.ravel(), " shape", s1_b0.shape)
for s1_a, s1_ba in [(0, s1_b0), (1, s1_b1)]:
    for s1_b, s1_kb in [(0, s1_k0), (1, s1_k1)]:
        print(f"<{s1_a}|{s1_b}> =", (s1_ba @ s1_kb).item(), " (a 1×1 matrix, i.e. a number)")
print("|0><1| =\n", s1_k0 @ s1_b1, "  shape", (s1_k0 @ s1_b1).shape)

s1_v_col = 3/4 * s1_k0 + 1/4 * s1_k1           # v = (3/4)|0> + (1/4)|1>
print("(3/4)|0> + (1/4)|1> =", s1_v_col.ravel())
print("<1|v> =", (s1_b1 @ s1_v_col).item(), "   (<0| + <1|) v =", ((s1_b0 + s1_b1) @ s1_v_col).item())
print("Qiskit's |0> and |1> are the same columns:",
      Statevector.from_label('0').data.real, Statevector.from_label('1').data.real)

# checkpoint: a die with v = (1/2)|6> + (1/10)(|1> + |2> + |3> + |4> + |5>)
s1_v_die = 1/2 * s1_ket(6, s1_die) + sum(1/10 * s1_ket(a, s1_die) for a in [1, 2, 3, 4, 5])
s1_even_row = s1_bra(2, s1_die) + s1_bra(4, s1_die) + s1_bra(6, s1_die)
print("die v =", np.round(s1_v_die.ravel(), 4), "  probability vector?", s1_is_prob(s1_v_die))
print("(<2| + <4| + <6|) v =", round((s1_even_row @ s1_v_die).item(), 4), " = Pr(even face)")

show("Step 4: Measuring a probabilistic state\n        outcome a with probability v_a; afterwards the description is |a>")
np.random.seed(1)
def s1_look(v):
    # one look at X: returns the index of the classical state we see
    return np.random.choice(len(v), p=np.ravel(v))

def s1_after(a, n):
    # the description after seeing the state with index a: the standard basis vector |a>
    e = np.zeros(n); e[a] = 1
    return e

s1_vb = np.array([3/4, 1/4])
s1_N = 10000
s1_both0 = 0
s1_wrong_both0 = 0
s1_differ = 0
for _ in range(s1_N):
    s1_first = s1_look(s1_vb)
    s1_second = s1_look(s1_after(s1_first, 2))      # look again: same bit, updated description
    s1_both0 += (s1_first == 0 and s1_second == 0)
    s1_differ += (s1_first != s1_second)
    s1_wrong_both0 += (s1_look(s1_vb) == 0 and s1_look(s1_vb) == 0)   # two FRESH bits (not our situation)
print("after seeing 0 the description is", s1_after(0, 2), "; after seeing 1 it is", s1_after(1, 2))
print("second look differed from the first in", s1_differ, "of", s1_N, "double looks")
print(f"Pr(see 0, then 0 again): exact 3/4 × 1 = {3/4 * 1}, simulated {s1_both0 / s1_N:.4f}")
print(f"two independent fresh bits instead:   3/4 × 3/4 = {3/4 * 3/4}, simulated {s1_wrong_both0 / s1_N:.4f}")

# the fair coin, ordered (heads, tails): before looking (1/2, 1/2); after seeing tails |tails>
s1_coin = ['heads', 'tails']
print("coin before:", [1/2, 1/2], "  after seeing tails:", s1_ket('tails', s1_coin).ravel(),
      "  (someone who did not look still uses [0.5, 0.5])")

show("Step 5: Why vectors at all\n        a mixture of descriptions is the same mixture of vectors")
def s1_mix(q, v, w):
    # with probability q the description is v, with probability 1 − q it is w
    return q * np.asarray(v, dtype=float) + (1 - q) * np.asarray(w, dtype=float)

s1_u = s1_mix(1/3, [3/4, 1/4], [1/4, 3/4])
print("(1/3)(3/4, 1/4) + (2/3)(1/4, 3/4) =", np.round(s1_u, 4), "= (5/12, 7/12)?",
      np.allclose(s1_u, [5/12, 7/12]), "  probability vector?", s1_is_prob(s1_u))

# checkpoint: with probability 1/2 the bit is described by v = (3/4, 1/4), with 1/2 by |1>
s1_u_cp = s1_mix(1/2, [3/4, 1/4], [0, 1])
print("(1/2)v + (1/2)|1> =", s1_u_cp, "  probability vector?", s1_is_prob(s1_u_cp))
np.random.seed(2)
s1_hits = 0
for _ in range(s1_N):
    s1_desc = [3/4, 1/4] if np.random.rand() < 1/2 else [0, 1]   # first: which description holds
    s1_hits += (s1_look(s1_desc) == 0)                          # then: look at the bit
print(f"simulated Pr(X=0) = {s1_hits / s1_N:.4f}   (exact 3/8 = {3/8})")

# preview of sitting 2: NOT is the matrix that swaps the two entries.
# Mixing then applying it equals applying it then mixing (linearity).
s1_NOT = np.array([[0, 1], [1, 0]])
print("NOT(mix) =", s1_NOT @ s1_u_cp, "  mix(NOT v, NOT |1>) =", s1_mix(1/2, s1_NOT @ [3/4, 1/4], s1_NOT @ [0, 1]))

# ============================================================
# SITTING 1 CHECK QUESTIONS
#   (a) A DNA base X with Σ = {A, C, G, T} in that order and
#       v = (0.1, 0.4, ?, 0.3). Compute (<C| + <G|) v.
#   (b) A bit in v = 0.3|0> + 0.7|1>. You look, cover it, and look again
#       (nothing happens in between). Probability the two looks DIFFER?
#   (c) With probability 1/4 a die is fair, with probability 3/4 it is a
#       trick die that always shows 6. Pr(X = 6)?
# Replace each None with your answer, then run.
# ============================================================
my_1a = None        # a number, e.g. 0.25
my_1b = None        # a number, e.g. 0.25
my_1c = None        # a number or fraction, e.g. 5/12
SHOW_ANSWERS_1 = False

def s1_check(name, mine, key):
    if mine is None:
        print(name, ": not answered")
        return
    try:
        ok = abs(float(mine) - float(key)) <= 5e-3
    except (TypeError, ValueError):
        ok = False
    print(name, ":", "correct" if ok else "not yet, try again")

s1_DNA = ['A', 'C', 'G', 'T']
s1_vD = np.array([0.1, 0.4, 1 - (0.1 + 0.4 + 0.3), 0.3])
s1_key_a = ((s1_bra('C', s1_DNA) + s1_bra('G', s1_DNA)) @ s1_vD.reshape(-1, 1)).item()
s1_v2 = np.array([0.3, 0.7])
s1_key_b = sum(s1_v2[a] * s1_after(a, 2)[b] for a in range(2) for b in range(2) if a != b)
s1_key_c = s1_mix(1/4, np.full(6, 1/6), s1_ket(6, s1_die).ravel())[5]

show("Checking your sitting 1 answers")
s1_check("(a)", my_1a, s1_key_a)
s1_check("(b)", my_1b, s1_key_b)
s1_check("(c)", my_1c, s1_key_c)

if SHOW_ANSWERS_1:
    print("\nANSWER KEY")
    print("(a) missing G entry = 1 − (0.1 + 0.4 + 0.3) =", round(s1_vD[2], 4))
    print("    (<C| + <G|) v = v_C + v_G = 0.4 + 0.2 =", round(s1_key_a, 4), " = Pr(X is C or G)")
    print("(b) Pr(first a, second b) = v_a × <b|a>, and <b|a> = 0 when b ≠ a,")
    print("    so Pr(differ) = 0.3 × 0 + 0.7 × 0 =", s1_key_b, " (the second look repeats the first)")
    print("(c) mixture (1/4)(1/6, ..., 1/6) + (3/4)|6>: entry 6 = 1/24 + 18/24 = 19/24 =", round(s1_key_c, 4))
    print("    whole vector:", np.round(s1_mix(1/4, np.full(6, 1/6), s1_ket(6, s1_die).ravel()), 4))


# ============================================================
# SITTING 2
# ============================================================
# ============================================================
# SITTING 2: classical operations on one bit, Σ = {0, 1}
# (run after setup.py; uses nothing from other sittings)
# Vectors are columns indexed 0, 1:  |0> = [1, 0],  |1> = [0, 1].
# ============================================================
show("Step 1: Deterministic operations on a bit")
# a function f: Σ -> Σ, stored as its table of values {a: f(a)}
s2_f = {1: {0: 0, 1: 0},    # f1: constant 0
        2: {0: 0, 1: 1},    # f2: identity
        3: {0: 1, 1: 0},    # f3: NOT
        4: {0: 1, 1: 1}}    # f4: constant 1
for k, f in s2_f.items():
    outs = [f[0], f[1]]
    kind = "constant" if outs[0] == outs[1] else "balanced"
    # reversible = no two inputs share an output (then a can be recovered from f(a))
    reversible = len(set(outs)) == 2
    print(f"f{k}: f(0) = {f[0]}, f(1) = {f[1]}   {kind:8s}  reversible: {reversible}")
print("number of functions Σ -> Σ = 2 choices for f(0) × 2 choices for f(1) =", len(s2_f))

show("Step 2: The matrix of a deterministic operation")
s2_ket = {0: np.array([1, 0]), 1: np.array([0, 1])}

def s2_matrix_of(f):
    # column a of M is |f(a)>, so that M|a> = |f(a)>
    return np.column_stack([s2_ket[f[a]] for a in (0, 1)])

s2_M = {k: s2_matrix_of(f) for k, f in s2_f.items()}
for k in s2_M:
    ok = all(np.array_equal(s2_M[k] @ s2_ket[a], s2_ket[s2_f[k][a]]) for a in (0, 1))
    print(f"M{k} =", s2_M[k].tolist(), "  M|a> = |f(a)> for a = 0, 1 ?", ok,
          "  one 1 per column ?", bool(np.all(s2_M[k].sum(axis=0) == 1)))
# acting on a probability vector: NOT swaps the two probabilities
p = np.array([0.3, 0.7])
print("M3 (0.3, 0.7) =", s2_M[3] @ p, "  (Pr(0) is now 0.7)")
print("M1 (0.3, 0.7) =", s2_M[1] @ p, "  (constant 0: certain 0)")
# Qiskit agrees: only the reversible ones are unitary
for k in s2_M:
    print(f"Operator(M{k}).is_unitary():", Operator(s2_M[k]).is_unitary())

show("Step 3: Outer products and M = Σ |f(a)><a|")
s2_bra = {a: s2_ket[a].reshape(1, 2) for a in (0, 1)}      # <a| is a row

def s2_outer(b, a):
    # |b><a| = (column |b>) times (row <a|): a 2x2 matrix with one 1, at row b, column a
    return s2_ket[b].reshape(2, 1) @ s2_bra[a]

print("|0><1| =", s2_outer(0, 1).tolist())
print("<a|b> table (rows a, columns b):", [[(s2_bra[a] @ s2_ket[b]).item() for b in (0, 1)] for a in (0, 1)])
M4_sum = s2_outer(s2_f[4][0], 0) + s2_outer(s2_f[4][1], 1)  # |1><0| + |1><1|
print("M4 = |1><0| + |1><1| =", M4_sum.tolist(), "  equals M4 ?", np.array_equal(M4_sum, s2_M[4]))
# checkpoint: which function does |0><0| + |0><1| represent?
cp3 = s2_outer(0, 0) + s2_outer(0, 1)
print("|0><0| + |0><1| =", cp3.tolist(), "  = M" + str([k for k in s2_M if np.array_equal(s2_M[k], cp3)][0]))
# <b|M|a> reads the entry in row b, column a
print("<1|M3|0> =", (s2_bra[1] @ s2_M[3] @ s2_ket[0]).item(), "  (entry row 1, column 0 of M3)")

show("Step 4: Probabilistic operations and stochastic matrices")
S = np.array([[1, 1/2],
              [0, 1/2]])     # 0 stays 0; 1 becomes 0 or 1 with probability 1/2 each

def s2_is_stochastic(A):
    # (i) every entry >= 0   (ii) every column adds to 1
    return bool(np.all(A >= 0) and np.allclose(A.sum(axis=0), 1))

print("S =", S.tolist(), "  stochastic ?", s2_is_stochastic(S))
print("S|0> =", S @ s2_ket[0], "  S|1> =", S @ s2_ket[1], "  (the columns)")
u = np.array([3/4, 1/4])
print("S (3/4, 1/4) =", S @ u, "  (= (7/8, 1/8))")
# S is a random choice of deterministic operations: 1/2 identity + 1/2 constant 0
print("S = (1/2) M2 + (1/2) M1 ?", np.allclose(S, s2_M[2] / 2 + s2_M[1] / 2))
# stochastic matrices send probability vectors to probability vectors: test 1000 random ones
rng = np.random.default_rng(1)
tests = rng.dirichlet([1, 1], size=1000)                    # random probability vectors
outs = tests @ S.T                                          # each row is S p
print("all 1000 outputs nonnegative and summing to 1 ?",
      bool(np.all(outs >= 0) and np.allclose(outs.sum(axis=1), 1)))
print("[[0.5, 0.6], [0.5, 0.6]] stochastic ?", s2_is_stochastic(np.array([[0.5, 0.6], [0.5, 0.6]])))

show("Step 5: Compositions of probabilistic operations")
from qiskit.visualization import array_to_latex
M1, M2 = s2_M[1], s2_M[3]     # the source's pair: M1 = constant 0, M2 = NOT
# "M1 first, then M2" is the product M2 M1: the operation applied LAST is written LEFTMOST
u = np.array([0.4, 0.6])
print("M2 (M1 u) =", M2 @ (M1 @ u), "  (M2 M1) u =", (M2 @ M1) @ u, "  (associativity)")
print("M2 M1 =", (M2 @ M1).tolist(), "  = M4 (constant 1)")
print("M1 M2 =", (M1 @ M2).tolist(), "  = M1 (constant 0)")
print("M2 M1 == M1 M2 ?", np.array_equal(M2 @ M1, M1 @ M2))
display(array_to_latex(M2 @ M1))
display(array_to_latex(M1 @ M2))
# checkpoint: start in 0, apply NOT first, then S  ->  matrix S M2
print("NOT first, then S:  S M2 =", (S @ M2).tolist(), "  on |0>:", (S @ M2) @ s2_ket[0])
print("S first, then NOT:  M2 S =", (M2 @ S).tolist(), "  on |0>:", (M2 @ S) @ s2_ket[0])
print("both products stochastic ?", s2_is_stochastic(S @ M2), s2_is_stochastic(M2 @ S))

# ============================================================
# SITTING 2 CHECK QUESTIONS
#   (a) Start the bit in state 1 and apply S = [[1, 1/2], [0, 1/2]] twice.
#       Pr(1) at the end = ?
#   (b) Is  A = 0.3|0><0| + 0.6|0><1| + 0.7|1><0| + 0.5|1><1|  a stochastic matrix?
#       True / False
#   (c) Start in the probability vector (0.4, 0.6). Apply S first, then NOT.
#       Pr(0) at the end = ?
# ============================================================
my_2a = None
my_2b = None
my_2c = None

show("Checking your sitting 2 answers")
ans_2a = (S @ S @ s2_ket[1])[1]
A_2b = 0.3 * s2_outer(0, 0) + 0.6 * s2_outer(0, 1) + 0.7 * s2_outer(1, 0) + 0.5 * s2_outer(1, 1)
ans_2b = s2_is_stochastic(A_2b)
ans_2c = (s2_M[3] @ S @ np.array([0.4, 0.6]))[0]
print("(a) :", "not answered" if my_2a is None else ("correct" if np.isclose(my_2a, ans_2a, atol=1e-3) else "not yet, try again"))
print("(b) :", "not answered" if my_2b is None else ("correct" if my_2b == ans_2b else "not yet, try again"))
print("(c) :", "not answered" if my_2c is None else ("correct" if np.isclose(my_2c, ans_2c, atol=1e-3) else "not yet, try again"))

SHOW_ANSWERS_2 = False

if SHOW_ANSWERS_2:
    show("Sitting 2 answer key")
    print("(a) S|1> =", S @ s2_ket[1], " then S again:", S @ S @ s2_ket[1])
    print("    S S =", (S @ S).tolist(), "  column 1 is (3/4, 1/4), so Pr(1) =", round(ans_2a, 4))
    print("(b) A =", A_2b.tolist())
    print("    column sums =", A_2b.sum(axis=0).round(4).tolist(), " -> column 1 adds to 1.1, so False")
    print("(c) S (0.4, 0.6) =", (S @ np.array([0.4, 0.6])).round(4).tolist(),
          "  then NOT swaps it:", (s2_M[3] @ S @ np.array([0.4, 0.6])).round(4).tolist())
    print("    matrix for 'S first, then NOT' = M3 S =", (s2_M[3] @ S).tolist(), "  Pr(0) =", round(ans_2c, 4))


# ============================================================
# SITTING 3
# ============================================================
# ============================================================
# SITTING 3: quantum state vectors
# (runs after setup.py; uses only np, Statevector, display, show)
# ============================================================
def s3_norm2(v):
    # sum of |entry|^2  (the squared Euclidean norm)
    return float(np.sum(np.abs(np.asarray(v)) ** 2))

show("Step 1: From probabilities to amplitudes\n        quantum: complex entries, sum of |entry|^2 = 1")
p = np.array([1 / 2, 1 / 2])                # a probability vector (classical)
print("classical (1/2, 1/2): entries >= 0 ?", bool(np.all(p >= 0)), "  sum =", p.sum())
z = (1 - 1j) / 2                            # worked example: z = 1/2 - (1/2)i
print("z =", z, "  Re^2 + Im^2 =", z.real**2 + z.imag**2,
      "  z * conj(z) =", (z * np.conj(z)).real, "  abs(z)**2 =", round(abs(z)**2, 4))
a0 = (1 + 2j) / 3                           # checkpoint number
print("|(1+2i)/3|^2 =", round(abs(a0)**2, 4), "= 5/9 ?", np.isclose(abs(a0)**2, 5 / 9))

show("Step 2: Qubit state examples\n        each is a unit vector, and a linear combination of |0>, |1>")
ket0, ket1 = np.array([1, 0]), np.array([0, 1])
s3_examples = {
    "|0>":              ket0,
    "|1>":              ket1,
    "(1/√2, 1/√2)":     ket0 / np.sqrt(2) + ket1 / np.sqrt(2),
    "((1+2i)/3, -2/3)": (1 + 2j) / 3 * ket0 - 2 / 3 * ket1,
}
for name, v in s3_examples.items():
    print(f"{name:18s} |entries|^2 = {np.round(np.abs(v)**2, 4)}   sum = {s3_norm2(v):.4f}")
raw = np.array([1, 1 + 1j])                 # checkpoint: c * (1, 1+i)
c = 1 / np.sqrt(s3_norm2(raw))
print("(1, 1+i): squared norm =", round(s3_norm2(raw), 4), "  c = 1/√3 =", round(c, 4),
      "  norm after scaling =", round(s3_norm2(c * raw), 4))

show("Step 3: Naming kets, and the bra <psi|\n        <a|psi> is the entry at a;  <psi| = conjugate transpose")
ketp = (ket0 + ket1) / np.sqrt(2)           # |+>
ketm = (ket0 - ket1) / np.sqrt(2)           # |->
ketpi = (ket0 + 1j * ket1) / np.sqrt(2)     # |+i>
ketmi = (ket0 - 1j * ket1) / np.sqrt(2)     # |-i>
for name, v in [("|+>", ketp), ("|->", ketm), ("|+i>", ketpi), ("|-i>", ketmi)]:
    print(f"{name:5s} = {np.round(v, 4)}   unit vector ? {np.isclose(s3_norm2(v), 1)}")
psi = np.array([(1 + 2j) / 3, -2 / 3])      # the source's |psi>
bra0, bra1 = ket0.reshape(1, 2), ket1.reshape(1, 2)   # rows <0|, <1|
print("<0|psi> =", np.round((bra0 @ psi)[0], 4), "   <1|psi> =", np.round((bra1 @ psi)[0], 4))
bra_psi = psi.conj().reshape(1, 2)          # <psi| : transpose AND conjugate
print("<psi| =", np.round(bra_psi, 4), "  (the i flips sign)")
psi_cp = np.array([(2 - 1j) / 3, 2j / 3])   # checkpoint state
print("checkpoint |psi> =", np.round(psi_cp, 4), "  unit ?", np.isclose(s3_norm2(psi_cp), 1))
print("checkpoint <psi| =", np.round(psi_cp.conj(), 4))

show("Step 4: Quantum states of other systems\n        any classical state set Σ, same two rules")
fan = np.array([1 / 2, 0, -1j / 2, 1 / np.sqrt(2)])   # order: high, medium, low, off
print("fan switch: |entries|^2 =", np.round(np.abs(fan)**2, 4), "  sum =", round(s3_norm2(fan), 4))
digit = np.arange(1, 11) / np.sqrt(385)               # sum_k (k+1)|k>/√385, k = 0..9
print("decimal digit: 1^2 + ... + 10^2 =", int(np.sum(np.arange(1, 11)**2)),
      "  sum |entries|^2 =", round(s3_norm2(digit), 4))
suits = np.array([1 / 2, 1j / 2, -1 / 2, -1j / 2])      # order: ♣, ♦, ♥, ♠
print("suits: |entries|^2 =", np.round(np.abs(suits)**2, 4), "  sum =", round(s3_norm2(suits), 4))
uniform = np.ones(4) / np.sqrt(4)                    # uniform superposition, |Σ| = 4
print("uniform over 4 states: each entry =", uniform[0], "  sum |entries|^2 =", s3_norm2(uniform))
raw4 = np.array([1, 2j, 0, -2])                      # checkpoint (high, medium, low, off)
print("(1, 2i, 0, -2): squared norm =", round(s3_norm2(raw4), 4), "  c =", round(1 / np.sqrt(s3_norm2(raw4)), 4))

show("Step 5: Qiskit's Statevector\n        construct, is_valid(), draw('latex'), from_label")
u = Statevector([1 / np.sqrt(2), 1 / np.sqrt(2)])
v = Statevector([(1 + 2j) / 3, -2 / 3])
w = Statevector([1 / 3, 2 / 3])
print("u.draw('text'):", u.draw("text"))
display(v.draw("latex"))
print("u valid ?", u.is_valid(), "   v valid ?", v.is_valid(), "   w valid ?", w.is_valid())
print("w: sum |entries|^2 =", round(s3_norm2(w.data), 4), "(= 5/9, not 1)")
plus, minus = Statevector.from_label("+"), Statevector.from_label("-")
display(plus.draw("latex"))
display(minus.draw("latex"))
print("|+> equals |-> ?", plus == minus, "   |+> data:", np.round(plus.data, 4), "  |-> data:", np.round(minus.data, 4))
print("same |entries|^2 ?", np.allclose(np.abs(plus.data)**2, np.abs(minus.data)**2))
r = Statevector.from_label("r")                      # 'r' is |+i>
print("from_label('r') =", np.round(r.data, 4), " = |+i> ?", np.allclose(r.data, ketpi))

# ============================================================
# Check questions for sitting 3: replace None with your answer
# (write i as 1j), then run.
# ============================================================
my_3a = None   # (a) the constant c making c(1+i)|0> + c(1-2i)|1> a unit vector (positive real)
my_3b = None   # (b) the coefficient of <♦| in <psi|, for the suits state (a complex number)
my_3c = None   # (c) Statevector([0.5, 0.5]).is_valid()  ->  True or False

SHOW_ANSWERS_3 = False

def s3_check(label, mine, ok):
    if mine is None:
        print(label, ": not answered")
    else:
        print(label, ":", "correct" if ok(mine) else "not yet, try again")

show("Checking your sitting 3 answers")
s3_check("(a)", my_3a, lambda x: np.isclose(abs(complex(x)), 1 / np.sqrt(7), atol=1e-3))
s3_check("(b)", my_3b, lambda x: np.isclose(complex(x), -0.5j, atol=1e-3))
s3_check("(c)", my_3c, lambda x: isinstance(x, (bool, np.bool_)) and
         bool(x) == Statevector([0.5, 0.5]).is_valid())

if SHOW_ANSWERS_3:
    show("Answer key, sitting 3")
    va = np.array([1 + 1j, 1 - 2j])
    print("(a) |1+i|^2 + |1-2i|^2 =", round(s3_norm2(va), 4), " -> c = 1/√7 =", round(1 / np.sqrt(7), 4))
    print("    check: norm of c*(1+i, 1-2i) =", round(np.sqrt(s3_norm2(va / np.sqrt(7))), 4))
    suits_bra = suits.conj()                 # <psi| entries, order ♣, ♦, ♥, ♠
    print("(b) <psi| entries (♣, ♦, ♥, ♠) =", np.round(suits_bra, 4), " -> coefficient of <♦| = -i/2")
    vc = Statevector([0.5, 0.5])
    print("(c) entries add to", sum(vc.data).real, "but sum |entries|^2 =", s3_norm2(vc.data),
          " -> is_valid() =", vc.is_valid())


# ============================================================
# SITTING 4
# ============================================================
# ============================================================
# SITTING 4: Measuring quantum states
# (runs after setup.py; every helper here is prefixed s4_)
# ============================================================
def s4_probs(amps):
    # Born rule: Pr(a) = |<a|ψ>|² = |entry a of |ψ>|²
    return np.abs(np.asarray(amps, dtype=complex)) ** 2

show("Step 1: The Born rule for a standard basis measurement")
s4_ket0 = np.array([1, 0])
s4_ket1 = np.array([0, 1])
s4_psi = np.array([1 / 2, np.sqrt(3) / 2])            # |ψ> = (1/2)|0> + (√3/2)|1>
s4_a0 = np.vdot(s4_ket0, s4_psi)                       # <0|ψ> = entry 0 of |ψ>
s4_a1 = np.vdot(s4_ket1, s4_psi)                       # <1|ψ> = entry 1 of |ψ>
print("<0|ψ> =", round(s4_a0.real, 4), "  Pr(0) = |<0|ψ>|² =", round(abs(s4_a0) ** 2, 4))
print("<1|ψ> =", round(s4_a1.real, 4), "  Pr(1) = |<1|ψ>|² =", round(abs(s4_a1) ** 2, 4))
print("Pr(0) + Pr(1) =", round(s4_probs(s4_psi).sum(), 4), " (= squared length of |ψ> = 1)")
print("|0> measured:", s4_probs(s4_ket0), "  |1> measured:", s4_probs(s4_ket1), " (certain outcomes)")
s4_cp1 = np.array([3 / 5, -4 / 5])                     # checkpoint state (3/5)|0> − (4/5)|1>
print("checkpoint state: Pr(0), Pr(1) =", np.round(s4_probs(s4_cp1), 4))   # 0.36, 0.64
print("Qiskit agrees:", np.round(Statevector(s4_cp1).probabilities(), 4))

show("Step 2: |+⟩ and |−⟩ give the same probabilities")
s4_plus = Statevector.from_label("+")                  # (|0> + |1>)/√2
s4_minus = Statevector.from_label("-")                 # (|0> − |1>)/√2
print("|+> amplitudes:", np.round(s4_plus.data.real, 4), "  probabilities:", np.round(s4_plus.probabilities(), 4))
print("|-> amplitudes:", np.round(s4_minus.data.real, 4), "  probabilities:", np.round(s4_minus.probabilities(), 4))
print("same probabilities?", np.allclose(s4_plus.probabilities(), s4_minus.probabilities()))
print("same vector?       ", np.allclose(s4_plus.data, s4_minus.data))
print("|<+|->| =", round(abs(s4_plus.inner(s4_minus)), 4), " (orthogonal, yet the measurement cannot tell them apart)")
print("checkpoint: Pr(1) for |-> =", round(s4_minus.probabilities()[1], 4), "= |-1/√2|² = 1/2")

show("Step 3: A complex example")
s4_v = Statevector([(1 + 2j) / 3, -2 / 3])             # the source's v
display(s4_v.draw("latex"))
s4_z = (1 + 2j) / 3
print("z = (1+2i)/3:  |z|² = z * conj(z) =", round((s4_z * np.conj(s4_z)).real, 4), "= 5/9")
print("wrong move:    z**2 =", np.round(s4_z ** 2, 4), " (complex, so it cannot be a probability)")
print("Pr(0), Pr(1) =", np.round(s4_v.probabilities(), 4), "  5/9 =", round(5 / 9, 4), " 4/9 =", round(4 / 9, 4))
s4_pi = Statevector.from_label("r")                    # |+i> = (|0> + i|1>)/√2
print("|+i> amplitudes:", np.round(s4_pi.data, 4), "  probabilities:", np.round(s4_pi.probabilities(), 4))

show("Step 4: The state after measurement")
s4_p4 = Statevector.from_label("+")
s4_p4.seed(3)                                          # fixed seed: same output every run
s4_out1, s4_after = s4_p4.measure()                    # first measurement of |+>
print("first outcome:", s4_out1, "  state after:", np.round(s4_after.data.real, 4))
s4_after.seed(4)
print("measure the new state 5 more times:", [str(s4_after.measure()[0]) for _ in range(5)])
s4_agree = 0
for s4_k in range(1000):                               # 1000 fresh copies of |+>, each measured twice
    s4_q = Statevector.from_label("+")
    s4_q.seed(s4_k)
    s4_o1, s4_q2 = s4_q.measure()
    s4_q2.seed(10_000 + s4_k)
    s4_o2, _ = s4_q2.measure()
    s4_agree += (s4_o1 == s4_o2)
print("two successive measurements agree in", s4_agree, "of 1000 runs")   # 1000: probability 1
s4_vv = Statevector([(1 + 2j) / 3, -2 / 3])
s4_vv.seed(1)
s4_o, s4_vafter = s4_vv.measure()
print("v measured: outcome", s4_o, " state after =", np.round(s4_vafter.data, 4),
      " (= ((1+2i)/√5)|0>, i.e. |0> up to a global phase)")

show("Step 5: Simulating measurement in Qiskit")
s4_w5 = Statevector([(1 + 2j) / 3, -2 / 3])
s4_w5.seed(17)                                         # fix the random numbers
s4_outcome, s4_state = s4_w5.measure()                 # one measurement: (outcome, new state)
print(f"Measured: {s4_outcome}\nPost-measurement state:")
display(s4_state.draw("latex"))
s4_counts = s4_w5.sample_counts(1000)                  # 1000 fresh copies, each measured once
print("sample_counts(1000):", {str(k): int(c) for k, c in sorted(s4_counts.items())})
s4_sd = np.sqrt(1000 * (5 / 9) * (4 / 9))
print("expected count of 0 = 1000·5/9 =", round(1000 * 5 / 9, 1), "  typical spread ±", round(s4_sd, 1))
for s4_n in [10, 100, 1000, 10_000, 100_000]:          # law of large numbers
    s4_s = Statevector([(1 + 2j) / 3, -2 / 3])
    s4_s.seed(5)
    s4_c = s4_s.sample_counts(s4_n)
    print(f"n = {s4_n:>6}:  fraction of 0 = {s4_c.get('0', 0) / s4_n:.4f}   (5/9 = 0.5556)")
print("w = [1/3, 2/3] is a valid state?", Statevector([1 / 3, 2 / 3]).is_valid(), " (squared length 5/9, not 1)")

# ============================================================
# SITTING 4 CHECK QUESTIONS
#   (a) |ψ> = ((√3 + i)/4)|0> − (√3 i/2)|1>.   Pr(outcome 0) = ?
#   (b) v = ((1+2i)/3)|0> − (2/3)|1> is measured, then measured again.
#       Probability that BOTH outcomes are 1 = ?
#   (c) v.sample_counts(900): expected number of 0 outcomes = ?
# Write fractions as numbers, e.g. 5/9 or np.sqrt(3)/2.
# ============================================================
my_4a = None
my_4b = None
my_4c = None
SHOW_ANSWERS_4 = False

def s4_check(label, mine, right, tol):
    if mine is None:
        print(f"({label}) not answered")
        return
    try:
        ok = abs(complex(mine) - right) <= tol
    except (TypeError, ValueError):
        ok = False
    print(f"({label}) " + ("correct" if ok else "not yet, try again"))

show("Checking your sitting 4 answers")
s4_qa = Statevector([(np.sqrt(3) + 1j) / 4, -np.sqrt(3) * 1j / 2])
s4_check("a", my_4a, s4_qa.probabilities()[0], 0.005)
s4_check("b", my_4b, 4 / 9, 0.005)
s4_check("c", my_4c, 900 * 5 / 9, 1.0)

if SHOW_ANSWERS_4:
    print("\nAnswer key")
    print("(a) |(√3 + i)/4|² = (3 + 1)/16 = 1/4 =", round(s4_qa.probabilities()[0], 4),
          "; Pr(1) = |−√3 i/2|² = 3/4; valid state?", s4_qa.is_valid())
    print("(b) first outcome 1 with probability 4/9; the state is then |1> (up to phase),")
    print("    so the second outcome is 1 with probability 1: 4/9 × 1 =", round(4 / 9, 4))
    print(f"(c) 900 × 5/9 = 500 (typical spread ±{np.sqrt(900 * 5 / 9 * 4 / 9):.1f})")


# ============================================================
# SITTING 5
# ============================================================
# ============================================================
# SITTING 5: unitary operations   (runs on its own after setup.py)
# ============================================================
show("Step 1: What makes a matrix unitary")

def s5_dag(U):
    # conjugate transpose U† : transpose, then conjugate every entry
    return np.conj(np.asarray(U)).T

def s5_is_unitary(U):
    # unitary  <=>  U†U = I  (for a square matrix this also gives UU† = I)
    U = np.asarray(U, dtype=complex)
    return np.allclose(s5_dag(U) @ U, np.eye(len(U)))

def s5_num(z):
    # print a complex number compactly: 0.7071, -0.5i, 0.5+0.5i
    z = complex(np.round(z, 4)) + 0  # "+ 0" turns -0.0 into 0.0
    if abs(z.imag) < 1e-9:
        return f"{z.real:g}"
    if abs(z.real) < 1e-9:
        return {1: "i", -1: "-i"}.get(z.imag, f"{z.imag:g}i")
    return f"{z.real:g}{z.imag:+g}i"

def s5_vec(v):
    return "[" + ", ".join(s5_num(z) for z in np.ravel(v)) + "]"

s5_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
s5_shear = np.array([[1, 1], [0, 1]])
print("H†H =", [s5_vec(row) for row in s5_dag(s5_H) @ s5_H], "  H unitary?", s5_is_unitary(s5_H))
print("shear†shear =", [s5_vec(row) for row in s5_dag(s5_shear) @ s5_shear],
      "  shear unitary?", s5_is_unitary(s5_shear))
print("shear|1> =", s5_vec(s5_shear @ [0, 1]), "  length", round(np.linalg.norm(s5_shear @ [0, 1]), 4))

# the checkpoint matrix M = (1/√2)[[1, i], [i, 1]]
s5_M = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
print("M†M  =", [s5_vec(row) for row in s5_dag(s5_M) @ s5_M], "  -> M is unitary:", s5_is_unitary(s5_M))
print("M^T M =", [s5_vec(row) for row in s5_M.T @ s5_M], "  (forgetting the conjugate gives the wrong verdict)")

# a unitary keeps the length of every vector; the shear does not
s5_rng = np.random.default_rng(5)
s5_v = s5_rng.normal(size=2) + 1j * s5_rng.normal(size=2)
s5_v = s5_v / np.linalg.norm(s5_v)                 # a random unit vector
print("||v|| =", round(np.linalg.norm(s5_v), 4),
      "  ||H v|| =", round(np.linalg.norm(s5_H @ s5_v), 4),
      "  ||M v|| =", round(np.linalg.norm(s5_M @ s5_v), 4),
      "  ||shear v|| =", round(np.linalg.norm(s5_shear @ s5_v), 4))

show("Step 2: The Pauli operations")
s5_I = np.eye(2)
s5_X = np.array([[0, 1], [1, 0]])
s5_Y = np.array([[0, -1j], [1j, 0]])
s5_Z = np.array([[1, 0], [0, -1]])
s5_ket0, s5_ket1 = np.array([1, 0]), np.array([0, 1])
for s5_name, s5_U in [("I", s5_I), ("X", s5_X), ("Y", s5_Y), ("Z", s5_Z)]:
    print(f"{s5_name}|0> = {s5_vec(s5_U @ s5_ket0):9}  {s5_name}|1> = {s5_vec(s5_U @ s5_ket1):9}"
          f"  unitary: {s5_is_unitary(s5_U)}")

# Z on |+> with Qiskit: the |1> amplitude changes sign
s5_plus = Statevector.from_label('+')
s5_out = s5_plus.evolve(Operator(s5_Z))
print("Z|+> =", s5_vec(s5_out.data), "  equal to |->?",
      np.allclose(s5_out.data, Statevector.from_label('-').data))
print("standard-basis probabilities: |+> ->", s5_plus.probabilities().round(4),
      "  Z|+> ->", s5_out.probabilities().round(4))

show("Step 3: The Hadamard operation")
s5_Hop = Operator(s5_H)
for s5_lab in ['0', '1', '+', '-']:
    s5_out = Statevector.from_label(s5_lab).evolve(s5_Hop)
    print(f"H|{s5_lab}> = {s5_vec(s5_out.data)}")
print("HH = I ?", np.allclose(s5_H @ s5_H, s5_I))

# |+> and |-> give the same statistics, until H is applied before measuring
for s5_lab in ['+', '-']:
    s5_sv = Statevector.from_label(s5_lab)
    print(f"measure |{s5_lab}>: {s5_sv.probabilities().round(4)}"
          f"   measure H|{s5_lab}>: {s5_sv.evolve(s5_Hop).probabilities().round(4)}")
s5_sv = Statevector.from_label('-').evolve(s5_Hop)
s5_sv.seed(5)
print("1000 shots of H|->:", {str(k): int(n) for k, n in s5_sv.sample_counts(1000).items()})

# the source's example: H((1+2i)/3 |0> - (2/3)|1>)
s5_psi = np.array([(1 + 2j) / 3, -2 / 3])
print("H psi =", s5_vec(s5_H @ s5_psi), "  formula:",
      s5_vec([(-1 + 2j) / (3 * np.sqrt(2)), (3 + 2j) / (3 * np.sqrt(2))]))

show("Step 4: Phase operations")
def s5_P(theta):
    # P_θ = diag(1, e^{iθ})
    return np.array([[1, 0], [0, np.exp(1j * theta)]])

s5_S, s5_T = s5_P(np.pi / 2), s5_P(np.pi / 4)
print("S = diag", s5_vec(np.diag(s5_S)), "   T = diag", s5_vec(np.diag(s5_T)))
print("P_0 = I ?", np.allclose(s5_P(0), s5_I), "   P_pi = Z ?", np.allclose(s5_P(np.pi), s5_Z))
print("S† = diag", s5_vec(np.diag(s5_dag(s5_S))), "   S†S = I ?", np.allclose(s5_dag(s5_S) @ s5_S, s5_I))
print("T† = diag", s5_vec(np.diag(s5_dag(s5_T))), "   T†T = I ?", np.allclose(s5_dag(s5_T) @ s5_T, s5_I))
print("TT = S ?", np.allclose(s5_T @ s5_T, s5_S), "   SS = Z ?", np.allclose(s5_S @ s5_S, s5_Z))

# T|+> (the source's example) and S|+>
s5_plusv = np.array([1, 1]) / np.sqrt(2)
print("T|+> =", s5_vec(s5_T @ s5_plusv), "  (1/√2 =", round(1 / np.sqrt(2), 4), ", (1+i)/2 = 0.5+0.5i)")
s5_out = Statevector.from_label('+').evolve(Operator(s5_S))
print("S|+> =", s5_vec(s5_out.data), "  equal to |+i> (label 'r')?",
      np.allclose(s5_out.data, Statevector.from_label('r').data))
print("probabilities of S|+>:", s5_out.probabilities().round(4), " (same as |+>: a phase hides from this measurement)")

show("Step 5: Composing unitary operations")
# first H, then S, then H: the LAST gate is written LEFTMOST
s5_R = s5_H @ s5_S @ s5_H
print("R = HSH =", [s5_vec(row) for row in s5_R])
print("R unitary?", s5_is_unitary(s5_R))
print("RR =", [s5_vec(row) for row in s5_R @ s5_R], "  RR = X ?", np.allclose(s5_R @ s5_R, s5_X))

# the same three gates as a circuit: the drawing reads left to right in time
s5_qc = QuantumCircuit(1)
s5_qc.h(0)
s5_qc.s(0)
s5_qc.h(0)
print(s5_qc.draw(output="text"))
print("Operator(circuit) = HSH ?", np.allclose(Operator(s5_qc).data, s5_R))
display(Operator(s5_qc).draw("latex"))

# order matters: the source's circuit h, t, h, s, y
s5_qc2 = QuantumCircuit(1)
s5_qc2.h(0)
s5_qc2.t(0)
s5_qc2.h(0)
s5_qc2.s(0)
s5_qc2.y(0)
print(s5_qc2.draw(output="text"))
s5_U2 = Operator.from_circuit(s5_qc2).data
print("matrix = Y S H T H (last gate leftmost)?", np.allclose(s5_U2, s5_Y @ s5_S @ s5_H @ s5_T @ s5_H))
print("matrix = H T H S Y (drawing order)?     ", np.allclose(s5_U2, s5_H @ s5_T @ s5_H @ s5_S @ s5_Y))
print("final state from |0>:", s5_vec(Statevector([1, 0]).evolve(s5_qc2).data))

show("Step 6: Unitaries on larger systems, and the whole lesson")
def s5_is_stochastic(M):
    # real, non-negative entries, and every column adds to 1
    M = np.asarray(M, dtype=complex)
    return (np.allclose(M.imag, 0) and bool((M.real >= -1e-12).all())
            and np.allclose(M.real.sum(axis=0), 1))

# addition modulo 3 on the classical states {0, 1, 2}
s5_A = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
for s5_a in range(3):
    print(f"A|{s5_a}> = |{np.argmax(s5_A[:, s5_a])}>", end="   ")
print("\nA stochastic?", s5_is_stochastic(s5_A), "  A unitary?", s5_is_unitary(s5_A))

# the 4x4 quantum Fourier transform
s5_QFT = np.array([[1, 1, 1, 1], [1, 1j, -1, -1j], [1, -1, 1, -1], [1, -1j, -1, 1j]]) / 2
print("QFT unitary?", s5_is_unitary(s5_QFT), "  stochastic?", s5_is_stochastic(s5_QFT))
print("QFT|0> =", s5_vec(s5_QFT[:, 0]), "  QFT|1> =", s5_vec(s5_QFT[:, 1]))

# a stochastic matrix that is not unitary: the constant-0 function f1 on a bit
s5_M1 = np.array([[1, 1], [0, 0]])
print("M1 (constant 0) stochastic?", s5_is_stochastic(s5_M1), "  unitary?", s5_is_unitary(s5_M1))

# every 3x3 permutation matrix is both stochastic and unitary
s5_perms = [np.eye(3)[:, list(p)] for p in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]]
print("all 6 permutation matrices unitary?", all(s5_is_unitary(p) for p in s5_perms),
      "  stochastic?", all(s5_is_stochastic(p) for p in s5_perms))

# ============================================================
# SITTING 5 CHECK QUESTIONS
#   (a) T⁴ = ?   Give the 2x2 matrix as [[a, b], [c, d]]   (write i as 1j)
#   (b) Start in |0>, apply H, then T, then H, then measure.
#       Pr(outcome 0) = ?   (√2 = np.sqrt(2))
#   (c) Start in |0>, apply H first and then S.
#       The final state = ?   as [amp0, amp1]
# ============================================================
my_5a = None
my_5b = None
my_5c = None

show("Checking your sitting 5 answers")
s5_ans_a = np.linalg.matrix_power(s5_T, 4)
s5_ans_b = abs((s5_H @ s5_T @ s5_H @ s5_ket0)[0]) ** 2
s5_ans_c = s5_S @ s5_H @ s5_ket0

def s5_phase_equal(mine, ans):
    # equal up to a global phase: same length, and |<ans|mine>| = ||ans|| ||mine||
    m = np.ravel(np.array(mine, dtype=complex))
    a = np.ravel(np.asarray(ans, dtype=complex))
    if m.shape != a.shape:
        return False
    return (np.isclose(np.linalg.norm(m), np.linalg.norm(a), atol=1e-3)
            and np.isclose(abs(np.vdot(a, m)), np.linalg.norm(a) * np.linalg.norm(m), atol=1e-3))

print("(a):", "not answered" if my_5a is None else
      ("correct" if s5_phase_equal(my_5a, s5_ans_a) else "not yet, try again"))
print("(b):", "not answered" if my_5b is None else
      ("correct" if np.isclose(my_5b, s5_ans_b, atol=1e-3) else "not yet, try again"))
print("(c):", "not answered" if my_5c is None else
      ("correct (a global phase is fine)" if s5_phase_equal(my_5c, s5_ans_c) else "not yet, try again"))

SHOW_ANSWERS_5 = False

if SHOW_ANSWERS_5:
    show("Sitting 5 answer key")
    print("(a) T = P_(π/4), and P_α P_β = P_(α+β), so T⁴ = P_π = diag(1, e^(iπ)) = diag(1, -1) = Z")
    print("    T⁴ =", [s5_vec(row) for row in s5_ans_a])
    print("(b) H|0> = |+>;  T|+> = (1/√2)|0> + ((1+i)/2)|1>;")
    print("    H of that = (1/2 + (1+i)/(2√2))|0> + (1/2 - (1+i)/(2√2))|1>")
    print("    Pr(0) = (1/2 + 1/(2√2))² + (1/(2√2))² = 1/2 + 1/(2√2) = (2+√2)/4 =", round(s5_ans_b, 4))
    print("(c) H first, then S: the matrix is SH (last gate leftmost).")
    print("    SH|0> = S|+> = (1/√2)|0> + (i/√2)|1> = |+i>  =", s5_vec(s5_ans_c))
    print("    The other order, HS|0> = H|0> = |+> =", s5_vec(s5_H @ s5_S @ s5_ket0), "is a different state.")
