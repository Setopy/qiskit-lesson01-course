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
