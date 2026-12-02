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
