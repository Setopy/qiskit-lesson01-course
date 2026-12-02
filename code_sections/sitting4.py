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
