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
