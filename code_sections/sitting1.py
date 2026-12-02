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
