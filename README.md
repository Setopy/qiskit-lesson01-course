# Lesson 01: Single systems

A slow, step-by-step study course in five sittings, following Lesson 1 "Single systems" of John Watrous, *Basics of Quantum Information* (IBM Quantum Learning).

**Open the course:** https://setopy.github.io/qiskit-lesson01-course/

Next lessons: [Lesson 02 course](https://setopy.github.io/qiskit-lesson02-course/), [Lesson 03 course](https://setopy.github.io/qiskit-lesson03-course/).

## How it works

Each sitting is one web page. It opens on step 1 only. Every step teaches one idea (intuition, diagram, definition, derivation, verification, meaning, digest) and ends with a checkpoint question. Answer it, and the next step unlocks. Answers stay folded until you open them.

Each step also has a **Code for step k** box with the Python/Qiskit code for that step and its printed output. Open it after you have answered the checkpoint.

| Sitting | Topic |
|---|---|
| 1 | Classical states and probability vectors: state sets, probability vectors, Dirac notation, measurement |
| 2 | Classical operations: deterministic maps, matrices, outer products, stochastic matrices, compositions |
| 3 | Quantum state vectors: amplitudes, the Euclidean norm, qubit examples, bras, Statevector |
| 4 | Measuring quantum states: the Born rule, \|+⟩ vs \|−⟩, the state after measurement, simulated shots |
| 5 | Unitary operations: Pauli, Hadamard and phase operations, compositions, larger systems, and a recap |

## Running the code

`qiskit_lesson01_colab.py` holds the code for all five sittings. Paste it into one Google Colab or Jupyter cell and run it; the first line installs Qiskit.

- Each sitting's check questions are variables such as `my_3a = None`. Replace `None` with your answer (write i as `1j`) and run again.
- Each answer key is behind a switch such as `SHOW_ANSWERS_3 = False`. Set it to `True` after you have tried.

`code_sections/` holds the separate pieces the script was assembled from (`setup.py` plus one file per sitting; each sitting runs on its own after `setup.py`).

## Conventions

A quantum state is a column vector indexed by the classical states; ⟨a| is the conjugate transpose of |a⟩. Applying U and then V is the matrix VU (the last operation is written leftmost).

## Source

Personal study notes written in our own words, based on J. Watrous, *Basics of Quantum Information*, Lesson 1 "Single systems", IBM Quantum Learning. See the original course for the authoritative text.
