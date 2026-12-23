"""
Grover search, phase estimation, order finding (the quantum part of Shor), HHL and
quantum walks, simulated exactly. Requires NumPy, SciPy and quantum_gates.py.
"""

from fractions import Fraction
from math import gcd
from typing import List, Tuple

import numpy as np
import scipy.linalg as la
from quantum_gates import SWAP, H, QuantumCircuit, controlled, phase


def grover(n_items: int, marked: List[int], iterations: int) -> float:
    """Probability of measuring a marked item after the given number of iterations"""
    state = np.full(n_items, 1 / np.sqrt(n_items))
    for _ in range(iterations):
        state[marked] *= -1  # oracle
        state = 2 * state.mean() - state  # reflection about the average
    return float(np.sum(state[marked] ** 2))


def qft(n: int) -> QuantumCircuit:
    """|x⟩ -> 2^{-n/2} Σ_y e^{2πi xy/2^n} |y⟩ with O(n²) gates"""
    circuit = QuantumCircuit(n)
    for i in range(n):
        circuit.add_gate(H, i)
        for j in range(i + 1, n):
            circuit.add_gate(controlled(phase(np.pi / 2 ** (j - i))), [j, i])
    for i in range(n // 2):
        circuit.add_gate(SWAP, [i, n - 1 - i])
    return circuit


def phase_estimation(U: np.ndarray, t: int) -> QuantumCircuit:
    """
    Phase estimation: qubits 0..t-1 count, the rest hold the input state

    If U|u⟩ = e^{2πiφ}|u⟩ and the input is |u⟩, the counting register reads
    approximately 2^t φ.
    """
    n = int(np.log2(U.shape[0]))
    system = list(range(t, t + n))
    circuit = QuantumCircuit(t + n)

    for i in range(t):
        circuit.add_gate(H, i)
    power = U
    for i in reversed(range(t)):  # qubit t-1 controls U, t-2 controls U², ...
        circuit.add_gate(controlled(power), [i] + system)
        power = power @ power
    return circuit.append(qft(t).inverse())


def phase_distribution(U: np.ndarray, state: np.ndarray, t: int) -> np.ndarray:
    """Probability of each counting-register value 0..2^t - 1"""
    initial = np.kron(np.eye(2**t)[0], state)
    final = phase_estimation(U, t).run(initial)
    return np.sum(np.abs(final.reshape(2**t, -1)) ** 2, axis=1)


def order_finding(a: int, N: int, t: int) -> np.ndarray:
    """
    Measurement probabilities for the order of a modulo N

    Phase estimation on U|y⟩ = |ay mod N⟩, started in |1⟩, which is an equal
    superposition of the eigenstates with phases s/r. Builds U as a matrix, which
    real hardware cannot do: there, the modular arithmetic is most of the cost.
    """
    if gcd(a, N) != 1:
        raise ValueError("a and N must be coprime")
    dim = 2 ** int(np.ceil(np.log2(N)))
    U = np.zeros((dim, dim))
    for y in range(dim):
        U[a * y % N if y < N else y, y] = 1
    return phase_distribution(U, np.eye(dim)[1], t)


def order_from_measurement(value: int, t: int, N: int) -> int:
    """
    Denominator of the best fraction for value / 2^t with denominator below N

    This is the order r, or a divisor of it when s and r share a factor.
    """
    return Fraction(value, 2**t).limit_denominator(N - 1).denominator


def hhl(A: np.ndarray, b: np.ndarray, t: int) -> Tuple[np.ndarray, float]:
    """
    Harrow-Hassidim-Lloyd: the normalized solution of Ax = b, and its probability

    A must be Hermitian with positive eigenvalues and a power-of-two size. Registers:
    one ancilla, t counting qubits, then the system. The answer is exact when every
    eigenvalue is a multiple of λ_max/(2^t - 1) and approximate otherwise. This
    simulation reads λ_max from A; a real run needs only an upper bound on it.
    """
    n = int(np.log2(A.shape[0]))
    eigenvalues = np.linalg.eigvalsh(A)
    if eigenvalues[0] <= 0:
        raise ValueError("A must be positive definite")

    # λ_max maps to the largest counting value, 2^t - 1
    unit = eigenvalues[-1] / (2**t - 1)
    U = la.expm(2j * np.pi * A / (unit * 2**t))

    # Rotate the ancilla by an angle whose sine is C/λ, for each counting value k
    rotation = np.eye(2 ** (t + 1), dtype=complex)
    for k in range(1, 2**t):
        sin = 1 / k
        cos = np.sqrt(1 - sin**2)
        block = [k, 2**t + k]  # ancilla 0 and 1 with counting value k
        rotation[np.ix_(block, block)] = [[cos, -sin], [sin, cos]]

    qpe = phase_estimation(U, t)
    circuit = QuantumCircuit(1 + t + n).append(qpe, offset=1)
    circuit.add_gate(rotation, list(range(t + 1)))
    circuit.append(qpe.inverse(), offset=1)

    initial = np.kron(np.eye(2 ** (t + 1))[0], b / np.linalg.norm(b))
    final = circuit.run(initial).reshape(2, 2**t, -1)

    # Keep runs with the ancilla at 1 and the counting register back at 0
    solution = final[1, 0]
    probability = float(np.sum(np.abs(solution) ** 2))
    return solution / np.sqrt(probability), probability


def continuous_walk(adjacency: np.ndarray, start: int, time: float) -> np.ndarray:
    """Amplitudes of e^{-iAt}|start⟩ on a graph with adjacency matrix A"""
    return la.expm(-1j * adjacency * time)[:, start]


def hadamard_walk(steps: int) -> np.ndarray:
    """
    Position probabilities of a coined walk on a line, for x = -steps..steps

    The coin starts in (|0⟩ + i|1⟩)/√2, which makes the walk symmetric. Its spread
    grows in proportion to the number of steps, not to its square root.
    """
    psi = np.zeros((2, 2 * steps + 1), dtype=complex)
    psi[:, steps] = np.array([1, 1j]) / np.sqrt(2)
    for _ in range(steps):
        psi = H @ psi
        psi[0] = np.roll(psi[0], -1)
        psi[1] = np.roll(psi[1], 1)
    return np.sum(np.abs(psi) ** 2, axis=0)


def walk_search(n_vertices: int, marked: int, time: float) -> float:
    """
    Search by continuous-time walk on the complete graph (Childs and Goldstone)

    H = γL - |w⟩⟨w| with L the graph Laplacian and γ = 1/N. The success probability
    reaches 1 at time (π/2)√N.
    """
    laplacian = n_vertices * np.eye(n_vertices) - np.ones((n_vertices, n_vertices))
    hamiltonian = laplacian / n_vertices
    hamiltonian[marked, marked] -= 1
    start = np.full(n_vertices, 1 / np.sqrt(n_vertices))
    return float(np.abs((la.expm(-1j * hamiltonian * time) @ start)[marked]) ** 2)


if __name__ == "__main__":
    print(f"Grover, N = 1024, 25 iterations: {grover(1024, [7], 25):.4f}")

    p = order_finding(2, 21, 9)
    peaks = sorted(int(k) for k in np.argsort(p)[-6:])
    print("Order of 2 mod 21, likeliest readings:", peaks)
    print("Orders they give:", [order_from_measurement(k, 9, 21) for k in peaks])

    A = np.array([[2, 1], [1, 2]])
    x, probability = hhl(A, np.array([1, 0]), t=2)
    print(f"HHL solution {x.real.round(4)}, success probability {probability:.3f}")

    exact = np.linalg.solve(A, [1, 0])
    print(f"Classical    {(exact / np.linalg.norm(exact)).round(4)}")
