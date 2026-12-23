"""
Variational algorithms, simulated without noise: VQE for a ground-state energy and
QAOA for MaxCut. Requires NumPy, SciPy and quantum_gates.py.

A real device estimates each energy from repeated measurements. Here it is computed
exactly from the state vector, so the optimizer sees no shot noise.
"""

from typing import Dict, List, Tuple

import numpy as np
from quantum_gates import CNOT, PAULIS, QuantumCircuit, rotation
from scipy.optimize import minimize


def pauli_sum(terms: Dict[str, float]) -> np.ndarray:
    """Matrix of a weighted sum of Pauli strings, such as {"ZZ": 1.0, "XI": 0.5}"""
    total = 0
    for string, weight in terms.items():
        matrix = np.eye(1)
        for p in string:
            matrix = np.kron(matrix, PAULIS[p])
        total = total + weight * matrix
    return total


def ry_ansatz(params: np.ndarray, n_qubits: int) -> QuantumCircuit:
    """Layers of Ry rotations with a chain of CNOTs between them (real amplitudes)"""
    layers = np.reshape(params, (-1, n_qubits))
    circuit = QuantumCircuit(n_qubits)
    for i, layer in enumerate(layers):
        if i > 0:
            for q in range(n_qubits - 1):
                circuit.add_gate(CNOT, [q, q + 1])
        for q, theta in enumerate(layer):
            circuit.add_gate(rotation("Y", theta), q)
    return circuit


def vqe(
    hamiltonian: np.ndarray, layers: int = 3, restarts: int = 5, seed: int = 0
) -> Tuple[float, np.ndarray]:
    """
    Variational quantum eigensolver. Returns the lowest energy found and its parameters

    Any state's energy is at least the ground-state energy, so the result is an upper
    bound. Restarts from random points guard against local minima.
    """
    n = int(np.log2(hamiltonian.shape[0]))
    rng = np.random.default_rng(seed)

    def energy(params: np.ndarray) -> float:
        state = ry_ansatz(params, n).run()
        return np.vdot(state, hamiltonian @ state).real

    results = [
        minimize(energy, rng.uniform(-np.pi, np.pi, layers * n), method="BFGS")
        for _ in range(restarts)
    ]
    best = min(results, key=lambda r: r.fun)
    return best.fun, best.x


def cut_values(n: int, edges: List[Tuple[int, int]]) -> np.ndarray:
    """Number of edges cut by each of the 2^n ways to split the vertices"""
    bits = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    return sum((bits[:, a] != bits[:, b]).astype(float) for a, b in edges)


def qaoa_state(cuts: np.ndarray, gammas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Uniform superposition, then p rounds of e^{-iγC} and e^{-iβ ΣX}"""
    n = int(np.log2(len(cuts)))
    state = np.full(2**n, 2 ** (-n / 2), dtype=complex)
    for gamma, beta in zip(gammas, betas):
        state = np.exp(-1j * gamma * cuts) * state  # diagonal cost: phases only
        mixer = QuantumCircuit(n)
        for q in range(n):
            mixer.add_gate(rotation("X", 2 * beta), q)
        state = mixer.run(state)
    return state


def qaoa_maxcut(
    n: int, edges: List[Tuple[int, int]], p: int = 1, restarts: int = 10, seed: int = 0
) -> Tuple[float, np.ndarray]:
    """Best expected cut found with p rounds, and the final outcome probabilities"""
    cuts = cut_values(n, edges)
    rng = np.random.default_rng(seed)

    def negative_cut(params: np.ndarray) -> float:
        return -float(np.abs(qaoa_state(cuts, params[:p], params[p:])) ** 2 @ cuts)

    results = [
        minimize(negative_cut, rng.uniform(0, np.pi, 2 * p), method="BFGS")
        for _ in range(restarts)
    ]
    best = min(results, key=lambda r: r.fun)
    return -best.fun, np.abs(qaoa_state(cuts, best.x[:p], best.x[p:])) ** 2


if __name__ == "__main__":
    # Transverse-field Ising chain of three spins, field equal to the coupling
    ising = pauli_sum({"ZZI": -1, "IZZ": -1, "XII": -1, "IXI": -1, "IIX": -1})
    energy, _ = vqe(ising)
    print(f"VQE energy {energy:.5f}, exact {np.linalg.eigvalsh(ising)[0]:.5f}")

    # Ring of six vertices: the best cut is 6
    ring = [(i, (i + 1) % 6) for i in range(6)]
    for p in (1, 2, 3):
        cut, probs = qaoa_maxcut(6, ring, p)
        best = probs[cut_values(6, ring) == 6].sum()
        print(f"QAOA p = {p}: expected cut {cut:.4f}, best cut sampled {best:.1%}")
