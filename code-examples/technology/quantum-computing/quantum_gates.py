"""
Quantum gates and a small state-vector circuit simulator. Requires NumPy.

Qubit 0 is the leftmost (most significant) bit of a basis label, as in textbooks.
Qiskit uses the opposite order.
"""

from typing import Dict, List, Optional, Union

import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {"I": I, "X": X, "Y": Y, "Z": Z}

H = (X + Z) / np.sqrt(2)
S = np.diag([1, 1j])  # S² = Z
T = np.diag([1, np.exp(1j * np.pi / 4)])  # T² = S


def rotation(axis: str, theta: float) -> np.ndarray:
    """Rotation about a Bloch-sphere axis "X", "Y" or "Z": exp(-iθσ/2)"""
    return np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * PAULIS[axis]


def phase(theta: float) -> np.ndarray:
    """diag(1, e^{iθ})"""
    return np.diag([1, np.exp(1j * theta)])


def controlled(U: np.ndarray) -> np.ndarray:
    """Apply U when an added first qubit is 1"""
    n = U.shape[0]
    CU = np.eye(2 * n, dtype=complex)
    CU[n:, n:] = U
    return CU


CNOT = controlled(X)  # control first, target second
CZ = controlled(Z)
SWAP = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
TOFFOLI = controlled(CNOT)
FREDKIN = controlled(SWAP)


class QuantumCircuit:
    """A list of gates, each a matrix and the qubits it acts on"""

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self.gates = []

    def add_gate(
        self, gate: np.ndarray, qubits: Union[int, List[int]]
    ) -> "QuantumCircuit":
        """Append a gate. The first listed qubit is the gate's most significant bit."""
        qubits = [qubits] if isinstance(qubits, int) else list(qubits)
        if gate.shape != (2 ** len(qubits),) * 2 or len(set(qubits)) != len(qubits):
            raise ValueError(f"{gate.shape} gate does not fit qubits {qubits}")
        self.gates.append((gate, qubits))
        return self

    def append(self, other: "QuantumCircuit", offset: int = 0) -> "QuantumCircuit":
        """Append another circuit, with its qubit 0 on this circuit's qubit `offset`"""
        for gate, qubits in other.gates:
            self.add_gate(gate, [q + offset for q in qubits])
        return self

    def inverse(self) -> "QuantumCircuit":
        """The circuit that undoes this one: adjoint gates in reverse order"""
        result = QuantumCircuit(self.num_qubits)
        for gate, qubits in reversed(self.gates):
            result.add_gate(gate.conj().T, qubits)
        return result

    def run(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Final amplitudes, starting from |0...0⟩ or the given state

        The state is reshaped to one axis per qubit, so each k-qubit gate costs
        O(2^k 2^n) and the full 2^n x 2^n matrix is never built.
        """
        n = self.num_qubits
        if state is None:
            state = np.zeros(2**n)
            state[0] = 1
        psi = np.asarray(state, dtype=complex).reshape([2] * n)

        for gate, qubits in self.gates:
            k = len(qubits)
            psi = np.moveaxis(psi, qubits, range(k))
            psi = (gate @ psi.reshape(2**k, -1)).reshape([2] * n)
            psi = np.moveaxis(psi, range(k), qubits)

        return psi.reshape(-1)

    def unitary(self) -> np.ndarray:
        """Matrix of the whole circuit, one column per basis state. Small n only."""
        return np.array([self.run(e) for e in np.eye(2**self.num_qubits)]).T

    def depth(self) -> int:
        """Number of layers when gates on different qubits run in parallel"""
        busy_until = [0] * self.num_qubits
        for _, qubits in self.gates:
            layer = max(busy_until[q] for q in qubits) + 1
            for q in qubits:
                busy_until[q] = layer
        return max(busy_until)


def probabilities(state: np.ndarray) -> Dict[str, float]:
    """Outcome probabilities by bit string, leaving out those below 1e-12"""
    n = int(np.log2(len(state)))
    return {
        format(i, f"0{n}b"): float(p)
        for i, p in enumerate(np.abs(state) ** 2)
        if p > 1e-12
    }


if __name__ == "__main__":
    bell = QuantumCircuit(2).add_gate(H, 0).add_gate(CNOT, [0, 1])
    print("Bell pair:", probabilities(bell.run()))
