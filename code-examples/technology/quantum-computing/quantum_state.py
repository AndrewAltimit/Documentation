"""
Pure states and density matrices: measurement, purity, entropy and entanglement.
Requires NumPy.
"""

from typing import List, Optional, Tuple

import numpy as np


class QuantumState:
    """A pure state |ψ⟩ = Σᵢ αᵢ|i⟩, normalized on construction"""

    def __init__(self, coefficients: np.ndarray):
        self.coefficients = np.array(coefficients, dtype=complex)
        norm = np.linalg.norm(self.coefficients)
        if norm == 0:
            raise ValueError("The zero vector is not a quantum state")
        self.coefficients /= norm

    def inner_product(self, other: "QuantumState") -> complex:
        """Compute ⟨ψ|φ⟩"""
        return np.vdot(self.coefficients, other.coefficients)

    def tensor_product(self, other: "QuantumState") -> "QuantumState":
        """Compute |ψ⟩ ⊗ |φ⟩"""
        return QuantumState(np.kron(self.coefficients, other.coefficients))

    def expectation_value(self, operator: np.ndarray) -> float:
        """Compute ⟨ψ|A|ψ⟩ for a Hermitian operator A"""
        return np.vdot(self.coefficients, operator @ self.coefficients).real

    def measure(self, basis: Optional[np.ndarray] = None) -> Tuple[int, "QuantumState"]:
        """
        Projective measurement: sample an outcome and collapse the state

        The columns of `basis` are the orthonormal measurement vectors. The default
        is the computational basis.
        """
        if basis is None:
            basis = np.eye(len(self.coefficients))
        probabilities = np.abs(basis.conj().T @ self.coefficients) ** 2
        outcome = np.random.choice(len(probabilities), p=probabilities)
        return outcome, QuantumState(basis[:, outcome])


class DensityMatrix:
    """A mixed state ρ: Hermitian, positive semidefinite, unit trace"""

    def __init__(self, matrix: np.ndarray):
        self.matrix = np.array(matrix, dtype=complex)

        if not np.allclose(self.matrix, self.matrix.conj().T):
            raise ValueError("Density matrix must be Hermitian")
        if not np.isclose(np.trace(self.matrix), 1):
            raise ValueError("Density matrix must have unit trace")
        if np.linalg.eigvalsh(self.matrix)[0] < -1e-10:
            raise ValueError("Density matrix must be positive semidefinite")

    @classmethod
    def from_pure_state(cls, state: QuantumState) -> "DensityMatrix":
        """Create density matrix from pure state: ρ = |ψ⟩⟨ψ|"""
        return cls(np.outer(state.coefficients, state.coefficients.conj()))

    @classmethod
    def from_ensemble(
        cls, states: List[QuantumState], probabilities: List[float]
    ) -> "DensityMatrix":
        """Create mixed state: ρ = Σᵢ pᵢ|ψᵢ⟩⟨ψᵢ|"""
        return cls(
            sum(
                p * np.outer(s.coefficients, s.coefficients.conj())
                for p, s in zip(probabilities, states)
            )
        )

    def purity(self) -> float:
        """Tr(ρ²): 1 for a pure state, 1/dimension for the maximally mixed state"""
        return np.trace(self.matrix @ self.matrix).real

    def von_neumann_entropy(self) -> float:
        """S = -Tr(ρ log₂ ρ), in bits"""
        eigenvalues = np.linalg.eigvalsh(self.matrix)
        eigenvalues = eigenvalues[eigenvalues > 1e-12]
        return max(0.0, float(np.sum(eigenvalues * np.log2(1 / eigenvalues))))

    def partial_trace(
        self, subsystem_dims: List[int], trace_out: List[int]
    ) -> "DensityMatrix":
        """Reduced state after discarding the subsystems listed in trace_out"""
        n = len(subsystem_dims)
        rho = self.matrix.reshape(list(subsystem_dims) * 2)

        # Row axes come first, column axes second. Work from the last subsystem so
        # that the earlier axis numbers stay valid.
        for removed, idx in enumerate(sorted(trace_out, reverse=True)):
            rho = np.trace(rho, axis1=idx, axis2=idx + n - removed)

        dim = int(np.sqrt(rho.size))
        return DensityMatrix(rho.reshape(dim, dim))


def entanglement_entropy(
    state: QuantumState, subsystem_dims: List[int], partition: List[int]
) -> float:
    """
    Entanglement between the subsystems in `partition` and the rest, in bits

    Valid for pure states only: the entropy of part of a mixed state also counts
    ordinary classical uncertainty.
    """
    rho = DensityMatrix.from_pure_state(state)
    return rho.partial_trace(subsystem_dims, partition).von_neumann_entropy()


if __name__ == "__main__":
    bell = QuantumState([1, 0, 0, 1])
    product = QuantumState([1, 1]).tensor_product(QuantumState([1, 0]))
    print("Entanglement of a Bell pair:", entanglement_entropy(bell, [2, 2], [1]))
    print("Entanglement of |+0>:       ", entanglement_entropy(product, [2, 2], [1]))
