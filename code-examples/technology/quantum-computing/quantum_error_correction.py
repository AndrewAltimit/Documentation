"""
Stabilizer codes: syndromes, a lookup decoder, the five-qubit code, the rotated
surface code and the toric code. Requires NumPy and quantum_gates.py.

Pauli operators are strings such as "XZZXI". Signs and phases are ignored: they do
not affect which errors are detected or corrected.
"""

from itertools import combinations, product
from typing import Dict, List, Tuple

import numpy as np
from quantum_gates import PAULIS, QuantumCircuit

PAULI_PRODUCT = {
    ("I", "I"): "I", ("I", "X"): "X", ("I", "Y"): "Y", ("I", "Z"): "Z",
    ("X", "I"): "X", ("X", "X"): "I", ("X", "Y"): "Z", ("X", "Z"): "Y",
    ("Y", "I"): "Y", ("Y", "X"): "Z", ("Y", "Y"): "I", ("Y", "Z"): "X",
    ("Z", "I"): "Z", ("Z", "X"): "Y", ("Z", "Y"): "X", ("Z", "Z"): "I",
}  # fmt: skip


def commute(p: str, q: str) -> bool:
    """Pauli strings commute if they clash (differ, neither I) an even number of times"""
    return sum(a != b and "I" not in (a, b) for a, b in zip(p, q)) % 2 == 0


def multiply(p: str, q: str) -> str:
    """Product of two Pauli strings, up to a phase"""
    return "".join(PAULI_PRODUCT[pair] for pair in zip(p, q))


def apply_pauli(state: np.ndarray, pauli: str) -> np.ndarray:
    """Apply a Pauli string to a state vector"""
    circuit = QuantumCircuit(len(pauli))
    for qubit, p in enumerate(pauli):
        if p != "I":
            circuit.add_gate(PAULIS[p], qubit)
    return circuit.run(state)


class StabilizerCode:
    """An [[n, 1, d]] stabilizer code with a lookup-table decoder"""

    def __init__(
        self, generators: List[str], logical_x: str, logical_z: str, distance: int
    ):
        self.generators = generators
        self.logical_x = logical_x
        self.logical_z = logical_z
        self.distance = distance
        self.n = len(generators[0])
        self.table = self._build_table()

    def syndrome(self, error: str) -> Tuple[int, ...]:
        """One bit per generator: 1 where the error anticommutes with it"""
        return tuple(int(not commute(g, error)) for g in self.generators)

    def _build_table(self) -> Dict[Tuple[int, ...], str]:
        """
        Lightest error for each syndrome, up to weight (d-1)/2

        The table grows exponentially with distance. Large codes need a real decoder,
        such as minimum-weight perfect matching for the surface code.
        """
        table = {}
        for weight in range((self.distance - 1) // 2 + 1):
            for qubits in combinations(range(self.n), weight):
                for paulis in product("XYZ", repeat=weight):
                    error = ["I"] * self.n
                    for q, p in zip(qubits, paulis):
                        error[q] = p
                    error = "".join(error)
                    table.setdefault(self.syndrome(error), error)
        return table

    def decode(self, syndrome: Tuple[int, ...]) -> str:
        """Correction for a syndrome; identity if it is not in the table"""
        return self.table.get(tuple(syndrome), "I" * self.n)

    def corrects(self, error: str) -> bool:
        """
        Does decoding undo this error?

        Error times correction must commute with every generator and both logical
        operators. It is then itself a stabilizer, which leaves the data unchanged.
        """
        residual = multiply(error, self.decode(self.syndrome(error)))
        checks = self.generators + [self.logical_x, self.logical_z]
        return all(commute(residual, c) for c in checks)

    def encode(self, alpha: complex, beta: complex) -> np.ndarray:
        """
        State vector of α|0⟩_L + β|1⟩_L

        |0⟩_L is |0...0⟩ projected onto the +1 space of every generator. This needs
        |0...0⟩ to be a +1 state of logical Z, which holds when it is made of Zs.
        """
        zero = np.zeros(2**self.n, dtype=complex)
        zero[0] = 1
        for g in self.generators:
            zero = (zero + apply_pauli(zero, g)) / 2
        zero /= np.linalg.norm(zero)
        return alpha * zero + beta * apply_pauli(zero, self.logical_x)

    def measure_syndrome(self, state: np.ndarray) -> Tuple[int, ...]:
        """Syndrome read from a state vector that is an eigenstate of every generator"""
        return tuple(
            int(np.vdot(state, apply_pauli(state, g)).real < 0) for g in self.generators
        )


def five_qubit_code() -> StabilizerCode:
    """The [[5,1,3]] code, the smallest that corrects any single-qubit error"""
    return StabilizerCode(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], "XXXXX", "ZZZZZ", 3)


def rotated_surface_code(d: int) -> StabilizerCode:
    """
    The [[d², 1, d]] rotated surface code, for odd d

    Data qubits sit on a d x d grid, numbered row by row. Checks sit on the faces
    between them in a checkerboard of X and Z, plus two-qubit checks on alternate
    edge faces: X on the top and bottom, Z on the left and right.
    """
    if d < 3 or d % 2 == 0:
        raise ValueError("d must be odd and at least 3")

    def pauli(kind: str, cells: List[Tuple[int, int]]) -> str:
        qubits = {r * d + c for r, c in cells}
        return "".join(kind if q in qubits else "I" for q in range(d * d))

    generators = []
    for r in range(-1, d):
        for c in range(-1, d):
            kind = "X" if (r + c) % 2 == 0 else "Z"
            cells = [
                (i, j)
                for i in (r, r + 1)
                for j in (c, c + 1)
                if 0 <= i < d and 0 <= j < d
            ]
            top_or_bottom = r in (-1, d - 1)
            if len(cells) == 4 or (
                len(cells) == 2 and kind == ("X" if top_or_bottom else "Z")
            ):
                generators.append(pauli(kind, cells))

    logical_x = pauli("X", [(r, 0) for r in range(d)])
    logical_z = pauli("Z", [(0, c) for c in range(d)])
    return StabilizerCode(generators, logical_x, logical_z, d)


def toric_code(rows: int, cols: int) -> Tuple[List[str], List[str]]:
    """
    Vertex (X) and face (Z) checks of the toric code

    Qubits sit on the edges of a grid that wraps around both ways: edge (r, c, 0)
    runs right from vertex (r, c), edge (r, c, 1) runs down. The 2·rows·cols qubits
    encode two logical qubits, because one check of each type is the product of the
    others.
    """
    n = 2 * rows * cols

    def pauli(kind: str, edges: List[Tuple[int, int, int]]) -> str:
        qubits = {2 * ((r % rows) * cols + c % cols) + e for r, c, e in edges}
        return "".join(kind if q in qubits else "I" for q in range(n))

    vertices, faces = [], []
    for r in range(rows):
        for c in range(cols):
            vertices.append(
                pauli("X", [(r, c, 0), (r, c, 1), (r, c - 1, 0), (r - 1, c, 1)])
            )
            faces.append(
                pauli("Z", [(r, c, 0), (r, c, 1), (r + 1, c, 0), (r, c + 1, 1)])
            )
    return vertices, faces


def logical_error_rate(code: StabilizerCode, p: float, trials: int = 50000) -> float:
    """
    Fraction of trials the decoder gets wrong

    Each data qubit suffers X, Y or Z with total probability p. Syndrome measurement
    is perfect here, which is far kinder than a real device.
    """
    rng = np.random.default_rng(0)
    draws = rng.choice(list("IXYZ"), size=(trials, code.n), p=[1 - p] + [p / 3] * 3)
    return sum(not code.corrects("".join(row)) for row in draws) / trials


if __name__ == "__main__":
    code = five_qubit_code()
    state = code.encode(0.6, 0.8j)
    damaged = apply_pauli(state, "IIYII")
    syndrome = code.measure_syndrome(damaged)
    fixed = apply_pauli(damaged, code.decode(syndrome))
    print(
        f"Y error on qubit 2: syndrome {syndrome}, correction {code.decode(syndrome)}"
    )
    print(f"Overlap with the original state: {abs(np.vdot(state, fixed)):.6f}")

    for d in (3, 5):
        rate = logical_error_rate(rotated_surface_code(d), 0.01)
        print(f"Surface code d = {d}: logical error rate {rate:.5f} at p = 0.01")
