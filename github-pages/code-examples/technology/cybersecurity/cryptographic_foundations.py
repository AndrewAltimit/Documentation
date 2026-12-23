"""
Cryptographic constructions in their simplest correct form, for teaching.

Miller-Rabin, elliptic-curve arithmetic, Regev's LWE encryption, Lamport and
Merkle signatures, a Schnorr proof, and Paillier encryption.

Not for production. Nothing here is constant-time, inputs are barely checked,
and the LWE part uses toy parameters and a non-cryptographic generator. Use a
vetted library for real data.

Running the file checks each construction. Requires NumPy.
"""

import hashlib
import os
import secrets
from math import gcd

import numpy as np

# Number Theory for Cryptography


def miller_rabin(n, k=40):
    """Miller-Rabin test: a composite passes with probability at most 4**-k"""
    if n < 2:
        return False
    if n == 2 or n == 3:
        return True
    if n % 2 == 0:
        return False

    # Write n-1 as 2^r * d
    r, d = 0, n - 1
    while d % 2 == 0:
        r += 1
        d //= 2

    # Witness loop
    for _ in range(k):
        a = 2 + secrets.randbelow(n - 3)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue

        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def generate_prime(bits):
    """Generate a prime number with specified bit length"""
    while True:
        p = secrets.randbits(bits)
        p |= (1 << (bits - 1)) | 1  # Ensure MSB is 1 and number is odd
        if miller_rabin(p):
            return p


# Elliptic Curves


class EllipticCurve:
    """Elliptic curve over finite field: y² = x³ + ax + b (mod p)"""

    def __init__(self, a, b, p):
        self.a = a
        self.b = b
        self.p = p

    def is_on_curve(self, point):
        if point is None:
            return True  # Point at infinity
        x, y = point
        return (y * y - x * x * x - self.a * x - self.b) % self.p == 0

    def point_addition(self, P, Q):
        """Add two points on the elliptic curve"""
        if P is None:
            return Q
        if Q is None:
            return P

        x1, y1 = P
        x2, y2 = Q

        if x1 == x2:
            if (y1 + y2) % self.p == 0:
                return None  # P + (-P), including doubling a point with y = 0
            # Point doubling
            s = (3 * x1 * x1 + self.a) * pow(2 * y1, -1, self.p) % self.p
        else:
            # Point addition
            s = (y2 - y1) * pow(x2 - x1, -1, self.p) % self.p

        x3 = (s * s - x1 - x2) % self.p
        y3 = (s * (x1 - x3) - y1) % self.p

        return (x3, y3)

    def scalar_multiplication(self, k, P):
        """Multiply point P by scalar k using double-and-add"""
        result = None
        addend = P

        while k:
            if k & 1:
                result = self.point_addition(result, addend)
            addend = self.point_addition(addend, addend)
            k >>= 1

        return result


# Example: secp256k1 parameters (used in Bitcoin)
secp256k1 = EllipticCurve(
    a=0, b=7, p=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
)


# Post-Quantum Cryptography - Lattice-Based Cryptography


class LearningWithErrors:
    """Regev's bit encryption from Learning with Errors (LWE)

    Decryption is right while the summed error stays below q/4. The error has
    standard deviation of about sigma * sqrt(m / 2).
    """

    def __init__(self, n, q, sigma):
        self.n = n  # Dimension of the secret
        self.m = n * q.bit_length()  # Number of samples, about n log q
        self.q = q  # Modulus
        self.sigma = sigma  # Standard deviation of the error
        self.rng = np.random.default_rng()  # Not a cryptographic generator

    def generate_keypair(self):
        """Generate public and private keys"""
        # Private key: random vector s
        s = self.rng.integers(0, self.q, size=self.n)

        # Public key: (A, b = As + e)
        A = self.rng.integers(0, self.q, size=(self.m, self.n))
        e = np.rint(self.rng.normal(0, self.sigma, size=self.m)).astype(np.int64)
        b = (A @ s + e) % self.q

        return (A, b), s

    def encrypt(self, public_key, message_bit):
        """Encrypt a single bit"""
        A, b = public_key

        # Random subset of the samples
        r = self.rng.integers(0, 2, size=self.m)

        # Ciphertext: (u = A^T r, v = b^T r + m * q/2)
        u = (A.T @ r) % self.q
        v = (np.dot(b, r) + message_bit * (self.q // 2)) % self.q

        return u, v

    def decrypt(self, private_key, ciphertext):
        """Decrypt a single bit"""
        s = private_key
        u, v = ciphertext

        # Compute v - s^T u
        result = (v - np.dot(s, u)) % self.q

        # Decode: check if closer to 0 or q/2
        return int(self.q // 4 < result < 3 * self.q // 4)


# Hash-Based Signatures (Lamport one-time keys under a Merkle tree)


class MerkleSignature:
    """Merkle's many-time signature: 2**height one-time keys, one public root

    Each leaf is a Lamport key: two secrets per digest bit. Signing reveals one
    secret of each pair, so a leaf must never sign twice. XMSS, LMS and SLH-DSA
    are the refined, standardized descendants.
    """

    def __init__(self, height, hash_func=hashlib.sha256):
        self.height = height
        self.num_leaves = 2**height
        self.hash = lambda data: hash_func(data).digest()
        self.bits = 8 * hash_func().digest_size

    def _digest_bits(self, message):
        digest = int.from_bytes(self.hash(message), "big")
        return [(digest >> i) & 1 for i in range(self.bits)]

    def _leaf(self, public):
        return self.hash(b"\x00" + b"".join(half for pair in public for half in pair))

    def generate_keypair(self):
        """Return (root, private key)"""
        secret_keys = [
            [(os.urandom(32), os.urandom(32)) for _ in range(self.bits)]
            for _ in range(self.num_leaves)
        ]
        public_keys = [
            [(self.hash(s0), self.hash(s1)) for s0, s1 in key] for key in secret_keys
        ]
        tree = [[self._leaf(public) for public in public_keys]]
        while len(tree[-1]) > 1:
            row = tree[-1]
            tree.append(
                [
                    self.hash(b"\x01" + row[i] + row[i + 1])
                    for i in range(0, len(row), 2)
                ]
            )
        private_key = {"secret": secret_keys, "public": public_keys, "tree": tree}
        private_key["next"] = 0
        return tree[-1][0], private_key

    def sign(self, private_key, message):
        """Sign bytes with the next unused leaf"""
        index = private_key["next"]
        if index >= self.num_leaves:
            raise ValueError("every one-time key has been used")
        private_key["next"] = index + 1

        bits = self._digest_bits(message)
        revealed = [
            pair[bit] for pair, bit in zip(private_key["secret"][index], bits)
        ]
        # The verifier hashes the revealed halves and needs the others as given
        others = [
            pair[1 - bit] for pair, bit in zip(private_key["public"][index], bits)
        ]
        path = [
            private_key["tree"][level][(index >> level) ^ 1]
            for level in range(self.height)
        ]
        return index, revealed, others, path

    def verify(self, root, message, signature):
        """Rebuild the leaf from the signature, then climb to the root"""
        index, revealed, others, path = signature
        if not 0 <= index < self.num_leaves or len(path) != self.height:
            return False
        if len(revealed) != self.bits or len(others) != self.bits:
            return False
        public = []
        for bit, secret, other in zip(self._digest_bits(message), revealed, others):
            opened = self.hash(secret)
            public.append((other, opened) if bit else (opened, other))
        node = self._leaf(public)
        for level, sibling in enumerate(path):
            if (index >> level) & 1:
                node = self.hash(b"\x01" + sibling + node)
            else:
                node = self.hash(b"\x01" + node + sibling)
        return node == root


# Zero-Knowledge Proofs - Schnorr Protocol


class SchnorrProtocol:
    """Schnorr proof of knowledge, made non-interactive with Fiat-Shamir"""

    def __init__(self, p, q, g):
        self.p = p  # Prime modulus
        self.q = q  # Prime order of g
        self.g = g  # Element of order q

    def _challenge(self, y, t, message):
        data = f"{self.p}|{self.q}|{self.g}|{y}|{t}|{message}".encode()
        return int.from_bytes(hashlib.sha256(data).digest(), "big") % self.q

    def prove_knowledge(self, x, message):
        """Prove knowledge of x such that y = g^x mod p"""
        # Public value
        y = pow(self.g, x, self.p)

        # Commitment
        r = secrets.randbelow(self.q)  # Must never repeat
        t = pow(self.g, r, self.p)

        # Challenge (Fiat-Shamir)
        c = self._challenge(y, t, message)

        # Response
        s = (r + c * x) % self.q

        return y, t, s

    def verify_proof(self, proof, message):
        """Verify a proof (y, t, s)"""
        y, t, s = proof

        # Both values must lie in the subgroup of order q
        if not all(0 < v < self.p and pow(v, self.q, self.p) == 1 for v in (y, t)):
            return False

        # Verify: g^s = t * y^c mod p
        c = self._challenge(y, t, message)
        return pow(self.g, s, self.p) == t * pow(y, c, self.p) % self.p


# Homomorphic Encryption - Paillier Cryptosystem


class PaillierCrypto:
    """Additively homomorphic Paillier cryptosystem"""

    def __init__(self, bits=2048):
        self.bits = bits

    def generate_keypair(self):
        """Generate Paillier keypair"""
        # Generate two large primes
        p = generate_prime(self.bits // 2)
        q = generate_prime(self.bits // 2)
        while q == p:
            q = generate_prime(self.bits // 2)

        n = p * q
        g = n + 1  # Simple choice for g

        # Private key components
        lambda_n = (p - 1) * (q - 1)
        mu = pow(self._L(pow(g, lambda_n, n * n), n), -1, n)

        public_key = (n, g)
        private_key = (lambda_n, mu)

        return public_key, private_key

    def _L(self, x, n):
        """L function for Paillier"""
        return (x - 1) // n

    def encrypt(self, public_key, plaintext):
        """Encrypt plaintext"""
        n, g = public_key

        # Random r where gcd(r, n) = 1
        r = secrets.randbelow(n)
        while gcd(r, n) != 1:
            r = secrets.randbelow(n)

        # Ciphertext: c = g^m * r^n mod n^2
        ciphertext = (pow(g, plaintext, n * n) * pow(r, n, n * n)) % (n * n)
        return ciphertext

    def decrypt(self, public_key, private_key, ciphertext):
        """Decrypt ciphertext"""
        n, g = public_key
        lambda_n, mu = private_key

        # Plaintext: m = L(c^lambda mod n^2) * mu mod n
        plaintext = (self._L(pow(ciphertext, lambda_n, n * n), n) * mu) % n
        return plaintext

    def add_encrypted(self, public_key, c1, c2):
        """Add two encrypted values (homomorphic property)"""
        n, _ = public_key
        return (c1 * c2) % (n * n)

    def multiply_encrypted(self, public_key, ciphertext, scalar):
        """Multiply encrypted value by scalar"""
        n, _ = public_key
        return pow(ciphertext, scalar, n * n)


if __name__ == "__main__":
    # 2**127 - 1 is prime; 561 is a Carmichael number, which fools Fermat's test
    assert miller_rabin(2**127 - 1) and not miller_rabin(561)

    # Multiplying the secp256k1 base point by the group order gives infinity
    G = (
        0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
        0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
    )
    order = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    assert secp256k1.is_on_curve(G)
    assert secp256k1.scalar_multiplication(order, G) is None

    lwe = LearningWithErrors(n=64, q=3329, sigma=1.0)
    lwe_public, lwe_secret = lwe.generate_keypair()
    for bit in [0, 1] * 50:
        assert lwe.decrypt(lwe_secret, lwe.encrypt(lwe_public, bit)) == bit

    merkle = MerkleSignature(height=2)
    root, merkle_secret = merkle.generate_keypair()
    for text in (b"first", b"second", b"third", b"fourth"):
        signed = merkle.sign(merkle_secret, text)
        assert merkle.verify(root, text, signed)
        assert not merkle.verify(root, text + b"!", signed)

    # 2 has order 11 modulo 23 (toy group)
    schnorr = SchnorrProtocol(p=23, q=11, g=2)
    y, t, response = schnorr.prove_knowledge(7, "hello")
    assert y == 13 and schnorr.verify_proof((y, t, response), "hello")
    assert not schnorr.verify_proof((y, t, (response + 1) % 11), "hello")

    paillier = PaillierCrypto(bits=512)  # Small so that the check runs fast
    public, private = paillier.generate_keypair()
    c1, c2 = paillier.encrypt(public, 15), paillier.encrypt(public, 27)
    total = paillier.add_encrypted(public, c1, c2)
    assert paillier.decrypt(public, private, total) == 42
    tripled = paillier.multiply_encrypted(public, c1, 3)
    assert paillier.decrypt(public, private, tripled) == 45

    print("all checks passed")
