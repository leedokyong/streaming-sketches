"""Bloom Filter 직접 구현.

- m 비트 배열(bytearray) + k 개 해시 함수
- add(x): k 개 위치의 비트를 1 로 설정
- x in bf: k 개 비트가 모두 1 이면 "있을 수 있음", 하나라도 0 이면 "확실히 없음"
  → False Negative 는 0, False Positive 는 확률적으로 발생
- k 개 해시는 128비트 해시 하나에서 이중 해싱(g_i = h1 + i*h2 mod m)으로 생성
- 이론 FPR ≈ (1 - e^{-kn/m})^k,  최적 k = (m/n) ln 2
"""
import math

from .hashing import hash128_pair, make_salt


class BloomFilter:
    def __init__(self, m_bits: int, k: int, seed: int = 0):
        if m_bits <= 0 or k <= 0:
            raise ValueError("m_bits, k 는 양수여야 함")
        self.m = int(m_bits)
        self.k = int(k)
        self.bits = bytearray((self.m + 7) // 8)
        self.n_added = 0
        self._salt = make_salt(seed)

    @classmethod
    def from_capacity(cls, n: int, fpr: float, seed: int = 0) -> "BloomFilter":
        """예상 원소 수 n, 목표 FPR 로부터 최적 m, k 계산."""
        m = math.ceil(-n * math.log(fpr) / (math.log(2) ** 2))
        k = max(1, round(m / n * math.log(2)))
        return cls(m, k, seed)

    @staticmethod
    def optimal_k(bits_per_element: float) -> int:
        return max(1, round(bits_per_element * math.log(2)))

    def _indexes(self, item: bytes):
        h1, h2 = hash128_pair(item, self._salt)
        m = self.m
        return [(h1 + i * h2) % m for i in range(self.k)]

    def add(self, item: bytes) -> None:
        bits = self.bits
        for idx in self._indexes(item):
            bits[idx >> 3] |= 1 << (idx & 7)
        self.n_added += 1

    def __contains__(self, item: bytes) -> bool:
        bits = self.bits
        for idx in self._indexes(item):
            if not (bits[idx >> 3] >> (idx & 7)) & 1:
                return False
        return True

    # ---- 분석용 ----
    def size_bytes(self) -> int:
        return len(self.bits)

    def fill_ratio(self) -> float:
        """1 로 설정된 비트 비율."""
        return int.from_bytes(self.bits, "little").bit_count() / self.m

    def expected_fpr(self, n: int | None = None) -> float:
        n = self.n_added if n is None else n
        return (1.0 - math.exp(-self.k * n / self.m)) ** self.k
