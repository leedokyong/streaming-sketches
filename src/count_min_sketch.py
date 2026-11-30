"""Count-Min Sketch 직접 구현.

- depth(d) 개 행 × width(w) 개 카운터 (array('I'), 카운터당 4바이트)
- add(x): 각 행 i 에서 해시 위치 h_i(x) 카운터를 +1
- estimate(x): 각 행의 해당 카운터 중 최솟값
  → 항상 실제값 이상(과대추정만 발생, 과소추정 없음)
- 보장: 확률 1-δ 이상으로  추정값 ≤ 실제값 + εN,
        ε = e / w,  δ = e^{-d}   (N = 전체 스트림 길이)
- conservative=True: Conservative Update 변형
  (현재 최솟값+1 보다 작은 카운터만 올려 과대추정을 줄임)
"""
import math
from array import array

from .hashing import hash128_pair, make_salt


class CountMinSketch:
    def __init__(self, width: int, depth: int, seed: int = 0, conservative: bool = False):
        if width <= 0 or depth <= 0:
            raise ValueError("width, depth 는 양수여야 함")
        self.w = int(width)
        self.d = int(depth)
        self.conservative = conservative
        self.table = [array("I", bytes(4 * self.w)) for _ in range(self.d)]
        self.total = 0
        self._salt = make_salt(seed)

    @classmethod
    def from_error(cls, eps: float, delta: float, **kw) -> "CountMinSketch":
        """오차 ε, 실패확률 δ 로부터 w = ⌈e/ε⌉, d = ⌈ln(1/δ)⌉."""
        return cls(math.ceil(math.e / eps), math.ceil(math.log(1 / delta)), **kw)

    def _indexes(self, item: bytes):
        h1, h2 = hash128_pair(item, self._salt)
        w = self.w
        return [(h1 + i * h2) % w for i in range(self.d)]

    def add(self, item: bytes, count: int = 1) -> None:
        idxs = self._indexes(item)
        table = self.table
        if not self.conservative:
            for row, j in zip(table, idxs):
                row[j] += count
        else:
            new = min(row[j] for row, j in zip(table, idxs)) + count
            for row, j in zip(table, idxs):
                if row[j] < new:
                    row[j] = new
        self.total += count

    def estimate(self, item: bytes) -> int:
        return min(row[j] for row, j in zip(self.table, self._indexes(item)))

    # ---- 분석용 ----
    def size_bytes(self) -> int:
        return self.w * self.d * self.table[0].itemsize

    @property
    def epsilon(self) -> float:
        return math.e / self.w

    @property
    def delta(self) -> float:
        return math.exp(-self.d)
