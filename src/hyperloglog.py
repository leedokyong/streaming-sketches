"""HyperLogLog 직접 구현 (Flajolet et al., 2007 + 소규모 보정).

- 64비트 해시의 상위 p 비트 → 레지스터 번호(m = 2^p 개)
- 나머지 (64-p) 비트에서 '처음 1 이 나오는 위치'(ρ = 선행 0 개수 + 1)
- 레지스터에는 지금까지 본 ρ 의 최댓값만 저장(1바이트, 이론적으로 6비트면 충분)
- 추정: E = α_m · m² / Σ 2^{-M[j]}
- 소규모 보정: E ≤ 2.5m 이고 빈 레지스터 V>0 이면 Linear Counting m·ln(m/V)
- 64비트 해시를 쓰므로 대규모(2^32 근처) 보정은 필요 없음
- 이론 표준오차 ≈ 1.04 / √m
"""
import math

from .hashing import MASK64, hash64, make_salt


def _alpha(m: int) -> float:
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1 + 1.079 / m)


class HyperLogLog:
    def __init__(self, p: int, seed: int = 0):
        if not 4 <= p <= 18:
            raise ValueError("p 는 4~18")
        self.p = p
        self.m = 1 << p
        self.registers = bytearray(self.m)
        self.alpha = _alpha(self.m)
        self.salt = make_salt(seed)
        self._max_rho = 64 - p + 1

    def add(self, item: bytes) -> None:
        self.add_hash(hash64(item, self.salt))

    def add_hash(self, h: int) -> None:
        """이미 계산된 64비트 해시로 갱신 (같은 salt 로 만든 해시여야 함)."""
        p = self.p
        idx = h >> (64 - p)
        w = (h << p) & MASK64
        rho = self._max_rho if w == 0 else 65 - w.bit_length()
        if rho > self.registers[idx]:
            self.registers[idx] = rho

    def count(self) -> float:
        m = self.m
        regs = self.registers
        z = 0.0
        for r in regs:
            z += 2.0 ** -r
        e = self.alpha * m * m / z
        if e <= 2.5 * m:
            v = regs.count(0)
            if v:
                return m * math.log(m / v)  # Linear Counting
        return e

    def merge(self, other: "HyperLogLog") -> None:
        """두 스트림의 합집합 추정 (분산 처리 시 레지스터별 max)."""
        if other.p != self.p or other.salt != self.salt:
            raise ValueError("p 와 seed 가 같아야 병합 가능")
        self.registers = bytearray(max(a, b) for a, b in zip(self.registers, other.registers))

    # ---- 분석용 ----
    def size_bytes(self) -> int:
        return self.m

    def theoretical_std_error(self) -> float:
        return 1.04 / math.sqrt(self.m)
