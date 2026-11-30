"""공통 해시 유틸리티.

모든 자료구조는 hashlib.blake2b 를 사용한다.
- 결정적(deterministic): 실행할 때마다 같은 결과 → 실험 재현 가능
  (파이썬 내장 hash() 는 PYTHONHASHSEED 에 따라 실행마다 바뀌므로 사용하지 않음)
- salt 에 seed 를 넣어 서로 독립적인 해시 함수 계열을 만든다.
"""
import hashlib

MASK64 = (1 << 64) - 1


def make_salt(seed: int) -> bytes:
    """blake2b salt(최대 16바이트)로 사용할 seed 바이트."""
    return int(seed).to_bytes(16, "little", signed=False)


def hash64(data: bytes, salt: bytes) -> int:
    """64비트 해시값."""
    return int.from_bytes(hashlib.blake2b(data, digest_size=8, salt=salt).digest(), "little")


def hash128_pair(data: bytes, salt: bytes) -> tuple[int, int]:
    """128비트 해시를 두 개의 64비트 값(h1, h2)으로 나눈다.

    Kirsch–Mitzenmacher 이중 해싱 g_i(x) = h1(x) + i * h2(x) 에 사용.
    h2 를 홀수로 만들어 g_i 가 같은 값을 반복하는 경우를 줄인다.
    """
    d = hashlib.blake2b(data, digest_size=16, salt=salt).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1
