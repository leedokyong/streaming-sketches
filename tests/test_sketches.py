"""간단한 정확성 테스트:  python -m tests.test_sketches"""
from collections import Counter
import random

from src.bloom_filter import BloomFilter
from src.count_min_sketch import CountMinSketch
from src.hyperloglog import HyperLogLog


def test_bloom():
    bf = BloomFilter.from_capacity(10_000, 0.01)
    items = [f"in{i}".encode() for i in range(10_000)]
    for x in items:
        bf.add(x)
    assert all(x in bf for x in items), "False Negative 발생"
    fp = sum(f"out{i}".encode() in bf for i in range(50_000)) / 50_000
    assert fp < 0.02, fp
    print(f"bloom ok  m={bf.m} k={bf.k} fpr={fp:.4f} (theory {bf.expected_fpr():.4f})")


def test_cms():
    rng = random.Random(1)
    data = [str(int(rng.paretovariate(1.2))).encode() for _ in range(50_000)]
    truth = Counter(data)
    for cu in (False, True):
        cms = CountMinSketch(512, 4, conservative=cu)
        for x in data:
            cms.add(x)
        assert all(cms.estimate(x) >= c for x, c in truth.items()), "과소추정 발생"
        err = sum(cms.estimate(x) - c for x, c in truth.items()) / len(truth)
        print(f"cms ok   conservative={cu} mean_abs_err={err:.2f}")


def test_hll():
    for n in (100, 10_000, 200_000):
        h = HyperLogLog(12)
        for i in range(n):
            h.add(str(i).encode())
        rel = abs(h.count() - n) / n
        assert rel < 0.05, (n, rel)
        print(f"hll ok   n={n} est={h.count():.0f} rel_err={rel:.4f}")
    a, b = HyperLogLog(12), HyperLogLog(12)
    for i in range(50_000):
        a.add(str(i).encode())
        b.add(str(i + 25_000).encode())
    a.merge(b)
    print(f"hll merge ok est={a.count():.0f} (true 75000)")


if __name__ == "__main__":
    test_bloom(); test_cms(); test_hll()
