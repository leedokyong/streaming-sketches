"""전체 실험 실행:  python experiments/run_all.py
결과는 results/results.json 에 저장된다.

모든 실험은 ratings.dat 을 한 줄씩 읽는 스트림(src.stream.stream_ratings)으로 처리한다.
처리 시간은 '파일 읽기+파싱+자료구조 갱신' 전체를 측정하고,
읽기+파싱만 한 기준 시간(read_baseline)을 따로 기록해 순수 알고리즘 비용을 분리한다.
메모리는 (1) 자료구조 자체 크기(size_bytes), (2) tracemalloc 으로 잰 실제 할당 최대치(peak) 두 가지.
"""
import json
import math
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bloom_filter import BloomFilter  # noqa: E402
from src.count_min_sketch import CountMinSketch  # noqa: E402
from src.hashing import hash64  # noqa: E402
from src.hyperloglog import HyperLogLog  # noqa: E402
from src.stream import pair_key, stream_ratings  # noqa: E402

DATA = ROOT / "data" / "ml-1m" / "ratings.dat"
OUT = ROOT / "results" / "results.json"
perf = time.perf_counter


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def traced(fn):
    """fn() 실행 중 파이썬 메모리 할당 최대치(bytes)."""
    tracemalloc.start()
    obj = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return obj, peak


def timed(fn, repeat=1):
    ts = []
    obj = None
    for _ in range(repeat):
        t0 = perf()
        obj = fn()
        ts.append(perf() - t0)
    return obj, statistics.median(ts)


# ---------------------------------------------------------------- 빌더
def build_exact_pairs():
    s = set()
    for u, m, _, _ in stream_ratings(DATA):
        s.add(pair_key(u, m))
    return s


def build_exact_movie_counts():
    c = Counter()
    for _, m, _, _ in stream_ratings(DATA):
        c[m] += 1
    return c


def build_bloom(m_bits, k, seed=0):
    bf = BloomFilter(m_bits, k, seed)
    for u, m, _, _ in stream_ratings(DATA):
        bf.add(pair_key(u, m))
    return bf


def build_cms(w, d, conservative=False, seed=0):
    cms = CountMinSketch(w, d, seed=seed, conservative=conservative)
    for _, m, _, _ in stream_ratings(DATA):
        cms.add(m)
    return cms


def build_hll(p, seed=0):
    h = HyperLogLog(p, seed)
    for u, m, _, _ in stream_ratings(DATA):
        h.add(pair_key(u, m))
    return h


# ---------------------------------------------------------------- 0. 데이터셋
def dataset_stats():
    log("dataset stats")
    n = 0
    users, movies = set(), set()
    ratings = Counter()
    tmin, tmax = math.inf, 0
    for u, m, r, t in stream_ratings(DATA):
        n += 1
        users.add(u)
        movies.add(m)
        ratings[int(r)] += 1
        t = int(t)
        tmin, tmax = min(tmin, t), max(tmax, t)

    def read_only():
        c = 0
        for _ in stream_ratings(DATA):
            c += 1
        return c

    _, t_read = timed(read_only, repeat=3)
    return {
        "records": n,
        "unique_users": len(users),
        "unique_movies": len(movies),
        "rating_hist": dict(sorted(ratings.items())),
        "ts_min": tmin,
        "ts_max": tmax,
        "file_bytes": DATA.stat().st_size,
        "read_baseline_sec": t_read,
        "read_throughput": n / t_read,
    }


# ---------------------------------------------------------------- 1. Bloom Filter
def bloom_experiments(truth_pairs, n):
    log("bloom: query sets")
    rng = random.Random(42)
    user_ids = sorted({p.split(b":")[0] for p in truth_pairs}, key=int)
    movie_ids = sorted({p.split(b":")[1] for p in truth_pairs}, key=int)
    negatives = set()
    while len(negatives) < 200_000:
        q = pair_key(rng.choice(user_ids), rng.choice(movie_ids))
        if q not in truth_pairs:
            negatives.add(q)
    negatives = sorted(negatives)
    positives = rng.sample(sorted(truth_pairs), 100_000)

    def evaluate(bf, t_build):
        t0 = perf()
        fp = sum(1 for q in negatives if q in bf)
        t_q = perf() - t0
        fn = sum(1 for q in positives if q not in bf)
        return {
            "m_bits": bf.m,
            "k": bf.k,
            "bits_per_element": bf.m / n,
            "size_bytes": bf.size_bytes(),
            "fpr": fp / len(negatives),
            "fpr_theory": bf.expected_fpr(n),
            "false_negatives": fn,
            "fill_ratio": bf.fill_ratio(),
            "build_sec": t_build,
            "insert_throughput": n / t_build,
            "query_throughput": len(negatives) / t_q,
        }

    res = {"n_inserted": n, "n_negative_queries": len(negatives), "n_positive_queries": len(positives)}

    sweep_b = []
    for b in [1, 2, 4, 6, 8, 10, 12, 16, 20]:
        k = BloomFilter.optimal_k(b)
        bf, t = timed(lambda: build_bloom(b * n, k))
        sweep_b.append(evaluate(bf, t))
        log(f"bloom b={b} k={k} fpr={sweep_b[-1]['fpr']:.5f}")
    res["sweep_bits"] = sweep_b

    sweep_k = []
    for k in range(1, 13):
        bf, t = timed(lambda: build_bloom(8 * n, k))
        sweep_k.append(evaluate(bf, t))
        log(f"bloom b=8 k={k} fpr={sweep_k[-1]['fpr']:.5f}")
    res["sweep_k"] = sweep_k

    # 같은 k 로 원소 수를 늘려 '과적재' 시 FPR 증가 관찰 (m = 1%-목표 설계 고정)
    design = BloomFilter.from_capacity(n // 4, 0.01)
    overload = []
    bf = BloomFilter(design.m, design.k)
    checkpoints = {n // 8, n // 4, n // 2, 3 * n // 4, n}
    for i, (u, m, _, _) in enumerate(stream_ratings(DATA), 1):
        bf.add(pair_key(u, m))
        if i in checkpoints:
            fp = sum(1 for q in negatives[:50_000] if q in bf) / 50_000
            overload.append({"inserted": i, "load_factor": i / (n // 4), "fpr": fp,
                             "fpr_theory": bf.expected_fpr(i), "fill_ratio": bf.fill_ratio()})
            log(f"bloom overload i={i} fpr={fp:.4f}")
    res["overload"] = {"design_capacity": n // 4, "m_bits": design.m, "k": design.k, "points": overload}
    return res, negatives


# ---------------------------------------------------------------- 2. Count-Min Sketch
def cms_experiments(truth):
    N = sum(truth.values())
    by_freq = sorted(truth.items(), key=lambda kv: -kv[1])
    top100 = by_freq[:100]
    median = statistics.median(truth.values())
    tail = [(k, c) for k, c in truth.items() if c <= median]
    top50_true = {k for k, _ in by_freq[:50]}

    def evaluate(cms, t_build):
        t0 = perf()
        est = {k: cms.estimate(k) for k in truth}
        t_q = perf() - t0
        errs = [est[k] - c for k, c in truth.items()]
        assert min(errs) >= 0, "CMS 과소추정 발생 (구현 오류)"
        bound = cms.epsilon * N
        top50_est = {k for k, _ in sorted(est.items(), key=lambda kv: -kv[1])[:50]}
        return {
            "width": cms.w,
            "depth": cms.d,
            "conservative": cms.conservative,
            "size_bytes": cms.size_bytes(),
            "epsilon": cms.epsilon,
            "delta": cms.delta,
            "bound_eps_N": bound,
            "mean_abs_err": statistics.fmean(errs),
            "max_abs_err": max(errs),
            "mean_rel_err": statistics.fmean((est[k] - c) / c for k, c in truth.items()),
            "top100_rel_err": statistics.fmean((est[k] - c) / c for k, c in top100),
            "tail_rel_err": statistics.fmean((est[k] - c) / c for k, c in tail),
            "exact_ratio": sum(1 for e in errs if e == 0) / len(errs),
            "within_bound_ratio": sum(1 for e in errs if e <= bound) / len(errs),
            "top50_precision": len(top50_est & top50_true) / 50,
            "build_sec": t_build,
            "insert_throughput": N / t_build,
            "query_throughput": len(truth) / t_q,
        }

    res = {"N": N, "distinct": len(truth), "median_count": median, "max_count": by_freq[0][1],
           "top_items": [[k.decode(), c] for k, c in by_freq[:10]]}

    sweep_w = []
    for w in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]:
        for cu in (False, True):
            cms, t = timed(lambda: build_cms(w, 4, conservative=cu))
            sweep_w.append(evaluate(cms, t))
        log(f"cms w={w} d=4 err={sweep_w[-2]['mean_abs_err']:.1f} cu_err={sweep_w[-1]['mean_abs_err']:.1f}")
    res["sweep_width"] = sweep_w

    sweep_d = []
    for d in [1, 2, 3, 4, 5, 6, 8, 10]:
        cms, t = timed(lambda: build_cms(256, d))
        sweep_d.append(evaluate(cms, t))
        log(f"cms w=256 d={d} err={sweep_d[-1]['mean_abs_err']:.1f}")
    res["sweep_depth"] = sweep_d

    equal = []
    for w, d in [(4096, 1), (2048, 2), (1024, 4), (512, 8), (256, 16)]:
        cms, t = timed(lambda: build_cms(w, d))
        equal.append(evaluate(cms, t))
        log(f"cms equal-memory w={w} d={d} err={equal[-1]['mean_abs_err']:.1f}")
    res["equal_memory"] = equal
    return res


# ---------------------------------------------------------------- 3. HyperLogLog
def hll_experiments(n_true_pairs, n_true_movies):
    ps = [4, 6, 8, 10, 12, 14, 16]
    seeds = range(5)
    pair_est = {p: [] for p in ps}
    movie_est = {p: [] for p in ps}
    trace = []  # seed 0: 스트림 진행에 따른 추정
    trace_ps = [8, 12, 16]
    for s in seeds:
        hp = {p: HyperLogLog(p, s) for p in ps}
        hm = {p: HyperLogLog(p, s) for p in ps}
        salt = hp[ps[0]].salt
        seen_movies = set() if s == 0 else None
        for i, (u, m, _, _) in enumerate(stream_ratings(DATA), 1):
            h = hash64(pair_key(u, m), salt)
            g = hash64(m, salt)
            for p in ps:
                hp[p].add_hash(h)
                hm[p].add_hash(g)
            if s == 0:
                seen_movies.add(m)
                if i % 50_000 == 0:
                    trace.append({"records": i, "true_pairs": i,
                                  **{f"p{p}": hp[p].count() for p in trace_ps}})
        for p in ps:
            pair_est[p].append(hp[p].count())
            movie_est[p].append(hm[p].count())
        log(f"hll seed={s} p12 pairs={pair_est[12][-1]:.0f} movies={movie_est[12][-1]:.0f}")

    def summarize(est, true):
        out = []
        for p in ps:
            rel = [(e - true) / true for e in est[p]]
            out.append({
                "p": p, "registers": 1 << p, "size_bytes": 1 << p,
                "size_bytes_6bit": math.ceil((1 << p) * 6 / 8),
                "estimates": est[p],
                "mean_abs_rel_err": statistics.fmean(abs(r) for r in rel),
                "rmse_rel": math.sqrt(statistics.fmean(r * r for r in rel)),
                "theory_std_err": 1.04 / math.sqrt(1 << p),
            })
        return out

    # 단일 HLL 처리 시간 (p 별)
    timing = []
    for p in [4, 8, 12, 16]:
        _, t = timed(lambda: build_hll(p))
        timing.append({"p": p, "build_sec": t, "insert_throughput": n_true_pairs / t})
        log(f"hll timing p={p} {t:.2f}s")

    return {
        "true_distinct_pairs": n_true_pairs,
        "true_distinct_movies": n_true_movies,
        "seeds": len(seeds),
        "pairs": summarize(pair_est, n_true_pairs),
        "movies": summarize(movie_est, n_true_movies),
        "trace": trace,
        "timing": timing,
    }


# ---------------------------------------------------------------- 4. 대표 설정 vs 정확 계산
def summary(n_pairs, negatives, truth_pairs, truth_movies):
    log("summary: representative configs")
    out = {}

    # 포함 여부: set vs Bloom(1%)
    _, mem_set = traced(build_exact_pairs)
    _, t_set = timed(build_exact_pairs, repeat=3)
    design = BloomFilter.from_capacity(n_pairs, 0.01)
    bf, mem_bf = traced(lambda: build_bloom(design.m, design.k))
    _, t_bf = timed(lambda: build_bloom(design.m, design.k), repeat=3)
    fpr = sum(1 for q in negatives if q in bf) / len(negatives)
    out["membership"] = {
        "exact": {"name": "Python set", "peak_bytes": mem_set, "build_sec": t_set, "fpr": 0.0},
        "sketch": {"name": f"Bloom Filter (m={design.m:,}, k={design.k})", "size_bytes": bf.size_bytes(),
                   "peak_bytes": mem_bf, "build_sec": t_bf, "fpr": fpr},
    }

    # 빈도: Counter vs CMS(ε=0.001, δ=0.01)
    _, mem_c = traced(build_exact_movie_counts)
    _, t_c = timed(build_exact_movie_counts, repeat=3)
    proto = CountMinSketch.from_error(0.001, 0.01)
    cms, mem_cms = traced(lambda: build_cms(proto.w, proto.d))
    _, t_cms = timed(lambda: build_cms(proto.w, proto.d), repeat=3)
    errs = [cms.estimate(k) - c for k, c in truth_movies.items()]
    out["frequency"] = {
        "exact": {"name": "Counter(dict)", "peak_bytes": mem_c, "build_sec": t_c, "mean_abs_err": 0.0},
        "sketch": {"name": f"Count-Min Sketch (w={proto.w}, d={proto.d})", "size_bytes": cms.size_bytes(),
                   "peak_bytes": mem_cms, "build_sec": t_cms, "mean_abs_err": statistics.fmean(errs),
                   "mean_rel_err": statistics.fmean(e / c for e, c in zip(errs, truth_movies.values()))},
    }

    # 고유 개수: set 크기 vs HLL(p=14)
    h, mem_h = traced(lambda: build_hll(14))
    _, t_h = timed(lambda: build_hll(14), repeat=3)
    est = h.count()
    out["cardinality"] = {
        "exact": {"name": "Python set", "peak_bytes": mem_set, "build_sec": t_set, "rel_err": 0.0},
        "sketch": {"name": "HyperLogLog (p=14)", "size_bytes": h.size_bytes(), "peak_bytes": mem_h,
                   "build_sec": t_h, "estimate": est, "rel_err": (est - n_pairs) / n_pairs},
    }
    return out


def main():
    t_all = perf()
    results = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        }
    }
    results["dataset"] = dataset_stats()
    log("ground truth")
    truth_pairs = build_exact_pairs()
    truth_movies = build_exact_movie_counts()
    n_pairs = len(truth_pairs)
    results["bloom"], negatives = bloom_experiments(truth_pairs, n_pairs)
    results["cms"] = cms_experiments(truth_movies)
    results["hll"] = hll_experiments(n_pairs, len(truth_movies))
    results["summary"] = summary(n_pairs, negatives, truth_pairs, truth_movies)
    results["total_runtime_sec"] = perf() - t_all
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    log(f"saved {OUT} ({results['total_runtime_sec']:.0f}s)")


if __name__ == "__main__":
    main()
