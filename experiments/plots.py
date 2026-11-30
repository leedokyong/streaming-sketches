"""results/results.json → figures/*.png   (python experiments/plots.py)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# 한글 폰트 (macOS: AppleGothic, 없으면 기본 폰트)
for name in ["AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"   # 범주 색 1~3 (고정 순서)
GRAY = "#8a8985"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "axes.unicode_minus": False,
    "figure.dpi": 100, "savefig.dpi": 200,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
})


def _plain(v, _):
    return f"{v:,.6g}"


def save(fig, name):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for ax in fig.axes:  # 로그 축 눈금을 일반 숫자로 (한글 폰트에 수학 기호 '−' 가 없어 깨짐 방지)
        if ax.get_yscale() == "log":
            ax.yaxis.set_major_formatter(FuncFormatter(_plain))
            ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def line(ax, x, y, color, label, **kw):
    ax.plot(x, y, color=color, label=label, marker="o", markeredgecolor="white", markeredgewidth=1.2, **kw)


# ---------------- Bloom Filter
b = R["bloom"]
sb = b["sweep_bits"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = [r["bits_per_element"] for r in sb]
line(ax, x, [max(r["fpr"], 1e-6) for r in sb], C1, "측정 FPR")
ax.plot(x, [r["fpr_theory"] for r in sb], color=GRAY, ls="--", lw=1.5, label="이론 FPR  (1-e^{-kn/m})^k")
ax.set_yscale("log")
ax.set_xlabel("원소당 비트 수  m/n   (k = 최적값 round(m/n·ln2))")
ax.set_ylabel("False Positive Rate (로그)")
ax.set_title("Bloom Filter: 비트 배열 크기에 따른 FPR")
for r in sb:
    if r["bits_per_element"] in (2, 8, 16):
        ax.annotate(f"{r['size_bytes']/1024/1024:.2f} MB", (r["bits_per_element"], max(r["fpr"], 1e-6)),
                    textcoords="offset points", xytext=(6, 6), fontsize=8, color=INK2)
ax.legend()
save(fig, "bloom_bits.png")

sk = b["sweep_k"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
ks = [r["k"] for r in sk]
line(a1, ks, [r["fpr"] for r in sk], C1, "측정 FPR")
a1.plot(ks, [r["fpr_theory"] for r in sk], color=GRAY, ls="--", lw=1.5, label="이론 FPR")
best = min(sk, key=lambda r: r["fpr"])
a1.annotate(f"최소 k={best['k']}\nFPR={best['fpr']*100:.2f}%", (best["k"], best["fpr"]),
            textcoords="offset points", xytext=(0, 18), ha="center", fontsize=8, color=INK)
a1.set_xlabel("해시 함수 개수 k  (m/n = 8 고정)")
a1.set_ylabel("False Positive Rate")
a1.set_title("k 증가 → FPR 은 U자 곡선")
a1.legend()
line(a2, ks, [r["insert_throughput"] / 1000 for r in sk], C2, "삽입 처리량")
a2.set_xlabel("해시 함수 개수 k")
a2.set_ylabel("삽입 처리량 (천 건/초)")
a2.set_title("k 증가 → 처리 속도 감소")
a2.set_ylim(bottom=0)
save(fig, "bloom_k.png")

ov = b["overload"]["points"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
lf = [p["load_factor"] for p in ov]
line(ax, lf, [p["fpr"] * 100 for p in ov], C1, "측정 FPR")
ax.plot(lf, [p["fpr_theory"] * 100 for p in ov], color=GRAY, ls="--", lw=1.5, label="이론 FPR")
ax.axvline(1, color=INK2, lw=1, ls=":")
ax.text(1.05, ax.get_ylim()[1] * 0.85, "설계 용량", fontsize=8, color=INK2)
ax.set_xlabel("적재율 (삽입 원소 수 / 설계 용량)")
ax.set_ylabel("FPR (%)")
ax.set_title(f"Bloom Filter 과적재: 1% 목표로 설계 (용량 {b['overload']['design_capacity']:,}, k={b['overload']['k']})")
ax.legend()
save(fig, "bloom_overload.png")

# ---------------- Count-Min Sketch
c = R["cms"]
sw = c["sweep_width"]
std = [r for r in sw if not r["conservative"]]
cu = [r for r in sw if r["conservative"]]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
w = [r["width"] for r in std]
line(ax, w, [r["mean_abs_err"] for r in std], C1, "표준 CMS 평균 절대오차")
line(ax, w, [r["mean_abs_err"] for r in cu], C2, "Conservative Update 평균 절대오차")
ax.plot(w, [r["bound_eps_N"] for r in std], color=GRAY, ls="--", lw=1.5, label="이론 상한 εN = (e/w)·N")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("width w  (depth d = 4)")
ax.set_ylabel("오차 (건수, 로그)")
ax.set_title("Count-Min Sketch: width 에 따른 영화별 빈도 오차")
ax.legend(fontsize=8)
save(fig, "cms_width.png")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
line(ax, w, [r["top100_rel_err"] * 100 for r in std], C1, "상위 100개 인기 영화")
line(ax, w, [r["tail_rel_err"] * 100 for r in std], C2, "하위 50% 비인기 영화")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("width w  (depth d = 4, 표준 CMS)")
ax.set_ylabel("평균 상대오차 (%, 로그)")
ax.set_title("같은 sketch 라도 빈도가 낮은 항목일수록 상대오차가 크다")
ax.legend()
save(fig, "cms_heavy_tail.png")

sd = c["sweep_depth"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
ds = [r["depth"] for r in sd]
line(a1, ds, [r["mean_abs_err"] for r in sd], C1, "평균 절대오차")
a1.set_xlabel("depth d  (w = 256 고정)")
a1.set_ylabel("평균 절대오차 (건)")
a1.set_title("depth 증가: 오차 감소 폭은 점점 작아짐")
a1.set_ylim(bottom=0)
line(a2, ds, [r["insert_throughput"] / 1000 for r in sd], C2, "삽입 처리량")
a2.set_xlabel("depth d")
a2.set_ylabel("삽입 처리량 (천 건/초)")
a2.set_title("depth 증가: 처리 속도 감소")
a2.set_ylim(bottom=0)
save(fig, "cms_depth.png")

eq = c["equal_memory"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
labels = [f"{r['width']}×{r['depth']}" for r in eq]
vals = [r["mean_abs_err"] for r in eq]
bars = ax.bar(labels, vals, color=C1, width=0.55, edgecolor="white", linewidth=2)
for bar_, v in zip(bars, vals):
    ax.text(bar_.get_x() + bar_.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xlabel("width × depth  (총 카운터 4,096개 = 16 KB 로 동일)")
ax.set_ylabel("평균 절대오차 (건)")
ax.set_title("같은 메모리에서 모양(w, d)에 따른 오차")
ax.grid(axis="x", visible=False)
save(fig, "cms_equal_memory.png")

# ---------------- HyperLogLog
h = R["hll"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ps = [r["p"] for r in h["pairs"]]
line(ax, ps, [r["mean_abs_rel_err"] * 100 for r in h["pairs"]], C1,
     f"(사용자,영화) 쌍  실제 {h['true_distinct_pairs']:,}")
line(ax, ps, [r["mean_abs_rel_err"] * 100 for r in h["movies"]], C2,
     f"영화 ID  실제 {h['true_distinct_movies']:,}")
ax.plot(ps, [r["theory_std_err"] * 100 for r in h["pairs"]], color=GRAY, ls="--", lw=1.5, label="이론 표준오차 1.04/√m")
ax.set_yscale("log")
ax.set_xticks(ps)
ax.set_xticklabels([f"p={p}\n{(1 << p) / 1024:g} KB" if (1 << p) >= 1024 else f"p={p}\n{1 << p} B" for p in ps], fontsize=8)
ax.set_xlabel("precision p  (레지스터 m = 2^p 개, 1바이트/레지스터)")
ax.set_ylabel(f"평균 |상대오차| (%, seed {h['seeds']}회 평균)")
ax.set_title("HyperLogLog: 레지스터 수에 따른 고유 개수 추정 오차")
ax.legend(fontsize=8)
save(fig, "hll_precision.png")

tr = h["trace"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
xs = [t["records"] / 1000 for t in tr]
for p, col in zip([8, 12, 16], [C1, C2, C3]):
    ax.plot(xs, [(t[f"p{p}"] - t["true_pairs"]) / t["true_pairs"] * 100 for t in tr], color=col, label=f"p={p}")
ax.axhline(0, color=INK2, lw=1)
ax.set_xlabel("처리한 레코드 수 (천 건)")
ax.set_ylabel("상대오차 (%)")
ax.set_title("스트림 진행에 따른 HLL 추정 상대오차 (seed 0)")
ax.legend(ncol=3)
save(fig, "hll_trace.png")

# ---------------- 요약: 정확 계산 vs 스트리밍
s = R["summary"]
tasks = [("포함 여부\n(쌍 100만)", "membership"), ("빈도\n(영화 3,706)", "frequency"), ("고유 개수\n(쌍 100만)", "cardinality")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
xi = range(len(tasks))
bw = 0.36
ex = [s[k]["exact"]["peak_bytes"] / 1024 for _, k in tasks]
sk_ = [s[k]["sketch"]["peak_bytes"] / 1024 for _, k in tasks]
b1 = a1.bar([i - bw / 2 for i in xi], ex, bw, color=GRAY, label="정확 계산 (set / dict)", edgecolor="white", linewidth=2)
b2 = a1.bar([i + bw / 2 for i in xi], sk_, bw, color=C1, label="스트리밍 알고리즘", edgecolor="white", linewidth=2)
for bars_ in (b1, b2):
    for bar_ in bars_:
        v = bar_.get_height()
        a1.text(bar_.get_x() + bar_.get_width() / 2, v, f"{v/1024:.1f}MB" if v >= 1024 else f"{v:.0f}KB",
                ha="center", va="bottom", fontsize=7, color=INK)
a1.set_yscale("log")
a1.set_xticks(list(xi))
a1.set_xticklabels([t for t, _ in tasks], fontsize=8)
a1.set_ylabel("최대 메모리 (KB, 로그, tracemalloc)")
a1.set_title("메모리 사용량")
a1.set_ylim(top=max(ex) * 6)
a1.grid(axis="x", visible=False)
ex_t = [s[k]["exact"]["build_sec"] for _, k in tasks]
sk_t = [s[k]["sketch"]["build_sec"] for _, k in tasks]
c1 = a2.bar([i - bw / 2 for i in xi], ex_t, bw, color=GRAY, label="정확 계산", edgecolor="white", linewidth=2)
c2 = a2.bar([i + bw / 2 for i in xi], sk_t, bw, color=C1, label="스트리밍 알고리즘", edgecolor="white", linewidth=2)
for bars_ in (c1, c2):
    for bar_ in bars_:
        v = bar_.get_height()
        a2.text(bar_.get_x() + bar_.get_width() / 2, v, f"{v:.2f}s", ha="center", va="bottom", fontsize=7, color=INK)
a2.axhline(R["dataset"]["read_baseline_sec"], color=INK2, lw=1, ls=":")
a2.text(-0.45, R["dataset"]["read_baseline_sec"], "읽기+파싱만", fontsize=7, color=INK2, va="bottom", ha="left")
a2.set_xticks(list(xi))
a2.set_xticklabels([t for t, _ in tasks], fontsize=8)
a2.set_ylabel("100만 건 처리 시간 (초)")
a2.set_title("처리 시간")
a2.set_ylim(top=max(sk_t) * 1.18)
fig.legend(handles=[b1, b2], labels=["정확 계산 (Python set / dict)", "스트리밍 알고리즘 (직접 구현)"], loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.06))
a2.grid(axis="x", visible=False)
save(fig, "summary.png")
