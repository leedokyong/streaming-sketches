# 스트리밍 알고리즘 3종 구현 및 정확도·메모리 트레이드오프 분석

MovieLens 1M 평점 스트림(1,000,209건)을 한 줄씩 처리하며 다음 알고리즘을 **표준 라이브러리만으로 직접 구현**하고
정확한 계산(set / Counter)과 정확도·메모리·처리 시간을 비교한다.

| 알고리즘 | 파일 | 질문 |
|---|---|---|
| Bloom Filter | `src/bloom_filter.py` | (사용자, 영화) 쌍이 이미 있었나? |
| Count-Min Sketch (+ Conservative Update) | `src/count_min_sketch.py` | 영화별 평점 수는? |
| HyperLogLog | `src/hyperloglog.py` | 고유 (사용자, 영화) 쌍 / 영화 수는? |

## 실행

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
mkdir -p data && curl -L -o data/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip data/ml-1m.zip -d data
python -m tests.test_sketches      # 정확성 테스트
python experiments/run_all.py      # 전체 실험 (~3분) → results/results.json
python experiments/plots.py        # 그래프 → figures/
```

## 구조

```
src/            알고리즘 구현 (stream, hashing, bloom_filter, count_min_sketch, hyperloglog)
experiments/    run_all.py (실험·Ground Truth·측정), plots.py (그래프)
tests/          정확성 테스트
results/        results.json, run_log.txt (실험 원자료)
figures/        그래프 PNG
report/         보고서 HTML / PDF
```
