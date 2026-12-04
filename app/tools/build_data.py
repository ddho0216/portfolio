"""논문(과제 10)의 추출본 CSV에서 앱이 쓰는 집계표(data.js)를 만든다.

- 경보 규칙은 논문과 같다: Flow Packets/s >= T 이면 경보.
- 임계값 격자는 논문의 np.logspace(-2, 7, 1801)에서 5칸마다 하나씩 뽑은 361개(10배마다 40칸).
  그래서 1, 10, 100, 1,000 … 1,000,000 pps가 그대로 들어 있다.
- 시나리오 2개: all(주 분석), no_tiny(Flow Duration 2마이크로초 이하 제외, 민감도 분석).
- 출력에는 라벨별 비율만 있다. IP·시각·개별 흐름 값은 없다.

사용: python3 build_data.py --csv <cicddos2019_subset.csv> --results <논문 results 폴더> --out ../data.js
"""
import argparse, csv, json
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

df = pd.read_csv(a.csv)
df.columns = [c.strip() for c in df.columns]
assert len(df) == 431371, len(df)
grid = np.logspace(-2, 7, 1801)[::5]
assert len(grid) == 361

def rate(sorted_arr, t):
    return 1.0 - np.searchsorted(sorted_arr, t, side="left") / len(sorted_arr)

out = {"grid": [float("%.6g" % g) for g in grid], "scenarios": {}}
for tag, sub in (("all", df), ("no_tiny", df[df["Flow Duration"] > 2])):
    groups = {k: np.sort(v["Flow Packets/s"].to_numpy()) for k, v in sub.groupby("Label")}
    labels = sorted(k for k in groups if k != "BENIGN" and k.lower() != "benign")
    ben = [k for k in groups if k.lower() == "benign"][0]
    sc = {"benign_n": int(len(groups[ben])),
          "benign_median": float("%.4g" % np.median(groups[ben])),
          "fpr": [round(float(rate(groups[ben], t)) * 10000) for t in grid],
          "types": {}}
    need = {}
    with open(f"{a.results}/06_threshold_needed_per_label_{'all' if tag == 'all' else 'no_tiny_duration'}.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            need[r["label"]] = (float(r["threshold_for_95pct_recall_pps"]), float(r["benign_false_positive_rate_at_that_threshold"]))
    for l in labels:
        arr = groups[l]
        sc["types"][l] = {"n": int(len(arr)),
                          "median": float("%.4g" % np.median(arr)),
                          "need_t": float("%.4g" % need[l][0]),
                          "need_fpr": round(need[l][1] * 10000),
                          "recall": [round(float(rate(arr, t)) * 10000) for t in grid]}
    out["scenarios"][tag] = sc

with open(a.out, "w", encoding="utf-8") as f:
    f.write("// 자동 생성 파일: tools/build_data.py. 비율은 만분율(10000 = 100%).\n")
    f.write("window.PPS_DATA = ")
    json.dump(out, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    f.write(";\n")
print("ok", a.out)
