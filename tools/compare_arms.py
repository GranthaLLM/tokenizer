"""Judge the vocabulary expansion arms against a pass criterion fixed before any run.

usage: python tools/compare_arms.py [results/expand]
All numbers are final bits per byte after the same number of training tokens; lower is better.
  1. English unharmed: the expanded arm is at most 0.01 above the untrained base on English. An arm failing this is out,
     because appended output rows compete with English tokens even though English rows do not change.
  2. Expansion passes: a surviving arm is no worse on held-out DCS than native, which trains the whole embedding matrix.
  3. Distillation is adopted over the mean only if it beats it on DCS by at least 0.01; otherwise the cheaper mean stays.
Do not change these thresholds after seeing results.
"""
import json
import sys
from pathlib import Path

ENGLISH_SLACK = 0.01
DISTILL_MARGIN = 0.01


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/expand")
    runs = {arm: json.loads((root / f"{arm}.json").read_text()) for arm in ("native", "mean", "distill")}
    for key in ("base", "tokens", "lr"):
        if len({r["settings"][key] for r in runs.values()}) > 1:
            raise SystemExit(f"arms differ in {key}, not comparable")
    if not runs["native"]["settings"]["tokens"]:
        raise SystemExit("untrained runs are smoke tests, not a comparison")

    base_english = runs["native"]["curve"][0]["english_bpb"]
    final = {arm: r["curve"][-1] for arm, r in runs.items()}
    for arm, point in final.items():
        print(f"{arm:8} dcs {point['dcs_bpb']:.4f}  english {point['english_bpb']:.4f}  bytes seen {point['bytes_seen']}")

    unharmed = [arm for arm in ("mean", "distill") if final[arm]["english_bpb"] <= base_english + ENGLISH_SLACK]
    passing = [arm for arm in unharmed if final[arm]["dcs_bpb"] <= final["native"]["dcs_bpb"]]
    distill_wins = final["distill"]["dcs_bpb"] <= final["mean"]["dcs_bpb"] - DISTILL_MARGIN
    print("English unharmed:", ", ".join(unharmed) or "none")
    print("expansion passes:", ", ".join(passing) or "no")
    print("initialisation:", "distill" if distill_wins else "mean")


if __name__ == "__main__":
    main()
