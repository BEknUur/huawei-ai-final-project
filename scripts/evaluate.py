"""python scripts/evaluate.py [ROOT]  — считает per_meeting/summary/bootstrap по test."""
import os, sys
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from diarization.evaluate import *  # noqa

test = read_split(f"{ROOT}/data/splits/test.txt")
refs, uems = load_refs(ROOT)

frames = []
for system in ["pyannote", "vbx"]:
    missing = [m for m in test if not os.path.exists(f"{ROOT}/outputs/{system}/{m}.rttm")]
    if missing:
        print(f"[skip] {system}: нет RTTM для {len(missing)} из {len(test)} митингов")
        continue
    frames.append(run_scoring(ROOT, system, test, refs, uems))

per = add_der(pd.concat(frames, ignore_index=True))
per.to_csv(f"{ROOT}/results/per_meeting.csv", index=False)
summ = summarize(per)
summ.to_csv(f"{ROOT}/results/summary.csv", index=False)
print(summ.round(2).to_string(index=False))

if per.system.nunique() == 2:
    boot = pd.DataFrame([bootstrap_diff(per, r) for r in ["overlap", "single", "all"]])
    boot.to_csv(f"{ROOT}/results/bootstrap.csv", index=False)
    print(boot.round(2).to_string(index=False))
else:
    print("[skip] bootstrap: нужны обе системы (VBx ещё не готов)")
