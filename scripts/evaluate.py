"""python scripts/evaluate.py [ROOT]  — считает per_meeting/summary/bootstrap по test."""
import os, sys
import pandas as pd

# Корень можно передать аргументом; иначе вычисляем его относительно этого файла.
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Обеспечиваем импорт локального пакета при запуске python scripts/evaluate.py.
sys.path.insert(0, ROOT)
from diarization.evaluate import *  # noqa

# Финальные метрики считаются на test; подбор параметров проводится отдельно на dev.
test = read_split(f"{ROOT}/data/splits/test.txt")
refs, uems = load_refs(ROOT)

# Собираем таблицы только систем с полным набором ответов.
frames = []
for system in ["pyannote", "vbx"]:
    # Сравниваем системы на полном одинаковом test: неполный набор RTTM пропускаем целиком.
    missing = [m for m in test if not os.path.exists(f"{ROOT}/outputs/{system}/{m}.rttm")]
    if missing:
        print(f"[skip] {system}: нет RTTM для {len(missing)} из {len(test)} митингов")
        continue
    frames.append(run_scoring(ROOT, system, test, refs, uems))

# Сохраняем детализацию по встречам и регионам, затем pooled-итоги в процентах.
per = add_der(pd.concat(frames, ignore_index=True))
# index=False не добавляет в CSV технический индекс pandas.
per.to_csv(f"{ROOT}/results/per_meeting.csv", index=False)
# Сводка суммирует секунды перед расчётом процентов, поэтому встречи взвешены по total.
summ = summarize(per)
summ.to_csv(f"{ROOT}/results/summary.csv", index=False)
print(summ.round(2).to_string(index=False))

# Парный бутстрап возможен, когда в таблице представлены обе сравниваемые системы.
if per.system.nunique() == 2:
    # Интервал считаем отдельно для overlap, single и всей встречи; единица разности — процентный пункт.
    boot = pd.DataFrame([bootstrap_diff(per, r) for r in ["overlap", "single", "all"]])
    boot.to_csv(f"{ROOT}/results/bootstrap.csv", index=False)
    print(boot.round(2).to_string(index=False))
else:
    print("[skip] bootstrap: нужны обе системы (VBx ещё не готов)")
