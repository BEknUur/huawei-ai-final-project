"""Прогон оценки по test: per_meeting.csv, summary.csv, bootstrap.csv."""
import numpy as np
import pandas as pd

from .regions import get_regions  # noqa: F401  (для удобства импорта)
from .rttm import load_rttm, load_uem
from .scoring import score_meeting

# Поток данных: RTTM/UEM → секунды ошибок → DER → сводная таблица и бутстрап.
# all — весь UEM, остальные три региона образуют его разбиение.
REGIONS = ["single", "overlap", "nonspeech", "all"]
# Фиксированное зерно делает повторный бутстрап с теми же данными воспроизводимым.
SEED = 42


# Список идентификаторов встреч определяет выборку; пустые строки игнорируются.
def read_split(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def load_refs(root):
    """Все референсные RTTM и UEM из data/."""
    # Ключ словаря — ID встречи, значение — разметка спикеров или оцениваемая шкала времени.
    refs, uems = {}, {}
    import glob, os
    # Каждый файл может содержать несколько встреч; update объединяет их в общий словарь.
    for p in glob.glob(f"{root}/data/ref_rttm/*.rttm"):
        refs.update(load_rttm(p))
    for p in glob.glob(f"{root}/data/uem/*.uem"):
        uems.update(load_uem(p))
    return refs, uems


def run_scoring(root, system, meetings, refs, uems):
    """Строки long-формата: system, meeting, region, секунды ошибок."""
    # Long-формат: одна строка на сочетание системы, встречи и региона.
    rows = []
    for mid in meetings:
        hyp = load_rttm(f"{root}/outputs/{system}/{mid}.rttm")
        # Проверка ID защищает от сравнения эталона одной встречи с ответом другой.
        assert list(hyp) == [mid], f"uri в {system}/{mid}.rttm = {list(hyp)}"
        s = score_meeting(refs[mid], hyp[mid], uems[mid])
        # Для all оцениваем весь UEM, включая ложную речь системы на эталонной тишине.
        s["all"] = _all_region(refs[mid], hyp[mid], uems[mid])
        for region in REGIONS:
            d = s[region]
            # Суффикс _s означает секунды; метрики остаются неокруглёнными до сохранения итогов.
            rows.append({"system": system, "meeting": mid, "region": region,
                         "total_s": d["total"], "missed_s": d["missed"],
                         "fa_s": d["false_alarm"], "conf_s": d["confusion"]})
    return pd.DataFrame(rows)


# Сначала согласуем имена спикеров, затем считаем ошибки без нового сопоставления.
def _all_region(ref, hyp, uem):
    from pyannote.metrics.identification import IdentificationErrorRate
    from .scoring import map_hypothesis
    mapped = map_hypothesis(ref, hyp, uem)
    d = IdentificationErrorRate(collar=0.0, skip_overlap=False)(
        ref, mapped, uem=uem, detailed=True)
    return {"missed": d["missed detection"], "false_alarm": d["false alarm"],
            "confusion": d["confusion"], "total": d["total"]}


# DER = (пропуск + ложная тревога + путаница) / эталонные спикер-секунды.
# Здесь DER — доля (0.25 = 25%); у nonspeech знаменатель нулевой, поэтому NaN.
def add_der(df):
    # Копия защищает входную таблицу от изменения при добавлении столбца der.
    df = df.copy()
    # Пропуск — недостающий голос; FA — лишний; confusion — голос приписан другому спикеру.
    err = df.missed_s + df.fa_s + df.conf_s
    df["der"] = np.where(df.total_s > 0, err / df.total_s.where(df.total_s > 0), np.nan)
    return df


def summarize(per_meeting):
    """Pooled (суммы секунд по всем митингам) -> проценты от total."""
    # Сначала суммируем секунды: длинные встречи вносят больший вклад.
    # Это pooled DER, а не среднее арифметическое DER отдельных встреч.
    g = per_meeting.groupby(["system", "region"], sort=False)[
        ["total_s", "missed_s", "fa_s", "conf_s"]].sum().reset_index()
    # При нулевом total процент не определён: сохраняем NaN вместо искусственного нуля.
    ok = g.total_s > 0
    # Каждую компоненту ошибки переводим из секунд в проценты от эталонной речи региона.
    for c, n in [("missed_s", "missed_pct"), ("fa_s", "fa_pct"), ("conf_s", "conf_pct")]:
        g[n] = np.where(ok, 100 * g[c] / g.total_s.where(ok), np.nan)
    g["der_pct"] = g.missed_pct + g.fa_pct + g.conf_pct
    return g


def bootstrap_diff(per_meeting, region="overlap", a="vbx", b="pyannote",
                   n_iter=1000, seed=SEED):
    """Бутстрап по митингам: pooled DER(a) - DER(b) в регионе; 95% CI."""
    # Для доверительного интервала берём один регион, сохраняя отдельные строки обеих систем.
    d = per_meeting[per_meeting.region == region].copy()
    d["err"] = d.missed_s + d.fa_s + d.conf_s
    # В строке — встреча, в столбцах — системы: пары сохраняются при пересэмплировании.
    piv_e = d.pivot(index="meeting", columns="system", values="err")
    piv_t = d.pivot(index="meeting", columns="system", values="total_s")
    meetings = piv_e.index.to_numpy()
    # Локальный генератор случайных чисел не меняет глобальное состояние NumPy.
    rng = np.random.default_rng(seed)

    # Повторно выбранная встреча учитывается несколько раз в числителе и знаменателе.
    # Разность выражаем в процентных пунктах: положительная означает, что a хуже b.
    def diff(idx):
        der = lambda s: piv_e.loc[idx, s].sum() / piv_t.loc[idx, s].sum()
        return 100 * (der(a) - der(b))

    # Точечная оценка использует исходный набор встреч, без случайного пересэмплирования.
    point = diff(meetings)
    # Выбираем встречи с возвращением; одинаковый набор ID используется для обеих систем.
    boots = np.array([diff(rng.choice(meetings, len(meetings), replace=True))
                      for _ in range(n_iter)])
    # Центральные 95% бутстрап-разностей дают интервал; отсутствие нуля — критерий significant.
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"region": region, "diff": f"{a} - {b}", "n_meetings": len(meetings),
            "n_iter": n_iter, "seed": seed, "diff_pp": point,
            "ci95_low": lo, "ci95_high": hi, "significant": bool(lo > 0 or hi < 0)}
