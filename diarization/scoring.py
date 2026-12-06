"""Diarization scoring per region.

Rules: collar = 0, skip_overlap = False, one speaker mapping per meeting.
"""
# Оценка диаризации по регионам.
# Правила: без допуска на границах (collar = 0), перекрытия речи учитываются,
# одно сопоставление спикеров на всю встречу.

from pyannote.metrics.diarization import DiarizationErrorRate
from pyannote.metrics.identification import IdentificationErrorRate

from .regions import get_regions


# Переименовывает спикеров гипотезы по эталону (ref),
# используя одно оптимальное сопоставление на всю встречу в пределах uem.
def map_hypothesis(ref, hyp, uem):
    """Rename hypothesis speakers using one optimal mapping for the whole meeting."""
    # венгерский алгоритм: hyp-спикер -> ref-спикер с максимальным пересечением
    # Метки системы произвольны: SPEAKER_00 и имя из эталона могут обозначать один голос.
    # Сопоставление по всей встрече не даёт заново выбирать удобные имена для каждого региона.
    mapping = DiarizationErrorRate(collar=0.0, skip_overlap=False).optimal_mapping(
        ref, hyp, uem=uem
    )
    # лишним hyp-спикерам даём уникальные имена, чтобы не совпали с ref
    for label in hyp.labels():
        # setdefault сохраняет найденную пару и добавляет имя только для спикера без пары.
        mapping.setdefault(label, f"_unmapped_{label}")
    # Получаем разметку с согласованными именами; исходный hyp сохраняет свои метки.
    return hyp.rename_labels(mapping=mapping)


# Считает секунды пропусков (missed), ложных срабатываний (false alarm),
# путаницы спикеров (confusion) и общую длительность речи (total) по каждому региону.
def score_meeting(ref, hyp, uem):
    """Seconds of missed / false alarm / confusion / total for each region."""
    mapped = map_hypothesis(ref, hyp, uem)  # маппинг один раз на всю встречу
    # IER не ищет маппинг заново, а сравнивает метки как есть
    # Пример: из двух одновременно говорящих верно найден один → секунда пропуска.
    # На секунде перекрытия двух голосов total увеличивается на две спикер-секунды.
    metric = IdentificationErrorRate(collar=0.0, skip_overlap=False)
    # Результат: scores[регион][компонента] → число спикер-секунд ошибки или эталона.
    scores = {}
    for name, region in get_regions(ref, uem).items():
        d = metric(ref, mapped, uem=region, detailed=True)  # оценка только внутри региона
        # Приводим длинные названия библиотеки к единым коротким ключам проекта.
        scores[name] = {
            "missed": d["missed detection"],
            "false_alarm": d["false alarm"],
            "confusion": d["confusion"],
            "total": d["total"],  # длительность эталонной речи (с учётом числа спикеров)
        }
    return scores
