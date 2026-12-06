# RTTM хранит начало и длительность реплики, UEM — начало и конец окна оценки.
# Все времена ниже измеряются в секундах.
from collections import defaultdict

from pyannote.core import Annotation, Segment, Timeline


# Читает RTTM-файл: для каждой встречи — разметка «кто когда говорил».
def load_rttm(path):
    """RTTM -> {meeting_id: Annotation}."""
    anns = defaultdict(Annotation)  # новая встреча -> пустая разметка
    with open(path) as f:
        for line in f:
            # Позиции RTTM: 0 — тип строки, 1 — ID записи, 3 — начало, 4 — длительность, 7 — спикер.
            p = line.split()
            if p and p[0] == "SPEAKER":  # берём только строки со спикерами
                start, dur = float(p[3]), float(p[4])  # начало и длительность
                # Annotation связывает временной сегмент с меткой спикера; имена пока не согласованы с эталоном.
                anns[p[1]][Segment(start, start + dur)] = p[7]  # p[1] — встреча, p[7] — спикер
    # Возвращаем обычный словарь: обращение к отсутствующей встрече не создаст пустой эталон.
    return dict(anns)


# Читает UEM-файл: для каждой встречи — участки времени, которые оцениваются.
def load_uem(path):
    """UEM -> {meeting_id: Timeline}."""
    # UEM задаёт допустимое время оценки, а не интервалы речи; внутри может быть и тишина.
    segs = defaultdict(list)
    with open(path) as f:
        for line in f:
            uri, _, s, e = line.split()  # встреча, канал, начало, конец
            segs[uri].append(Segment(float(s), float(e)))
    # склеиваем пересекающиеся участки в одну шкалу времени
    return {uri: Timeline(v).support() for uri, v in segs.items()}
