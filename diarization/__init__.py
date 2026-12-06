# Публичный API пакета: загрузка разметки, регионы и оценка
# Остальные скрипты используют эти функции через единый импорт из diarization.
from .rttm import load_rttm, load_uem
from .regions import get_regions
from .scoring import map_hypothesis, score_meeting

# Что экспортируется при `from diarization import *`
# Этот список определяет экспортируемые имена, а не порядок выполнения этапов.
__all__ = ["load_rttm", "load_uem", "get_regions", "map_hypothesis", "score_meeting"]
