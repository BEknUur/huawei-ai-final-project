"""Тесты корректности оценки. Запуск: python -m pytest tests  (или python tests/test_scoring.py)"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
from diarization import load_rttm, load_uem, get_regions, score_meeting, map_hypothesis
from diarization.evaluate import _all_region

# Одна реальная встреча служит фиксированным примером для проверок оценки.
MID = "EN2002a"
ref = load_rttm(f"{ROOT}/data/ref_rttm/{MID}.rttm")[MID]
uem = load_uem(f"{ROOT}/data/uem/{MID}.uem")[MID]


# Выделяем только ошибки: total — знаменатель метрики, а не ошибка.
def errs(d):
    return d["missed"], d["false_alarm"], d["confusion"]


# Эталон против самого себя должен давать нулевые ошибки во всех регионах.
def test_ref_vs_self_zero():
    s = score_meeting(ref, ref, uem)
    for name, d in s.items():
        assert errs(d) == (0, 0, 0) or max(map(abs, errs(d))) < 1e-6, name
    assert _all_region(ref, ref, uem)["confusion"] < 1e-6


# Проверяем, что произвольное переименование спикеров не ухудшает DER.
def test_renamed_ref_zero():  # другие имена спикеров -> маппинг даёт 0
    hyp = ref.rename_labels(mapping={l: f"X_{l}" for l in ref.labels()})
    assert max(map(abs, errs(_all_region(ref, hyp, uem)))) < 1e-6


# Удалённый голос должен давать пропуски, не создавая путаницы или ложной речи.
def test_removed_speaker_only_missed():
    # Удаляем самого разговорчивого спикера, чтобы получить заметный объём пропусков.
    spk = max(ref.labels(), key=lambda l: ref.label_duration(l))
    hyp = ref.subset([l for l in ref.labels() if l != spk])
    d = _all_region(ref, hyp, uem)
    assert d["missed"] > 0 and d["false_alarm"] < 1e-6 and d["confusion"] < 1e-6
    assert abs(d["missed"] - ref.label_duration(spk)) < 1.0  # UEM может срезать края


# Single, overlap и nonspeech должны покрывать весь UEM без двойного счёта.
def test_regions_sum_to_uem():
    r = get_regions(ref, uem)
    tot = sum(t.duration() for t in r.values())
    assert abs(tot - uem.duration()) < 1e-6


# Сверяем нашу формулу с независимым вызовом библиотечной метрики DER.
def test_all_matches_library_der():
    hyp = load_rttm(f"{ROOT}/outputs/pyannote/{MID}.rttm")[MID]
    d = _all_region(ref, hyp, uem)
    # Здесь DER — доля; сравниваем с библиотекой при тех же collar, overlap и UEM.
    mine = (d["missed"] + d["false_alarm"] + d["confusion"]) / d["total"]
    lib = DiarizationErrorRate(collar=0.0, skip_overlap=False)(ref, hyp, uem=uem)
    assert abs(mine - lib) < 1e-6, (mine, lib)


# Разбиение по регионам должно сохранять каждую компоненту общей ошибки.
def test_region_components_sum_to_all():
    """single + overlap + nonspeech = all по каждому компоненту."""
    hyp = load_rttm(f"{ROOT}/outputs/pyannote/{MID}.rttm")[MID]
    s = score_meeting(ref, hyp, uem)
    a = _all_region(ref, hyp, uem)
    for k in ["missed", "false_alarm", "confusion", "total"]:
        # Складываем секунды, а не проценты: у регионов разные знаменатели.
        parts = sum(s[r][k] for r in ["single", "overlap", "nonspeech"])
        assert abs(parts - a[k]) < 1e-3, (k, parts, a[k])


# При прямом запуске выполняем те же test_* функции без pytest.
if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
