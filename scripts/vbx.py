"""VBx с oracle VAD: lab-файлы, x-vectors, тюнинг на dev, прогон на test.

Требует клон https://github.com/BUTSpeechFIT/VBx в ./VBx и распакованную модель
(cat raw_81.pth.zip.part* > raw_81.pth.zip && unzip raw_81.pth.zip).

Запуск из корня репозитория:
  python scripts/vbx.py lab      # data/lab/{mid}.lab из референсных RTTM
  python scripts/vbx.py xvec     # x-vectors (predict.py) для dev и test, один раз
  python scripts/vbx.py tune     # перебор Fa, Fb, loopP на dev -> results/tuning_vbx.csv
  python scripts/vbx.py test     # лучшая комбинация на test -> outputs/vbx/, runtime_vbx.csv
"""
import csv
import itertools
import subprocess
import sys
import time
from pathlib import Path

# Пути привязаны к файлу скрипта, поэтому запуск не зависит от текущего каталога.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from diarization import load_rttm, load_uem, score_meeting  # noqa: E402

VBX = ROOT / "VBx" / "VBx"
MODEL = VBX / "models" / "ResNet101_16kHz"
EXP = ROOT / "exp" / "vbx"  # промежуточные файлы (wav-симлинки, ark, seg), не в git
DATA = ROOT / "data"

# аргументы как в run_example.sh
THRESHOLD, LDA_DIM = -0.015, 128
# Fa масштабирует статистики наблюдений, Fb регулирует модели спикеров.
# loopP задаёт вероятность удержания состояния HMM; сетка содержит 27 комбинаций.
GRID = {"Fa": [0.1, 0.3, 0.5], "Fb": [5, 17, 30], "loopP": [0.4, 0.9, 0.99]}


# dev используется для настройки, test — для оценки с уже выбранными параметрами.
def split(name):
    return (DATA / "splits" / f"{name}.txt").read_text().split()


# Эталон отвечает на вопрос «кто когда говорил», UEM ограничивает время оценки.
def ref_of(mid):
    return load_rttm(DATA / "ref_rttm" / f"{mid}.rttm")[mid]


def uem_of(mid):
    return load_uem(DATA / "uem" / f"{mid}.uem")[mid]


def write_lab(ref, path):
    """Oracle VAD: объединённая речь всех спикеров, строки `start end sp` в секундах."""
    # Oracle VAD берётся из эталона: границы речи известны заранее.
    # Объединение убирает имена и перекрытия спикеров; VBx получает только интервалы речи.
    speech = ref.get_timeline().support()
    with open(path, "w") as f:
        for seg in speech:
            f.write(f"{seg.start:.3f} {seg.end:.3f} sp\n")


# LAB нужен predict.py, чтобы извлекать признаки только внутри речевых интервалов.
def make_labs():
    (DATA / "lab").mkdir(exist_ok=True)
    for mid in split("dev") + split("test"):
        write_lab(ref_of(mid), DATA / "lab" / f"{mid}.lab")


def xvec_one(mid):
    """predict.py для одного митинга; wav-симлинк {mid}.wav, чтобы uri в RTTM = mid."""
    wav = EXP / "wav" / f"{mid}.wav"
    if not wav.exists():
        wav.symlink_to(DATA / "audio" / f"{mid}.Mix-Headset.wav")
    (EXP / f"{mid}.list").write_text(mid + "\n")
    t0 = time.time()
    subprocess.run([
        sys.executable, str(VBX / "predict.py"),
        "--in-file-list", str(EXP / f"{mid}.list"),
        "--in-lab-dir", str(DATA / "lab"),
        "--in-wav-dir", str(EXP / "wav"),
        "--out-ark-fn", str(EXP / f"{mid}.ark"),
        "--out-seg-fn", str(EXP / f"{mid}.seg"),
        "--weights", str(MODEL / "nnet" / "final.onnx"),
        "--backend", "onnx",
    ], check=True, cwd=VBX, stderr=subprocess.DEVNULL)
    row = {"meeting": mid, "xvec_s": round(time.time() - t0, 1)}
    print(row, flush=True)
    return row


def extract_xvectors(workers=1):
    """x-vectors для dev и test; уже готовые (есть в xvec_time.csv) пропускаются."""
    from multiprocessing import Pool
    (EXP / "wav").mkdir(parents=True, exist_ok=True)
    times = EXP / "xvec_time.csv"
    done = set()
    if times.exists():
        with open(times) as f:
            done = {r["meeting"] for r in csv.DictReader(f)}
    todo = [m for m in split("dev") + split("test") if m not in done]
    with Pool(workers) as pool:
        rows = pool.map(xvec_one, todo)
    new = not times.exists()
    with open(times, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["meeting", "xvec_s"])
        if new:
            w.writeheader()
        w.writerows(rows)


def run_vbhmm(mid, Fa, Fb, loopP, out_dir, reuse=False):
    if not (reuse and (Path(out_dir) / f"{mid}.rttm").exists()):
        _vbhmm(mid, Fa, Fb, loopP, out_dir)
    hyp = load_rttm(Path(out_dir) / f"{mid}.rttm")
    assert list(hyp) == [mid], f"uri в {mid}.rttm = {list(hyp)}"
    return hyp[mid]


# AHC даёт начальные кластеры голосов, VB-HMM уточняет их с учётом порядка во времени.
# Здесь используются готовые векторы: нейросеть повторно не запускается.
def _vbhmm(mid, Fa, Fb, loopP, out_dir):
    subprocess.run([
        sys.executable, str(VBX / "vbhmm.py"),
        "--init", "AHC+VB",
        "--out-rttm-dir", str(out_dir),
        "--xvec-ark-file", str(EXP / f"{mid}.ark"),
        "--segments-file", str(EXP / f"{mid}.seg"),
        "--xvec-transform", str(MODEL / "transform.h5"),
        "--plda-file", str(MODEL / "plda"),
        "--threshold", str(THRESHOLD),
        "--lda-dim", str(LDA_DIM),
        "--Fa", str(Fa), "--Fb", str(Fb), "--loopP", str(loopP),
    ], check=True, cwd=VBX, stdout=subprocess.DEVNULL)


def pooled(scores, region):
    """Pooled доли по списку score_meeting; region='all' = сумма трёх регионов."""
    keys = ["missed", "false_alarm", "confusion", "total"]
    regs = ["single", "overlap", "nonspeech"] if region == "all" else [region]
    # Суммируем спикер-секунды всех встреч до деления; это взвешивание по объёму речи.
    # Ложные срабатывания на тишине входят в all, хотя у тишины total равен нулю.
    s = {k: sum(sc[r][k] for sc in scores for r in regs) for k in keys}
    return {k: s[k] / s["total"] for k in keys[:3]}


def tune_one(params):
    """Одна комбинация на всех dev-митингах (готовые RTTM переиспользуются)."""
    Fa, Fb, loopP = params
    # Отдельный каталог на комбинацию исключает смешивание результатов разных настроек.
    out = EXP / "tune" / f"Fa{Fa}_Fb{Fb}_loopP{loopP}"
    scores, n_spk = [], []
    for m in split("dev"):
        hyp = run_vbhmm(m, Fa, Fb, loopP, out, reuse=True)
        scores.append(score_meeting(ref_of(m), hyp, uem_of(m)))
        n_spk.append(len(hyp.labels()))
    a, o = pooled(scores, "all"), pooled(scores, "overlap")
    row = {"Fa": Fa, "Fb": Fb, "loopP": loopP,
                     "dev_DER": round(sum(a.values()), 4),
                     "dev_missed": round(a["missed"], 4),
                     "dev_false_alarm": round(a["false_alarm"], 4),
                     "dev_confusion": round(a["confusion"], 4),
                     "dev_overlap_DER": round(sum(o.values()), 4),
                     "n_speakers": " ".join(map(str, n_spk))}
    print(row, flush=True)
    return row


def tune():
    from multiprocessing import Pool
    with Pool(4) as pool:  # x-vectors уже посчитаны, перебор только vbhmm.py
        rows = pool.map(tune_one, list(itertools.product(*GRID.values())))
    with open(ROOT / "results" / "tuning_vbx.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Критерий выбора — общий DER на dev; test на выбор параметров не влияет.
    best = min(rows, key=lambda r: r["dev_DER"])
    print("best:", best)


# CSV хранит строки, поэтому перед сравнением DER и возвратом параметров нужны float.
def best_params():
    with open(ROOT / "results" / "tuning_vbx.csv") as f:
        best = min(csv.DictReader(f), key=lambda r: float(r["dev_DER"]))
    return float(best["Fa"]), float(best["Fb"]), float(best["loopP"])


# Фиксируем победителя dev и применяем его ко всем test-встречам без дополнительной настройки.
def run_test():
    Fa, Fb, loopP = best_params()
    print(f"Fa={Fa} Fb={Fb} loopP={loopP}")
    with open(EXP / "xvec_time.csv") as f:
        xvec_s = {r["meeting"]: float(r["xvec_s"]) for r in csv.DictReader(f)}
    out = ROOT / "outputs" / "vbx"
    rows = []
    for m in split("test"):
        t0 = time.time()
        hyp = run_vbhmm(m, Fa, Fb, loopP, out)
        vb_s = time.time() - t0
        # Для RTF здесь используется длительность UEM, которая может отличаться от длины WAV.
        audio_s = uem_of(m).duration()
        # Полное время складывается из ранее измеренного извлечения векторов и текущей кластеризации.
        # RTF = время обработки / длительность: значение меньше 1 означает быстрее реального времени.
        total = xvec_s[m] + vb_s
        rows.append({"meeting": m, "seconds": round(total, 1), "xvec_s": xvec_s[m],
                     "vbhmm_s": round(vb_s, 1), "audio_min": round(audio_s / 60, 1),
                     "speakers_hyp": len(hyp.labels()), "speakers_ref": len(ref_of(m).labels()),
                     "rtf": round(total / audio_s, 4)})
        print(rows[-1], flush=True)
    with open(ROOT / "results" / "runtime_vbx.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# Команда выбирает один этап: lab → xvec → tune → test. Импорт скрипта этапы не запускает.
if __name__ == "__main__":
    {"lab": make_labs, "xvec": extract_xvectors, "tune": tune, "test": run_test}[sys.argv[1]]()
