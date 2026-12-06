## Для раздела 4: стартовая статья — VBx

**Landini F., Profant J., Diez M., Burget L.** *Bayesian HMM clustering of x-vector sequences (VBx)
in speaker diarization: theory, implementation and analysis on standard tasks.* Computer Speech &
Language, 71, 2022. Код: https://github.com/BUTSpeechFIT/VBx.

Идея статьи: запись режется на короткие перекрывающиеся окна, для каждого окна считается
x-vector (эмбеддинг голоса), а затем последовательность x-vector'ов кластеризуется байесовской
скрытой марковской моделью (Bayesian HMM). Каждое состояние HMM — один спикер, переходы между
состояниями моделируют смену говорящего. Модель обучается вариационным байесовским выводом (VB),
лишние спикеры при этом «вымирают» сами, поэтому число спикеров заранее задавать не нужно.
Начальная разметка берётся из агломеративной кластеризации (AHC). Авторы показывают, что VBx
даёт результаты на уровне лучших систем того времени на CALLHOME, AMI и DIHARD II. Для AMI они
тоже используют разметку из AMI-diarization-setup, которую берём мы.

---

## Для раздела 6: система VBx

### Как она работает

1. **Где речь (VAD).** VBx сам речь не ищет — ему нужен список участков речи. Мы даём ему
   **oracle VAD**: участки речи берутся из эталонной разметки (объединение всех спикеров), файлы
   `data/lab/{mid}.lab` в формате `start end sp`. Так в сравнение не попадают ошибки детектора
   речи, и вся разница с эталоном — это ошибки «кто говорит».
2. **x-vectors.** Каждый участок речи режется на окна 1.44 с с шагом 0.24 с. Для каждого окна
   нейросеть ResNet101 (обучена на VoxCeleb и CN-Celeb, 16 кГц) считает 256-мерный эмбеддинг.
3. **AHC.** Эмбеддинги проецируются (LDA до 128 измерений, PLDA) и грубо кластеризуются
   агломеративной кластеризацией. Это начальная догадка о спикерах.
4. **VB-HMM.** Байесовская HMM уточняет разметку. Три параметра:
   - **Fa** — насколько доверять акустике (масштаб правдоподобия x-vector'ов);
   - **Fb** — насколько сильно штрафовать лишних спикеров (чем больше, тем меньше спикеров);
   - **loopP** — вероятность остаться в том же спикере на следующем шаге (чем больше, тем реже
     смены говорящего, разметка «глаже»).
5. На выходе каждому окну приписывается **ровно один** спикер, соседние окна с одной меткой
   склеиваются в сегменты RTTM.

### На чём запускали

- VBx (коммит `57466e6` репозитория BUTSpeechFIT/VBx), модель ResNet101_16kHz, бэкенд ONNX;
- CPU Apple M4 (без GPU), Python 3.11;
- вход — Mix-Headset 16 кГц, oracle VAD из эталона;
- аргументы как в `run_example.sh`: `--init AHC+VB`, `--threshold -0.015`, `--lda-dim 128`;
  перебирали только Fa, Fb, loopP.

### Как подбирали параметры

x-vectors посчитаны один раз, перебирается только `vbhmm.py`, поэтому тюнинг быстрый. Сетка
3 × 3 × 3 = 27 комбинаций: Fa ∈ {0.1, 0.3, 0.5}, Fb ∈ {5, 17, 30}, loopP ∈ {0.4, 0.9, 0.99}.
Оценка — та же `score_meeting` на тех же трёх dev-митингах (ES2011a, IS1008a, TS3004a), что и у
pyannote; test в подборе не участвовал. Полная таблица — `results/tuning_vbx.csv`.

**Лучшая комбинация: Fa = 0.1, Fb = 17, loopP = 0.9** — DER на dev 14.5% (у значений из
`run_example.sh`, Fa = 0.3, Fb = 17, loopP = 0.99, — 16.5%).

| Fa | Fb | loopP | DER на dev | missed | false alarm | confusion | DER на перекрытиях | найдено спикеров (ES2011a, IS1008a, TS3004a) |
|---|---|---|---|---|---|---|---|---|
| **0.1** | **17** | **0.9** | **14.5%** | 10.4% | 0.0% | **4.1%** | **53.9%** | 3, 4, 4 |
| 0.1 | 17 | 0.99 | 14.8% | 10.4% | 0.0% | 4.5% | 54.0% | 3, 4, 4 |
| 0.3 | 30 | 0.99 | 15.1% | 10.4% | 0.0% | 4.8% | 55.2% | 4, 4, 4 |
| 0.3 | 17 | 0.99 | 16.5% | 10.4% | 0.0% | 6.1% | 55.8% | 4, 4, 4 |
| 0.3 | 5 | 0.99 | 23.1% | 10.4% | 0.0% | 12.8% | 64.4% | 11, 5, 6 |
| 0.5 | 5 | 0.40 | 28.8% | 10.4% | 0.0% | 18.4% | 69.5% | 18, 6, 18 |

*Таблица N. Подбор Fa, Fb, loopP на dev (6 из 27 строк; полностью — `results/tuning_vbx.csv`).
В каждом dev-митинге 4 спикера.*

- missed (10.4%) и false alarm (0%) одинаковы во всех 27 комбинациях: речь задаёт oracle VAD, а
  missed целиком состоит из второго спикера на перекрытиях, которого VBx выдать не может.
  Параметры влияют только на confusion.
- Главный параметр — **Fb**. При Fb = 5 модель почти не штрафует лишних спикеров и находит до 21
  вместо 4, confusion растёт в 3–4 раза. При Fb = 30 и малом Fa — наоборот, сливает двух в одного
  (3 вместо 4).
- loopP влияет слабо (в пределах 1–3 п.п.).

### Скорость и число спикеров на test

- 16 test-митингов (9.1 ч записи) обработаны за **95.0 мин** на CPU (x-vectors 80.7 мин + VB-HMM 14.4 мин), RTF ≈ 0.175 (`results/runtime_vbx.csv`). Часть x-vectors считалась, когда параллельно шёл тюнинг, поэтому время для EN2002a–ES2004d завышено; на dev без нагрузки RTF x-vectors ≈ 0.05.
- Число спикеров угадано точно в **13 из 16** митингов: отличия — EN2002a (5 вместо 4), EN2002d (5 вместо 4), TS3003a (2 вместо 4). У VBx нет «обрывков» как у pyannote: Fb штрафует мелких спикеров.

### Проверки

- uri во всех выходных RTTM совпадает с id митинга (проверяется `assert` при чтении).
- **Missed на single-регионах ≈ 0** (0.00% на test), как и должно быть при oracle VAD: где
  в эталоне есть речь, VBx тоже выдаёт речь. Небольшой остаток — края: последний x-vector окна
  может не дотягивать до конца участка речи короче 0.1 с.
- False alarm тоже почти 0 по той же причине.

### Ограничения

- **Один спикер на кадр.** VB-HMM в каждый момент выбирает одного говорящего. На перекрытии из
  двух спикеров один обязательно пропускается, т.е. missed на overlap не меньше половины
  эталонной речи в overlap (если говорят двое). Это свойство системы, а не ошибка запуска.
- **Oracle VAD даёт VBx преимущество** перед pyannote: pyannote сама ищет речь и платит за
  это missed и false alarm на single. Сравнивать честно можно confusion и долю missed на overlap.
- Окно x-vector 1.44 с: короткие реплики (< 1 с) размазываются по соседним спикерам.
- VBx обучен на VoxCeleb / CN-Celeb, AMI не видел (в отличие от pyannote).

---

## Appendix: запуск VBx

```bash
git clone https://github.com/BUTSpeechFIT/VBx.git VBx
cd VBx/VBx/models/ResNet101_16kHz/nnet && cat raw_81.pth.zip.part* > raw_81.pth.zip && unzip raw_81.pth.zip && cd -
pip install numpy scipy scikit-learn numexpr fastcluster h5py onnxruntime soundfile kaldi_io torch intervaltree \
    "pyannote.core==6.1.0" "pyannote.metrics==4.3.0" pandas

python scripts/vbx.py lab    # data/lab/{mid}.lab (oracle VAD)
python scripts/vbx.py xvec   # x-vectors для dev и test (один раз)
python scripts/vbx.py tune   # 27 комбинаций на dev -> results/tuning_vbx.csv
python scripts/vbx.py test   # лучшая комбинация на test -> outputs/vbx/, results/runtime_vbx.csv
```

Генерация lab из эталона:

```python
def write_lab(ref, path):
    speech = ref.get_timeline().support()
    with open(path, "w") as f:
        for seg in speech:
            f.write(f"{seg.start:.3f} {seg.end:.3f} sp\n")
```

Команды, которые запускает `scripts/vbx.py` для одного митинга:

```bash
python VBx/predict.py --in-file-list exp/vbx/{mid}.list --in-lab-dir data/lab --in-wav-dir exp/vbx/wav \
    --out-ark-fn exp/vbx/{mid}.ark --out-seg-fn exp/vbx/{mid}.seg \
    --weights VBx/models/ResNet101_16kHz/nnet/final.onnx --backend onnx
python VBx/vbhmm.py --init AHC+VB --out-rttm-dir outputs/vbx \
    --xvec-ark-file exp/vbx/{mid}.ark --segments-file exp/vbx/{mid}.seg \
    --xvec-transform VBx/models/ResNet101_16kHz/transform.h5 --plda-file VBx/models/ResNet101_16kHz/plda \
    --threshold -0.015 --lda-dim 128 --Fa {Fa} --Fb {Fb} --loopP {loopP}
```

`exp/vbx/wav/{mid}.wav` — симлинки на `data/audio/{mid}.Mix-Headset.wav`, чтобы uri в RTTM был
`{mid}`, а не `{mid}.Mix-Headset`.

---

## Для раздела 7: результаты VBx на test

Сумма по 16 митингам, те же правила оценки:

| участок | DER | missed | false alarm | confusion |
|---|---|---|---|---|
| вся запись | 18.4% | 14.6% | 0.0% | 3.8% |
| один говорящий | 3.8% | 0.0% | 0.0% | 3.8% |
| перекрытия | 57.8% | 53.9% | 0.0% | 3.9% |
