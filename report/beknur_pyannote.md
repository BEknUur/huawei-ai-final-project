# Beknur — pyannote 3.1 (report section 6, appendix, slides)

Источники цифр: `results/tuning_pyannote.csv`, `results/runtime_pyannote.csv`,
`results/versions_pyannote.txt`, вывод `notebooks/pyannote.ipynb` (Colab, T4).

---

## 6.x System A: pyannote 3.1

**Overview.** pyannote.audio `speaker-diarization-3.1` is an open-source, pretrained diarization
pipeline. Unlike VBx, it is *overlap-aware*: it can assign two speakers to the same frame. It has
three stages.

1. **Local segmentation** (`pyannote/segmentation-3.0`). A PyanNet model (SincNet front-end,
   bidirectional LSTM, feed-forward layers) slides a 10-second window over the audio. For each
   ~17 ms frame, it predicts a *powerset* class: silence, one of up to 3 local speakers, or one of
   the pairs of local speakers. So the model detects speech and overlap (at most 2 simultaneous
   speakers per frame) jointly, with no separate VAD.
2. **Speaker embeddings** (`pyannote/wespeaker-voxceleb-resnet34-LM`). For every (window, local
   speaker) pair, a ResNet34 network trained on VoxCeleb extracts an embedding from the frames
   where that local speaker is active. Overlapped frames are excluded from this step.
3. **Global clustering and reconstruction.** Agglomerative hierarchical clustering (centroid
   linkage) groups the local embeddings into global speakers. The **clustering threshold** controls
   where the dendrogram is cut: a lower threshold gives more speakers, a higher one gives fewer.
   Clusters smaller than `min_cluster_size` are merged into the nearest large cluster. The
   segmentation outputs are then stitched back together with the global labels, and the per-frame
   speaker count gives the number of active speakers, including overlaps.

**Setup.** We used pyannote.audio 3.3.2 (pyannote.core 6.1.0, pyannote.metrics 4.3.0) with PyTorch
2.8.0 on a Google Colab Tesla T4 GPU. The input is the 16 kHz Mix-Headset recording. The pipeline
gets no oracle information: it estimates speech/non-speech and the number of speakers itself.
The seed is fixed to 42, although inference involves no random sampling.

**Tuning on dev.** Following the rule that settings are chosen on separate meetings, we tuned only
the clustering threshold. The dev meetings were ES2011a, IS1008a and TS3004a (0.95 h). The grid was
{0.55, 0.60, 0.65, 0.70, 0.75, 0.80}; the default is 0.7046. Every dev meeting was scored with our
`score_meeting` (collar 0, overlap scored, one optimal speaker mapping per meeting), and the
threshold with the lowest pooled dev DER was selected: **θ = 0.65** (dev DER 17.1% vs. 17.5% at
θ = 0.70, the value closest to the default; Table N). All other parameters keep their default
values. The selected value was then fixed and the pipeline was run once on the 16 test meetings.

| threshold | dev DER | missed | false alarm | confusion | overlap DER | #speakers (ES2011a, IS1008a, TS3004a) |
|---|---|---|---|---|---|---|
| 0.55 | 18.4% | 6.7% | 5.1% | 6.6% | 33.9% | 4, 7, 7 |
| 0.60 | 18.0% | 6.7% | 5.1% | 6.2% | 34.0% | 5, 5, 6 |
| **0.65** | **17.1%** | 6.7% | 5.1% | **5.3%** | **33.0%** | 4, 4, 6 |
| 0.70 | 17.5% | 6.7% | 5.1% | 5.7% | 34.4% | 4, 5, 7 |
| 0.75 | 20.0% | 6.7% | 5.1% | 8.3% | 35.0% | 4, 4, 6 |
| 0.80 | 25.5% | 6.7% | 5.1% | 13.7% | 35.8% | 3, 5, 4 |

*Table N. pyannote 3.1 clustering-threshold tuning on dev (reference: 4 speakers in every dev meeting).*

Missed speech and false alarm do not change across the grid. This is expected, because the
threshold acts only on clustering, after segmentation has already decided where speech and
overlap are. Only confusion moves: too low a threshold splits speakers, too high a threshold
merges them (at 0.80, confusion more than doubles).

**Runtime and speaker counts on test.** The 16 test meetings (9.06 h of audio) took 21.8 min in total
on the T4, a real-time factor of 0.040 (about 25× faster than real time; `results/runtime_pyannote.csv`).
The raw number of output labels overestimates the speaker count: it matches the reference in only
1/16 meetings, and EN2002b gets 13 labels instead of 4. Most of the extra labels are tiny clusters,
though. Counting only speakers with ≥ 30 s of talk time, the count is correct in 10/16 meetings. It is
too high in the four EN2002 meetings (the meetings with the most overlap, 24–30%) and in ES2004d,
and too low in TS3003a (2 instead of 4).

**Sanity check.** On the test set, pyannote reaches a pooled DER of **19.1%** (missed 9.5%, false alarm
3.6%, confusion 6.0%). This is close to the 18.8% that the model authors report for AMI headset-mix
`only_words` with the same strict scoring (collar 0, overlap included). Region-level results are in
Section 7.

**Training-data caveat.** The segmentation-3.0 model and the 3.1 pipeline were trained on a mix
of public corpora, which **includes the AMI training set** (BUT `AMI-diarization-setup` split),
together with AISHELL-4, AliMeeting, AVA-AVD, DIHARD 3, Ego4D, MSDWild, REPERE and VoxConverse.
Our test meetings come from the official AMI *test* split, which was not used for training, so the
evaluation is held-out. However, pyannote has seen the same recording conditions (rooms,
microphones, meeting style), while VBx's x-vector extractor was trained only on VoxCeleb/CN-Celeb.
This in-domain advantage should be kept in mind when comparing the two systems.

**Limitations.** (i) Frame-level overlap is limited to 2 speakers, so 3+ speaker overlaps are always
partly missed. (ii) Only one hyper-parameter was tuned, on 3 dev meetings (0.95 h), and the curve is
flat between 0.60 and 0.70 (17.1–18.0%), so the choice of 0.65 over the default is a small gain.
(iii) GPU inference is not bit-exact across hardware.

---

## Для раздела 7 (Азамату): быстрые цифры pyannote на test

Pooled по 16 митингам, collar 0, один маппинг на митинг (`score_meeting`):

| region | DER | missed | false alarm | confusion |
|---|---|---|---|---|
| all | 19.1% | 9.5% | 3.6% | 6.0% |
| single | 8.4% | — | — | — |
| overlap | 39.2% | 25.0% | 0.0% | 14.2% |

На overlap DER в 4.7 раза выше, чем на single, и основная часть ошибки там приходится на missed:
pyannote не находит второго спикера. Полные таблицы считает Азамат (`per_meeting.csv`, `summary.csv`).

---

## Appendix — pyannote inference code

```python
pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN)
pipe.to(torch.device("cuda"))
default = pipe.parameters(instantiated=True)

def run(m, save_to=None):
    wav, sr = sf.read(f"data/audio/{m}.Mix-Headset.wav", dtype="float32")
    start = time.time()
    hyp = pipe({"uri": m, "waveform": torch.tensor(wav).unsqueeze(0), "sample_rate": sr})
    sec = time.time() - start
    if save_to:
        with open(f"{save_to}/{m}.rttm", "w") as f:
            hyp.write_rttm(f)
    return hyp, sec

# dev tuning: for each threshold, re-instantiate and score with score_meeting
params = copy.deepcopy(default)
params["clustering"]["threshold"] = thr      # final: 0.65
pipe.instantiate(params)
```

Environment note: on Colab (Python 3.13), pyannote.audio 3.3.2 needs `huggingface_hub<1.0` and
`transformers==4.46.3` (newer versions removed `use_auth_token`). Full notebook with outputs:
`notebooks/pyannote.ipynb`.

---

## Slides (2 слайда)

**Slide: System A — pyannote 3.1**
- Pretrained, overlap-aware pipeline: segmentation → embeddings → clustering
- Segmentation-3.0: powerset output, up to 2 speakers per frame, so overlaps are detected directly
- WeSpeaker ResNet34 embeddings + agglomerative clustering
- No oracle VAD, estimates the number of speakers itself
- Caveat: trained on AMI-train as well (test meetings are held out)
- Visual: flowchart (audio → segmentation, 10 s windows → embeddings → clustering → RTTM)

**Slide: Tuning and run**
- Only the clustering threshold is tuned, on 3 dev meetings, grid 0.55–0.80
- Selected θ = 0.65, dev DER 17.1% (default 0.70: 17.5%)
- Threshold changes only confusion; missed and false alarm stay fixed
- Test: 16 meetings, 9.06 h audio, 21.8 min on T4 (RTF 0.04)
- Test DER 19.1%: single 8.4%, overlap 39.2% (missed 25.0%)
- Visual: `figures/pyannote_tuning.png`

Говорить (≈40 с): «pyannote — это современная система, которая в отличие от VBx умеет ставить двух
спикеров в один момент времени. Мы подобрали только порог кластеризации на dev, лучший 0.65, и
зафиксировали его, test в подборе не участвовал. На test DER 19%, это совпадает с тем, что заявляют
авторы. На перекрытиях ошибка в 4.7 раза выше, чем на одиночной речи, и в основном это пропущенный
второй спикер. Важно: модель видела AMI-train, поэтому у неё преимущество в домене».
