# Beknur — pyannote 3.1 (report section 6, appendix, slides)

> Места в `[квадратных скобках]` заполнить цифрами после прогона `notebooks/pyannote.ipynb`
> (из `results/tuning_pyannote.csv` и `results/runtime_pyannote.csv`).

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

**Setup.** We used pyannote.audio 3.3.2 with PyTorch 2.8.0 on a Colab T4 GPU (exact versions are in
`results/versions_pyannote.txt`). The input is the 16 kHz Mix-Headset recording. The pipeline gets
no oracle information: it estimates speech/non-speech and the number of speakers itself.

**Tuning on dev.** Following the rule that settings are chosen on separate meetings, we tuned only
the clustering threshold. The dev meetings were ES2011a, IS1008a and TS3004a. The grid was
{0.55, 0.60, 0.65, 0.70, 0.75, 0.80}; the default is 0.7045. Every dev meeting was scored with our
`score_meeting` (collar 0, overlap scored, one optimal speaker mapping per meeting), and the
threshold with the lowest pooled dev DER was selected: **θ = [BEST]** (dev DER [x.x]%, Table [N]).
All other parameters keep their default values. The selected value was then fixed and the
pipeline was run once on the 16 test meetings.

| threshold | dev DER | missed | false alarm | confusion | overlap DER | #speakers (ES2011a, IS1008a, TS3004a) |
|---|---|---|---|---|---|---|
| 0.55 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| … | | | | | | |
| 0.80 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

*Table [N]. pyannote 3.1 clustering-threshold tuning on dev (from `results/tuning_pyannote.csv`).*

**Runtime.** On the T4 GPU, the 16 test meetings (9.06 h of audio) took [T] min in total, a real-time
factor of [RTF] (`results/runtime_pyannote.csv`). The estimated number of speakers matched the
reference in [k]/16 meetings.

**Training-data caveat.** The segmentation-3.0 model and the 3.1 pipeline were trained on a mix
of public corpora, which **includes the AMI training set** (BUT `AMI-diarization-setup` split),
together with AISHELL-4, AliMeeting, AVA-AVD, DIHARD 3, Ego4D, MSDWild, REPERE and VoxConverse.
Our test meetings come from the official AMI *test* split, which was not used for training, so the
evaluation is held-out. However, pyannote has seen the same recording conditions (rooms,
microphones, meeting style), while VBx's x-vector extractor was trained only on VoxCeleb/CN-Celeb.
This in-domain advantage should be kept in mind when comparing the two systems. The model card
reports about [18.8]% DER on AMI headset-mix, `only_words`, collar 0 (check this on the HF page
before citing), which is a sanity reference for our numbers.

**Limitations.** (i) Frame-level overlap is limited to 2 speakers, so 3+ speaker overlaps are always
partly missed. (ii) Only one hyper-parameter was tuned, on 3 dev meetings (0.95 h). (iii) GPU
inference is not bit-exact across hardware, although the pipeline has no random sampling at
inference time (seed fixed to 42 anyway).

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
params["clustering"]["threshold"] = thr
pipe.instantiate(params)
```

Full notebook: `notebooks/pyannote.ipynb`.

---

## Slides (2 слайда)

**Slide: System A — pyannote 3.1**
- Pretrained, overlap-aware pipeline: segmentation → embeddings → clustering
- Segmentation-3.0: powerset output, up to 2 speakers per frame, so overlaps are detected directly
- WeSpeaker ResNet34 embeddings + agglomerative clustering
- No oracle VAD, estimates the number of speakers itself
- Caveat: trained on AMI-train as well (test meetings are held out)
- Visual: 3-box flowchart (audio → segmentation (10 s windows) → embeddings → clustering → RTTM)

**Slide: Tuning and run**
- Only the clustering threshold is tuned, on 3 dev meetings, grid 0.55–0.80
- Selected θ = [BEST], dev DER [x.x]%
- Test: 16 meetings, 9.06 h audio, [T] min on T4 (RTF [RTF])
- #speakers correct in [k]/16 meetings
- Visual: `figures/pyannote_tuning.png`

Говорить (≈40 с): «pyannote — это современная система, которая в отличие от VBx умеет ставить двух
спикеров в один момент времени. Мы подобрали только порог кластеризации на dev и зафиксировали его,
test в подборе не участвовал. Важно: модель видела AMI-train, поэтому у неё преимущество в домене».
