# Speaker embedding and diarization models: research, licensing and evaluation

Branch: `feature/speaker-model-evaluation`. Research date: 2026-12-07. The licence findings below come from the
primary pages linked in each row. They record what those pages say; they are not legal advice.

## Summary and recommendation

**Updated 2026-12-09 with two labelled real exam sessions (sections 10 and 11), which take precedence over the LibriSpeech results. Changes made from them (section 11): consistency threshold 0.19, a second-voice check before a match, and the mismatch rule on real speech.**

- **Speaker embedding: keep CAM++.**
  - On LibriSpeech, ERes2Net had a lower EER (1.83% against 2.47%), consistent across speakers (5.3).
  - On the real session, CAM++ already separated the candidate (similarity 0.54-0.78) from another person
    (-0.09-0.07) with no errors.
  - ERes2Net would have marked 4 more two-voice clips as a Valid match. Switching is not recommended.
- **Diarization is the weak point on real audio.**
  - The current pyannote pipeline caught only 5 of 15 labelled multi-voice clips. The rest became "does not match",
    "needs review" or, once, Valid.
  - sherpa-onnx (segmentation-3.0 ONNX) caught 10 of 15, at about one tenth of the cost, with one extra false flag
    in 27 single-voice clips.
  - On synthetic LibriSpeech mixtures the two were close, and community-1 was clearly worse.
  - **Recommendation:** record 2-3 more labelled sessions. If they confirm this, switch to sherpa or add it as a
    second opinion.
- **Two short single-voice clips (events 10, 14) were falsely flagged by both diarization systems.** Listen to them
  first: the cause is in the segmentation model or the audio, not in clustering.
- **New safeguard (implemented):** a reference voice enrolled with one speaker model is never compared with another
  model's embedding. Verification returns `not_enrolled` and asks the candidate to enroll again (see 7).
- **Scope:** 6 of 14 embedding models were evaluated on LibriSpeech (the run was stopped on request; see 5.5). 7
  ONNX models were evaluated on the real session.

## 1. Current implementation

| Stage | Model | Runtime | Notes |
|---|---|---|---|
| Speech detection | Silero VAD 6.2.3 | PyTorch (CPU) | Gates everything; unchanged by this work |
| Diarization | pyannote.audio 4.1.1 pipeline `data/diarization-3.1.yaml`: segmentation `pyannote/segmentation-3.0` + embedding `pyannote/wespeaker-voxceleb-resnet34-LM` + agglomerative clustering (threshold 0.7046) | PyTorch (CPU) | Service post-processing: speakers < 0.35 s dropped, gaps < 0.25 s merged, overlaps < 0.2 s ignored |
| Speaker embedding | CAM++ (3D-Speaker) `iic/speech_campplus_sv_en_voxceleb_16k`, 512-dim, ONNX | sherpa-onnx 2.0.3 (CPU) | Thresholds: same >= 0.37 (lowered from 0.4028 on 2026-12-11), different <= 0.3188 (only for >= 3 s of voice); otherwise inconclusive |

Preprocessing for both enrollment and verification: 16 kHz mono PCM, `normalize_quiet()` gain, Silero VAD, diarization,
then the single speaker's overlap-free speech is embedded (enrollment needs >= 12 s of it).

**Observed in the logs (2026-12-07, 133 `/voice/verify` calls on the demo account):** multiple_speakers 38 (29%),
mismatch 32 (24%), inconclusive 31 (23%), insufficient_speech 20 (15%), match 12 (9%). Similarities ranged
0.00-0.52; most inconclusive verdicts had 1.5-3 s of usable voice. Who actually spoke in these clips is not recorded,
so these numbers show behaviour, not accuracy.

## 2. Speaker embedding models researched

Commercial-use column: **allowed** = weight licence permits it and no known training-data restriction;
**allowed with review** = weight licence permits it, but the training data's own terms are unclear (see 4);
**restricted** = a known restriction applies; **unverified** = the licence of the exact weights could not be
established; **excluded** = non-commercial.

| Model | Exact checkpoint | Training data / language | Weights licence | Commercial use | Published EER (Vox1-O) | Runtime |
|---|---|---|---|---|---|---|
| **CAM++ (baseline)** | [iic/speech_campplus_sv_en_voxceleb_16k](https://www.modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k) | VoxCeleb2 dev, English | Apache-2.0 (ModelScope licence field) | allowed with review | 0.73% | sherpa-onnx ONNX |
| ERes2Net | [iic/speech_eres2net_sv_en_voxceleb_16k](https://www.modelscope.cn/models/iic/speech_eres2net_sv_en_voxceleb_16k) | VoxCeleb2 dev, English | Apache-2.0 | allowed with review | 0.83% | sherpa-onnx ONNX |
| CAM++ zh+en "advanced" | [iic/speech_campplus_sv_zh_en_16k-common_advanced](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced) | "large-scale Chinese and English speaker datasets" (not named) | Apache-2.0 | allowed with review (data undisclosed) | 1.16% (CN-Celeb 5.98%) | sherpa-onnx ONNX |
| ERes2NetV2 | [iic/speech_eres2netv2_sv_zh-cn_16k-common](https://www.modelscope.cn/models/iic/speech_eres2netv2_sv_zh-cn_16k-common) | ~200k Mandarin speakers (not named) | Apache-2.0 | allowed with review (data undisclosed) | n/a (Mandarin) | sherpa-onnx ONNX |
| ERes2Net-Large | iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k | 3D-Speaker dataset, Mandarin | Apache-2.0 | allowed with review | 0.52% (3D-Speaker README, VoxCeleb recipe; this checkpoint is Mandarin) | sherpa-onnx ONNX |
| WeSpeaker ResNet34-LM / ResNet221-LM / ResNet293-LM / CAM++-LM | [wespeaker pretrained models](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md) (VoxCeleb) | VoxCeleb2 dev, English | CC BY 4.0 ("follows the license of its corresponding dataset") | allowed with review | ~0.4-0.9% (recipe README) | sherpa-onnx ONNX |
| TitaNet-Large / -Small | [nvidia/speakerverification_en_titanet_large](https://huggingface.co/nvidia/speakerverification_en_titanet_large) | VoxCeleb1/2, Fisher, Switchboard, LibriSpeech, NIST SRE 2004-2010 | CC BY 4.0 (Small: card not readable, HTTP 401) | **restricted**: LDC corpora (Fisher, Switchboard, SRE) | 0.66% (cleaned Vox1) | sherpa-onnx ONNX |
| ReDimNet2 B3 / B6 (VoxCeleb2 only) | [PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2) release v1.0.0 `b3-vox2-lm.pt`, `b6-vox2-lm.pt` | VoxCeleb2 dev, English | MIT (repository licence; no separate weight statement) | allowed with review | B3 0.42%, B6 0.29% (self-reported) | PyTorch (torch.hub code, pinned commit) |
| ReDimNet2 B6 vb2+vox2, B3/B6 vb2+vox2+cnc2 | same release | VoxBlink2 + VoxCeleb2 (+ CN-Celeb) | MIT on repo, but VoxBlink2 is CC BY-NC-SA 4.0 | **excluded**: VoxBlink2 states models trained on it allow "no commercial application" | 0.23-0.26% | PyTorch |
| ECAPA-TDNN | [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | VoxCeleb1 + VoxCeleb2, English | Apache-2.0 | allowed with review | 0.80% | PyTorch (SpeechBrain) |
| Pi-Indic-Speaker-Embed | [Paytmlabs/Pi-indic-speaker-embed-v1](https://huggingface.co/Paytmlabs/Pi-indic-speaker-embed-v1) | Kathbath (12 Indic languages) + VoxCeleb1 + part of VoxCeleb2; base WavLM-Large | MIT for the adapter; base WavLM-Large weights: MIT (unilm repo) vs CC BY-SA 3.0 (UniSpeech LICENSE linked from the card); warm-start `espnet/voxcelebs12_ecapa_wavlm_joint` licence not stated | **unverified**: not downloaded | none on VoxCeleb (Kathbath val 1.59%) | PyTorch + espnet + s3prl + transformers (~340M params) |

## 3. Diarization models researched

| Model | Licence | Commercial use | Training data | Published DER | Runtime / notes |
|---|---|---|---|---|---|
| **Current: custom 3.1 pipeline** (segmentation-3.0 + WeSpeaker ResNet34-LM) | segmentation MIT; embedding CC BY 4.0 | allowed with review (VoxCeleb-trained embedding) | segmentation: AISHELL, AliMeeting, AMI, AVA-AVD, DIHARD, Ego4D, MSDWild, REPERE, VoxConverse | e.g. AMI IHM 18.8%, VoxConverse 11.2% (pyannote 3.1 figures) | pyannote.audio, CPU; max 3 speakers per 10 s chunk, 2 simultaneous |
| [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | CC BY 4.0 | allowed with review (training data not listed) | not stated | AMI IHM 17.0%, DIHARD3 20.2%, VoxConverse 11.2% | pyannote.audio 4.x, VBx clustering; HF gate |
| sherpa-onnx: segmentation-3.0 ONNX + ONNX embedding | segmentation MIT + embedding's licence | as its embedding | as above | n/a | sherpa-onnx (already installed); no PyTorch at inference |
| [NVIDIA Streaming Sortformer 4spk v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2) | CC BY 4.0 (v2.1: NVIDIA Open Model License, text not verified) | **restricted**: trained on LDC corpora (Fisher, NIST SRE, DIHARD dev) | ~2.4k h real + 5.2k h simulated | DIHARD3 19.7%, CALLHOME 10.5% | NeMo from git main; not evaluated (see 6) |
| [DiariZen WavLM-Large](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md) | code MIT, weights CC BY-NC 4.0 | **excluded** | AMI, AISHELL-4, AliMeeting, NOTSOFAR-1, MSDWild, DIHARD3, RAMC, VoxConverse | AMI 14.0%, DIHARD3 14.5% | best published accuracy, but non-commercial |
| Sortformer 4spk v1 | CC BY-NC-SA 4.0 | **excluded** | | | |
| Rev reverb-diarization v1/v2 | Rev Model Non-Production License | **excluded** | | | |
| pyannote precision-2 | paid API | not open | | | |

## 4. Licensing notes that apply to almost every candidate

- **VoxCeleb.** Nearly every English speaker model, including the current CAM++ and the WeSpeaker embedding inside
  the diarization pipeline, is trained on VoxCeleb. Its pages license only the *metadata* (CC BY-SA 4.0). The audio
  comes from YouTube; the pages state no terms for commercial use or for models trained on it. Model publishers then
  attach their own licences (Apache-2.0, MIT, CC BY 4.0). This is a common industry situation, but it is a legal
  question, so these models are marked "allowed with review", not "allowed". The same review covers the current
  system, so it does not by itself favour or rule out any VoxCeleb-trained candidate.
- **VoxBlink2** is CC BY-NC-SA 4.0 and its page says models trained on it may not be used commercially: excluded.
- **LDC corpora** (Fisher, Switchboard, NIST SRE) are licensed by the LDC, normally with restrictions on
  commercial use by non-members: TitaNet and Sortformer are marked restricted.
- **Code licence is not weight licence**: checked per checkpoint above (ModelScope API licence fields for 3D-Speaker,
  WeSpeaker's pretrained-model statement, model cards for the others).

## 5. Speaker embedding evaluation

### 5.1 Data and protocol

No labelled recordings of real candidates exist. The 137+ clips in the backend database all belong to one demo
account, have unknown speakers, and the enrollment audio is never stored. So accuracy was measured on
**LibriSpeech test-clean** (CC BY 4.0), made to look like exam audio:

- **Speakers:** 40 (20 female, 20 male), split into 20 **calibration** speakers (used only to set thresholds) and 20
  **test** speakers (every number below). The split is gender-balanced.
- **Enrollment:** about 20 s per speaker from one chapter, with background noise at SNR 20 dB. This resembles the
  12 s minimum enrollment after VAD.
- **Test clips:** 10 utterances per speaker, mostly from *other* chapters (29 of 40 speakers have cross-chapter
  tests). Each is cropped to 1.5, 2, 3, 5 and 8 s, and each crop is used in four conditions:
  - clean;
  - noise at SNR 10 dB;
  - noise at SNR 5 dB;
  - narrowband (300-3400 Hz plus SNR 20 dB, like a poor headset or phone line).
- **Noise:** taken from the non-speech parts of the real exam clips (Silero VAD, 0.3 s margin), so it is the
  project's own room and microphone noise.
- **Two voices at once:** 5 s of the candidate mixed with another test speaker at SIR 0 dB (equal loudness) and
  6 dB.
- **Preprocessing:** the service's own `normalize_quiet()` is applied before every embedding, as in production.
- **Trials:** 7,220 embedded items per model; 3,560 genuine and 67,640 impostor trials on the test split.
- **Determinism:** every item is seeded, so all models see identical audio. Embeddings of different models are
  never compared.
- **Thresholds per model**, set on the calibration speakers to match the service's three-way decision:
  - `same` is the score at which 1% of impostors would be accepted (FAR 1%), over all durations.
  - `different` is the score at which 1% of genuine clips of 3 s or more would be called a mismatch (FRR 1%).
  - A clip shorter than 3 s is never a mismatch, only a match or inconclusive. This mirrors `_decide()`.

Reproduce with:

```
python -m scripts.speaker_eval.run_embeddings --model <id>   # one model; writes eval-data/runs/<id>.npz/.json
python -m scripts.speaker_eval.score --out docs/evaluation    # scores every model that has a run
python -m scripts.speaker_eval.bench --model <id>             # latency on an idle CPU
```

### 5.2 Results (held-out test speakers)

Raw numbers: [speaker-embedding-results.json](speaker-embedding-results.json) and
[speaker-embedding-results.csv](speaker-embedding-results.csv). For every row except "Genuine clip judged a match",
lower is better.

| | **CAM++ (current)** | **ERes2Net** | ReDimNet2-B3 | ECAPA | CAM++ zh-en | ERes2NetV2 (zh) |
|---|---|---|---|---|---|---|
| EER, all clips | 2.47% | **1.83%** | 1.97% | 3.85% | 4.10% | 16.29% |
| EER, same gender only | 3.31% | **2.39%** | 2.50% | 5.25% | 5.72% | 20.22% |
| EER 1.5 s | 4.07% | 3.51% | **3.37%** | 5.62% | 6.04% | 17.28% |
| EER 2 s | 2.67% | **1.84%** | 2.28% | 4.92% | 4.92% | 16.99% |
| EER 3 s | 1.69% | **0.72%** | 0.98% | 2.69% | 3.35% | 16.15% |
| EER 5 s | 0.84% | 0.84% | **0.78%** | 2.25% | 3.23% | 16.43% |
| EER 8 s | 0.71% | **0.38%** | 0.56% | 1.23% | 2.67% | 16.01% |
| EER clean | 0.56% | 0.56% | **0.45%** | 0.79% | 0.55% | 2.36% |
| EER noise SNR 10 | **0.90%** | 1.01% | 1.12% | 1.75% | **0.90%** | 3.82% |
| EER noise SNR 5 | 1.90% | 1.35% | 1.37% | 2.13% | **1.01%** | 5.61% |
| EER narrowband | 3.83% | **2.90%** | 3.22% | 5.52% | 4.84% | 13.60% |
| EER short (<= 2 s) and noisy | 1.97% | 2.81% | 1.97% | 3.09% | **1.69%** | 7.58% |
| Threshold `same` / `different` | 0.387 / 0.381 | 0.377 / 0.341 | 0.329 / 0.311 | 0.308 / 0.288 | 0.376 / 0.180 | 0.613 / 0.318 |
| Impostor accepted (FAR) | 0.82% | **0.48%** | 1.65% | 0.98% | 0.67% | 1.6% |
| Genuine called mismatch (FRR) | 0.67% | 0.20% | **0.08%** | 1.60% | **0.06%** | 0.2% |
| Genuine clip judged a match | 95.4% | 95.8% | **97.8%** | 92.0% | 85.8% | 71.1% |
| Genuine inconclusive, 1.5 s clips | 12.5% | 11.1% | **6.7%** | 18.1% | 19.1% | 36.7% |
| FAR / FRR, 3 s clips | 0.78% / 2.11% | **0.44% / 0.42%** | 1.67% / 0.42% | 0.87% / 4.78% | 0.71% / 0.14% | 1.56% / 0.84% |
| Genuine score median (5th pct.) | 0.68 (0.40) | 0.67 (0.39) | 0.67 (0.40) | 0.61 (0.26) | 0.69 (0.28) | 0.76 (0.38) |
| Impostor score median (99th pct.) | 0.10 (0.38) | 0.08 (0.35) | 0.07 (0.35) | 0.06 (0.31) | 0.07 (0.35) | 0.36 (0.63) |
| Two voices, equal loudness: *other* voice judged a match | 64% | 68% | **59%** | 60% | 66% | 64% |
| Two voices, other 6 dB quieter: other voice judged a match | 25% | 35% | 10% | 25% | **6%** | 28% |
| Embedding size | 512 | 192 | 192 | 192 | 192 | 192 |

With the **currently deployed thresholds** (0.4028 / 0.3188), CAM++ gives FAR 0.55%, FRR 0.22%, and 5.2% of
genuine clips inconclusive (14.3% at 1.5 s). The deployed thresholds are slightly stricter than the calibrated
ones, and they behave as intended.

**Speed and memory**, measured on an idle CPU (2 threads, as `SPEAKER_THREADS`; 15 repeats; median latency;
peak working set of a process that loaded only that model):

| | CAM++ | ERes2Net | CAM++ zh-en | ReDimNet2-B3 | ECAPA | ERes2NetV2 |
|---|---|---|---|---|---|---|
| Latency for a 1.5 s clip | 17 ms | 35 ms | 19 ms | 105 ms | 256 ms | 82 ms |
| Latency for a 3 s clip | 29 ms | 67 ms | 28 ms | 210 ms | 436 ms | 211 ms |
| Latency for an 8 s clip | 75 ms | 262 ms | 68 ms | 632 ms | 1,069 ms | 597 ms |
| Real-time factor (8 s) | 0.009 | 0.033 | 0.009 | 0.079 | 0.134 | 0.075 |
| Peak memory | 166 MB | 243 MB | 165 MB | 504 MB | 537 MB | 412 MB |
| Load time | 0.6 s | 0.3 s | 0.6 s | 4.4 s | 3.0 s | 0.6 s |
| Runtime | sherpa-onnx | sherpa-onnx | sherpa-onnx | PyTorch + pinned source | PyTorch + SpeechBrain | sherpa-onnx |

### 5.3 How sure are these differences?

The test split has only 20 speakers. Trials of the same speaker are correlated, so 71,200 trials are worth much
less than their count suggests. A speaker-level bootstrap (resampling the 20 test speakers 200 times) compares each
candidate's EER with CAM++'s:

| Candidate | EER(CAM++) - EER(candidate), median | 95% interval | Resamples where the candidate is better |
|---|---|---|---|
| ERes2Net | +0.66 points | +0.21 to +1.13 | 100% |
| ReDimNet2-B3 | +0.51 points | -0.15 to +1.17 | 93% |

- **ERes2Net's advantage over CAM++ is consistent on this data:** it is better whichever subset of speakers is
  drawn.
- **ReDimNet2-B3's advantage is not established:** the interval includes zero.
- This is still one dataset: read English audiobooks, 20 speakers, synthetic noise. It does not show that the gain
  carries over to accented, multilingual exam recordings through a browser microphone. That is what section 9 is
  for.

### 5.4 Reading the results

- **ERes2Net (VoxCeleb)** is the best overall candidate.
  - EER 1.83% against 2.47%.
  - At 3 s, false accepts and false rejects are both about 0.4%, against 0.8% and 2.1% for CAM++.
  - It is better on narrowband audio, which matters for poor headsets.
  - It is worse on very short, noisy clips (2.81% against 1.97%).
  - It is about 2-3x slower than CAM++ but still fast: 67 ms for 3 s of voice.
  - It uses the same runtime and the same licence class (Apache-2.0 weights, VoxCeleb-trained), so it can replace
    CAM++ through configuration alone.
- **ReDimNet2-B3** is about as accurate, and the best on 1.5 s clips. But:
  - it needs PyTorch and an extra pinned source tree;
  - it is 7x slower than CAM++;
  - its thresholds let in more impostors (FAR 1.65%).
  
  Not recommended for integration on CPU.
- **ECAPA (SpeechBrain)** is worse than CAM++ on every accuracy measure and 15x slower. Ruled out.
- **CAM++ zh-en "advanced"** is the most robust to noise. But it has a much lower `different` threshold (0.18),
  which leaves 14% of genuine clips inconclusive and makes it worst on same-gender impostors. Its training data is
  also undisclosed. Ruled out for English; possibly interesting for multilingual candidates (see 9).
- **ERes2NetV2 (Mandarin, 200k speakers)** does badly on English (EER 16%). Impostor scores sit high (median 0.36),
  which is a language/domain mismatch. Ruled out for this use.
- **No embedding can resolve two voices of equal loudness.** In 59-68% of such clips the *other* person is also
  judged a match. This is why diarization, the consistency check and `multiple_speakers` must stay in front of the
  embedding, whichever model is used.

### 5.5 Not evaluated

| Model | Why |
|---|---|
| ERes2Net-Large (3D-Speaker, Mandarin) | Run stopped at about 80% on request; ONNX file downloaded and verified |
| ReDimNet2-B6 (VoxCeleb2) | Stopped on request: about 40x slower than CAM++ on CPU (3.3 s per 4 s clip under load), so not deployable on CPU whatever its accuracy |
| WeSpeaker ResNet34-LM, ResNet221-LM, ResNet293-LM, CAM++-LM | Run stopped on request before or during their turn; ONNX files downloaded and verified |
| TitaNet-Large / -Small | Not run (stopped); restricted or unverified licence anyway |
| Pi-Indic-Speaker-Embed | Licence unverified (section 2): not downloaded |
| ReDimNet2 vb2 checkpoints, DiariZen, Sortformer v1, Reverb | Non-commercial licences: excluded |

Any of the stopped models can be run later with the commands in 5.1; `score.py` picks them up automatically.

## 6. Diarization evaluation

### 6.1 Protocol

There are 40 synthetic 8 s clips per scenario, built from the 20 test speakers with exam-room noise at SNR 20 dB:

| Scenario | What is in the clip |
|---|---|
| single | one speaker, 7 s |
| background | one speaker plus a second voice 15 dB quieter |
| turns | 3.5 s of A, then 3.5 s of B |
| short_second | 5.5 s of A, then 1 s of B |
| overlap | A and B overlapping for 1.5 s |

Every system's raw output goes through the service's own post-processing (`DiarizationModel._from_turns`: minimum
speaker time, gap merging, minimum overlap). The numbers therefore reflect what `/voice/verify` would see. DER uses
pyannote.metrics with a 0.25 s collar. The 160+ real exam clips have no labels, so for them only the speaker-count
histogram is shown.

Reproduce with `python -m scripts.speaker_eval.diarization --system current|community1|sherpa-<embedding>@<threshold>`,
then `--summary`.

### 6.2 Results

In the table, "count right" means the system found the correct number of speakers; DER is shown beside it.

| | **Current (3.1 config)** | community-1 | sherpa-onnx: segmentation-3.0 ONNX + CAM++ |
|---|---|---|---|
| single: count right / DER | **100%** / 5.3% | **100%** / 5.3% | 95% / 5.3% |
| single: falsely flagged as multiple speakers | **0%** | **0%** | 5% |
| background (-15 dB): count right / DER | 70% / 36.0% | 70% / 36.0% | 75% / 35.9% |
| turns: count right / DER | **88%** / 13.2% | 25% / 43.7% | 85% / 13.3% |
| short_second (1 s): count right / DER | 5% / 19.7% | 2% / 19.2% | **80% / 9.8%** |
| overlap: count right / overlap found / DER | **98%** / 95% / 15.9% | 92% / 92% / 37.1% | 95% / 95% / **12.4%** |
| Time per clip* | 0.74 s | 2.2 s | **0.08 s** |
| Real clips with 2 speakers | 43 / 146 | 40 / 164 | 72 / 164 |

\* Measured while the embedding evaluation was also running, so absolute times are pessimistic; the ratios between
systems are what matters. The real-clip counts differ because new exam clips arrived between runs.

- **community-1** fails to separate two people taking turns (25%) and is 3x slower. Ruled out.
- **sherpa-onnx** is about 10x faster and much better on a brief second voice. But it wrongly flags 5% of
  single-speaker clips, and it reports twice as many two-speaker real clips. Without labels, we cannot tell whether
  that is better detection or more false alarms. A false `multiple_speakers` flag accuses an innocent candidate, so
  the current pipeline stays.
- **The current pipeline's weak spot** is a second voice of about 1 s (found in 5% of clips). Today this is
  partly covered by the consistency check (`VOICE_CONSISTENCY_MIN`). Lowering `DIARIZATION_MIN_SPEAKER_SECONDS` would
  catch more, but it must be tuned on real labelled clips together with the false-alarm rate.

### 6.3 Findings about sherpa-onnx and the Segmentation 3.0 ONNX model

- **The reported Segmentation 3.0 ONNX / sherpa issue does not reproduce** with sherpa-onnx 2.0.3 and the official
  `sherpa-onnx-pyannote-segmentation-3-0` export (MIT, SHA-256 `24615ee8…`). It loads and runs a 10 s clip in about
  0.2 s, and its results in 6.2 are close to the PyTorch pipeline's on the single, turns and overlap scenarios.
- **sherpa-onnx skips clustering for clips of 10 s or less.** Such a clip fits in one segmentation window, so the
  clustering threshold and the embedding model have *no effect* on the result. A sweep of thresholds 0.3-0.8 with two
  different embeddings (CAM++, WeSpeaker ResNet34) gave identical outputs on the calibration clips. For the
  service's clips of 10 s or less, "sherpa diarization" is therefore Segmentation 3.0 alone, and its speaker count
  comes only from the segmentation model's local speaker slots.

## 7. What changed in the service (this branch)

Nothing about the API changed: same endpoints, same request and response fields. The default model and thresholds
are unchanged.

- **Model-version safeguard** (`VoiceVerifyService.py`, `VoiceReferenceStoreService.py`):
  - A stored reference records the speaker model that produced it (`modelVersion`, which already includes the ONNX
    file's hash).
  - `/voice/verify` now returns `not_enrolled` with the reason "recorded with a different speaker model … enroll
    again" when that differs from the running model. A warning is logged.
  - `GET /voice/enrollment` reports `{"enrolled": false}` in the same case.
  - Recent-clip voices, used to judge short clips together, are stored with their model and only reused by the
    same model.
  - References written before model versions were recorded are still accepted until they expire (TTL), as before.
- **Tests:** 3 new tests in `tests/test_voice_verify.py` and 7 metric tests in `tests/test_speaker_eval_metrics.py`.
  A root `conftest.py` keeps pytest out of `eval-data/`. Full suite: 148 passed.
- **Evaluation tooling:** `scripts/speaker_eval/`. Its data and dependencies live in `eval-data/` (git-ignored).
  Nothing in `app/` imports it.

**How to switch to ERes2Net (configuration only). Not recommended after the real-session results in section 10; kept for reference:**

```
SPEAKER_MODEL_PATH=models/speaker/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx
SPEAKER_SAME_THRESHOLD=0.3766
SPEAKER_DIFFERENT_THRESHOLD=0.3411
```

- **Fallback to CAM++:** remove these three lines (or set them back to the defaults) and restart.
- **Re-enrollment:** every candidate enrolled under the other model is reported as not enrolled, and must enroll
  again. References last at most `VOICE_REFERENCE_TTL_SECONDS` (24 h), so switching between exam days avoids any
  impact.
- **Retune these settings too:**
  - `VOICE_CONSISTENCY_MIN` (0.23) was tuned on CAM++ similarities. It must be retuned for ERes2Net, or set to -1
    while testing.
  - The thresholds above come from LibriSpeech. Recheck them on the real labelled set (section 9).
- The model id is logged as `campplus-voxceleb-en:sha256-<hash>` whatever the file is. The hash makes it unique, so the safeguard works, but the label is misleading for another model. Renaming it is a small follow-up.
- **If the ERes2Net file is missing or fails to load,** the service behaves as it does today when the speaker model
  fails: `/health` reports it, and verification returns 503. It does not silently fall back to another model,
  because mixing models would make every score meaningless. Fallback is a deliberate configuration change.

## 8. Why the real logs look worse than these numbers

Out of 133 logged verifications, only 9% were matches. LibriSpeech results for CAM++ are 95% genuine matches. The
gap is mostly not the embedding model:

- **29% of the logged verifications are `multiple_speakers`, and 15% are `insufficient_speech`.** These are decided
  before any embedding is compared.
- Most inconclusive verdicts had only 1.5-3 s of usable voice. In this evaluation, even 1.5 s clips are inconclusive
  12% of the time.
- **Browser audio processing:** echo cancellation, noise suppression and automatic gain control are on for both
  enrollment and exam (`micAudioProcessing`). They can change the voice's spectrum differently from moment to
  moment. Worth testing with `VITE_MIC_AUDIO_PROCESSING=false` on the same machine. No frontend change was made.
- Similarities of 0.00-0.52 for what was probably the same person suggest a mismatch between the enrollment and
  exam conditions: a different microphone, room or processing. A different embedding model would not fix that.

## 9. Gaps and next steps

1. **Collect a small labelled real-world set:** about 20 people, each with one enrollment and 10 exam-style clips,
   recorded through the actual exam page.
   - Include Indian-accented English and at least two other languages, because candidates speak several.
   - Add some clips with a second person talking.
   - This set alone can confirm the ERes2Net switch, the thresholds, and a sherpa diarization switch.
2. **Multilingual check:** LibriSpeech is English-only, and accents and languages are not covered here. Kathbath
   (12 Indian languages, CC BY 4.0) is a candidate public test set. Check its terms before use.
3. **Finish the stopped runs** if wanted: WeSpeaker ResNet34/221/293, CAM++-LM and ERes2Net-Large, all ONNX and
   already downloaded. TitaNet only after legal review.
4. **Legal review of VoxCeleb-trained weights** (section 4). This applies equally to the current system.
5. **Calibrate `VOICE_CONSISTENCY_MIN`** for any new model.

## 10. Real exam session, labelled by the candidate (2026-12-09)

The session is `ses_01M9CH360WFXYCGBV9DHXC0NJN`: 51 clips recorded through the exam page with the laptop's built-in
microphone. The candidate labelled them:

| Events | What was recorded |
|---|---|
| 1-7 | the enrolled candidate alone |
| 8-16 | the candidate saying short words |
| 17-23 | the candidate with background noise |
| 24-33 | another person alone |
| 35-51 | more than one voice |

Event 34 was not labelled and is skipped. Enrollment audio is not stored, so the reference voice is the candidate's
single voice from events 1, 2 and 4 (16.9 s), which are then left out of the tests. Every clip went through the
service's own `analyse_voice()` and `_decide()`, with the current diarization and each model's thresholds.

Reproduce with:

```
python -m scripts.speaker_eval.real_session --labels eval-data/real/ses_01M9CH360WFXYCGBV9DHXC0NJN.json
```

Labels and results are in `eval-data/real/`, which is git-ignored because it holds personal voice data.

### 10.1 Speaker embedding: CAM++ separates the voices cleanly; ERes2Net brings no gain

| | CAM++ (current) | ERes2Net |
|---|---|---|
| Candidate alone (17 usable clips): similarity range | 0.54 - 0.78 | 0.58 - 0.78 |
| Other person (8 usable clips): similarity range | -0.09 - 0.07 | -0.02 - 0.14 |
| Candidate judged a match | 17 / 17 | 17 / 17 |
| Other person judged a mismatch (or inconclusive when < 3 s) | 8 / 8 | 8 / 8 |
| Multi-voice clips (10 that diarization took for one voice) judged a **match (Valid)** | **1** | **5** |

- **Both models separate the candidate from the other person by a wide margin.** The worst candidate clip scored
  0.54, against 0.07 for the best impostor clip.
- **The embedding model is not the problem in this session.**
- **ERes2Net is worse where it matters for proctoring.** On clips with two voices, its similarity to the
  candidate stays higher: events 37, 47, 49 and 50 became "match", where CAM++ said mismatch or needs review. That
  would mark mixed-voice clips Valid. **Do not switch to ERes2Net.**
- **The WeSpeaker ONNX models score the other person at 0.72-0.89** and the candidate at 0.80-0.98 through
  sherpa-onnx. The gap is too small to be usable. Their scores look wrong on CPU features as fed here, most likely
  a feature-normalisation mismatch with sherpa-onnx's extractor. Not usable as is.
- CAM++ zh-en separates the voices (0.65-0.84 against 0.00-0.20), but it is not better than CAM++.

### 10.2 Diarization: the main weakness is missed second voices

Speech-bearing clips per label, and how many were flagged as more than one voice:

| | Current pipeline | sherpa-onnx (segmentation-3.0 ONNX) |
|---|---|---|
| Candidate alone or other person alone (27 clips): **falsely** flagged | 2 (events 10, 14) | 3 (events 10, 14, 22) |
| More than one voice (15 clips): flagged | **5** | **10** |

- **On real audio, the current pipeline caught only 5 of the 15 multi-voice clips.** It treated the other 10 as one
  voice. Of those 10:
  - 5 became "does not match" (the mix sounds more like the other person);
  - 4 became "needs review", mainly through the consistency check;
  - event 51 became **Valid**.

  This is the behaviour reported: "it flags them as does not match instead of multiple voices".
- **sherpa-onnx caught twice as many (10 of 15)**, with one extra false flag (event 22, candidate with background
  noise). This is the opposite of the synthetic test in 6.2, where its false flags weighed more. Real data favours
  it.
- **Events 10 and 14** (the candidate saying short words) are flagged by *both* systems. Both see overlapping speech
  (0.5 s and 1.1 s) in clips with only about 2 s of speech. Both systems use the same segmentation model, so the
  error is in Segmentation 3.0 itself on very short clips, not in clustering. Listening to these two clips is the
  first step: background speech, echo or a TV would explain it.

### 10.3 What this changes

1. **Keep CAM++.** Real data shows no gain from ERes2Net and a real risk on mixed voices.
2. **Diarization is now the component to improve.** sherpa-onnx detected twice as many second voices on this
   session at about one tenth of the cost. Before switching:
   - record 2-3 more labelled sessions with different second speakers, microphones and rooms, to confirm the gain
     and measure false flags;
   - then either replace the pipeline, or run sherpa as a second opinion: flag `multiple_speakers` if either system
     hears two voices.
   - The second-opinion option catches more but adds false flags. It must be decided on the false-flag rate from
     those sessions.
3. **Single session, one other person, one microphone.** These numbers are indicative, not final. The tooling is now
   in place: label a session the same way, run the command above, and the results are directly comparable.

## 11. Second real session and the changes made (2026-12-09)

**Data.** Session `ses_01M9CKMT9ZHK9GD07PASW130N2` (77 clips) was labelled the same way:

| Events | What was recorded |
|---|---|
| 1-12 | candidate alone |
| 14-26 | candidate saying short words |
| 28 and 58-77 | more than one voice |
| 30-43 | another person alone |
| 44-57 | candidate with background noise |

Events 13, 27 and 29 are unlabelled and skipped. Together with section 10 there are **118 labelled clips**. The
candidate was told that a second voice in a real exam may last only 1-3 s.

**Changes made (default configuration):**

1. **`VOICE_CONSISTENCY_MIN` 0.23 -> 0.19.**
   - On the two sessions, single-voice clips had a consistency of 0.19-0.55; multi-voice clips had 0.07-0.41.
   - At 0.23, three of the candidate's own clips went to "needs review"; at 0.19, none do.
2. **Second-voice check before a match** (`app/core/second_voice.py`, `SECOND_VOICE_ENABLED`, default on).
   - It uses sherpa-onnx with the segmentation-3.0 ONNX export (MIT; fetched and SHA-256-checked by
     `scripts/fetch_models.py`).
   - If it hears more than one voice in a clip that would otherwise be a match, the clip becomes "needs review"
     (`inconclusive`). It never makes a clip Invalid on its own.
   - It runs only for would-be matches, at about 0.1 s per clip.
   - If the model is missing, fails to load or fails on a clip, verification carries on exactly as before.
3. **Mismatch rule uses real speech.** The "at least 3 s before calling a mismatch" rule now uses the smaller of
   the diarized voice length and the speech Silero VAD heard.
   - This was meant for event 47 of the second session: the candidate with noise, similarity 0.27, called a
     mismatch.
   - It does **not** fix that clip. The exam page's "speech 1.7 s" comes from the browser's detector; the
     service's Silero VAD heard 3.4 s, because it counts the noise as speech too.
   - The rule is kept because it is correct in general, but on this data it changed nothing.

**End-to-end replay** (`python -m scripts.speaker_eval.replay_verify --labels <both label files>`):

- The service's real `/voice/verify` code runs on every labelled clip in recording order, with each session's
  reference voice taken from its first clips of the candidate alone.
- The "before" configuration reproduces the earlier settings.

| | Before | After |
|---|---|---|
| Candidate's own clips (56): valid / review / invalid / not verified | 43 / 3 / 4 / 6 | 43 / 3 / 4 / 6 |
| Other person (24): invalid / review / not verified | 16 / 2 / 6 | 16 / 2 / 6 |
| Multi-voice clips (38): **valid** / review / invalid / not verified | **5** / 9 / 18 / 6 | **3** / 11 / 18 / 6 |

Clips that changed:

- **Candidate, now matched:** session 2 events 8 and 52 (consistency check no longer fires).
- **Candidate, now needs review:** session 1 event 22 and session 2 event 23 (the second-voice check heard two
  voices).
- **Multi-voice, now needs review instead of Valid:** session 2 events 69 and 77.

So the candidate's own clips are no worse off, and two mixed-voice clips no longer pass as Valid.

**What is still wrong, and why:**

- **3 multi-voice clips are still Valid** (session 1 event 51; session 2 events 65 and 76). Neither diarization
  system nor the consistency check hears a second voice in them. They should be listened to: if the second voice is
  very quiet or under 1 s, no model here will catch it reliably.
- **6 multi-voice clips are "not verified"** and **several are short `part 2` fragments** (1.3-2.6 s of voice). These
  are the tails of longer recordings, with too little speech to judge either way.
- **The candidate's clips 10 and 14 (session 1) and 50 (session 2) are still flagged as multiple speakers.** The main
  pipeline hears 0.5-1.3 s of overlapping speech in them. Both systems share the segmentation model, so the cause is
  in that model or the audio. Listening to them is the next step.
- **Event 47 (session 2) is still a mismatch** (similarity 0.27, against the "clearly different" threshold of
  0.319). The other person scored at most 0.23 in this session, so a threshold of about 0.25 would have spared it.
  That is one clip, and changing the threshold also changes the LibriSpeech error rates, so it is left for more
  data.
- **Short second voices (1-3 s):**
  - On synthetic clips, the main pipeline found a 1 s second voice in 5% of cases; sherpa found it in 80%.
  - In the real sessions, sherpa heard a second voice in 21 of 38 multi-voice clips, against 12 for the main
    pipeline.
  - The second-voice check therefore covers the main pipeline's blind spot, but only as "needs review".
