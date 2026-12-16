# Whisper repetition loops on the GPU (`media-index#17`)

LibriSpeech test-clean, the 200 utterances of the `#3` bakeoff (4090 reference words; one error = 0.024 pp WER). Every configuration runs CUDA float16 through the production `FasterWhisperAsrBackend.transcribe` (word timestamps, VAD filter), once per seed (0, 1, 2). WER uses the `#3` normalizer. A loop, on words with quote marks stripped from their ends, is a word 4-gram repeated in the hypothesis more often than in the reference (`repeat`), a hypothesis at least max(5, ⌈25%⌉ of the reference) words too long (`runaway`), or at least 3 words after the end of the reference (`appended`). Short appends are 1 or 2 such words, below the loop rule.

**Bar:** in every seed, all utterances scored, at most 139 errors (`asr-small-cpu-int8`, WER 3.40%), no loops, and all word timestamps monotonic and in range.

| Configuration | WER % mean [min, max] | ΔWER pp vs `asr-small-cpu-int8` [95% CI] | ΔWER pp vs `asr-small-cuda-float16` [95% CI] | Loops per seed | Short appends per seed | Sampled utterances per seed | Quote-aware WER % | WER % without loops | RTF | Peak VRAM MiB | Meets bar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `large-v3-turbo-cuda-float16-cpt0-hst2` | **2.09** [2.08, 2.10] | -1.30 [-2.05, -0.66] | -1.06 [-1.56, -0.57] | 0 / 0 / 0 | 2 / 2 / 1 | 1 / 1 / 0 | 1.97 | 2.09 | 0.0152 (1/3*) | 2720 | yes |
| `large-v3-turbo-cuda-float16-cpt1-hstnone` | **2.10** [2.10, 2.10] | -1.30 [-2.04, -0.65] | -1.05 [-1.56, -0.56] | 0 / 0 / 0 | 2 / 2 / 2 | 1 / 1 / 1 | 1.98 | 2.10 | 0.0152 (1/3*) | 2720 | yes |
| `large-v3-turbo-cuda-float16-cpt1-hst2` | **2.10** [2.10, 2.10] | -1.30 [-2.04, -0.65] | -1.05 [-1.56, -0.56] | 0 / 0 / 0 | 2 / 2 / 2 | 1 / 1 / 1 | 1.98 | 2.10 | 0.0157 (1/3*) | 2720 | yes |
| `large-v3-turbo-cuda-float16-cpt0-hstnone` | **2.14** [2.10, 2.22] | -1.26 [-2.01, -0.60] | -1.01 [-1.54, -0.51] | 0 / 0 / 1 | 2 / 2 / 1 | 1 / 1 / 1 | 2.02 | 2.10 | 0.0153 (1/3*) | 2720 | no |
| `large-v3-cuda-float16-cpt0-hstnone` | **4.06** [4.06, 4.06] | +0.66 [-0.29, +1.53] | +0.90 [+0.19, +1.63] | 10 / 10 / 10 | 27 / 27 / 27 | 0 / 0 / 0 | 3.62 | 3.31 | 0.0332 (1/3*) | 4576 | no |
| `large-v3-cuda-float16-cpt0-hst2` | **4.06** [4.06, 4.06] | +0.66 [-0.29, +1.53] | +0.90 [+0.19, +1.63] | 10 / 10 / 10 | 27 / 27 / 27 | 0 / 0 / 0 | 3.62 | 3.31 | 0.0323 (1/3*) | 4576 | no |
| `large-v3-cuda-float16-cpt1-hstnone` | **9.89** [9.36, 10.51] | +6.50 [+3.18, +10.22] | +6.74 [+3.49, +10.38] | 13 / 14 / 15 | 31 / 30 / 30 | 9 / 9 / 10 | 9.45 | 3.48 | 0.0382 (3/3*) | 5664 | no |
| `large-v3-cuda-float16-cpt1-hst2` | **9.89** [9.36, 10.51] | +6.50 [+3.18, +10.22] | +6.74 [+3.49, +10.38] | 13 / 14 / 15 | 31 / 30 / 30 | 9 / 9 / 10 | 9.45 | 3.48 | 0.0378 (2/3*) | 5664 | no |

Means and ranges are over seeds. CIs are paired bootstraps over utterances (10,000 resamples) of per-utterance errors averaged over seeds, against one unseeded `#3` run; they are descriptive, not adjusted for eight configurations, and ignore that utterances share speakers. RTF excludes the first utterance (CUDA warm-up) and is one pass per seed, descriptive only. Sampled utterances have a kept segment decoded at temperature > 0; a sampled window whose text faster-whisper drops is not seen. (k/n*) marks how many seeds ran while another process held over 1024 MiB of the GPU.

`#3` runs rescored with the same rules (one unseeded run each):

| Run | WER % | Loops | Short appends | Quote-aware WER % | WER % without loops | RTF |
|---|---:|---:|---:|---:|---:|---:|
| `asr-small-cpu-int8` | 3.40 | 1 | 2 | 3.40 | 3.15 | 0.1577 |
| `asr-small-cuda-float16` | 3.15 | 0 | 1 | 3.15 | 3.15 | 0.0173 |
| `asr-large-v3-cuda-float16` | 9.63 | 14 | 31 | 9.19 | 3.49 | 0.0389 |

## Outcome

Meets the bar: `large-v3-turbo-cuda-float16-cpt1-hstnone`, `large-v3-turbo-cuda-float16-cpt1-hst2`, `large-v3-turbo-cuda-float16-cpt0-hst2`. Lowest mean WER on this set: `large-v3-turbo-cuda-float16-cpt0-hst2` (mean 85.67 errors vs 86.00 for the next passing configuration).
These configurations still re-decode 1 utterance(s) by sampling (librispeech:2961-960-0000), so no loop in 3 seeds does not rule one out under other seeds.

## Checks

- `large-v3-cuda-float16-cpt1-hstnone` seed 0: 13 loops; 190 of 191 utterances decoded at temperature 0 match the `#3` hypothesis exactly.
- `large-v3-cuda-float16-cpt1-hstnone` seed 1: 14 loops; 190 of 191 utterances decoded at temperature 0 match the `#3` hypothesis exactly.
- `large-v3-cuda-float16-cpt1-hstnone` seed 2: 15 loops; 190 of 190 utterances decoded at temperature 0 match the `#3` hypothesis exactly.
- `large-v3-cuda-float16-cpt1-hstnone`: 4 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 1 / 1 / 1.
- `large-v3-cuda-float16-cpt1-hst2`: 4 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 1 / 1 / 1.
- `large-v3-cuda-float16-cpt0-hstnone`: 0 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 1 / 1 / 1.
- `large-v3-cuda-float16-cpt0-hst2`: 0 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 1 / 1 / 1.
- `large-v3-turbo-cuda-float16-cpt1-hstnone`: 0 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 2 / 2 / 2.
- `large-v3-turbo-cuda-float16-cpt1-hst2`: 0 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 2 / 2 / 2.
- `large-v3-turbo-cuda-float16-cpt0-hstnone`: 1 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 2 / 2 / 2.
- `large-v3-turbo-cuda-float16-cpt0-hst2`: 1 hypotheses differ across seeds, 0 of them with no sampled segment; hypotheses with digits per seed: 2 / 2 / 2.
- `large-v3-cuda-float16-cpt1-hst2` vs `large-v3-cuda-float16-cpt1-hstnone` seed 0: 0 hypotheses differ.
- `large-v3-cuda-float16-cpt1-hst2` vs `large-v3-cuda-float16-cpt1-hstnone` seed 1: 0 hypotheses differ.
- `large-v3-cuda-float16-cpt1-hst2` vs `large-v3-cuda-float16-cpt1-hstnone` seed 2: 0 hypotheses differ.
- `large-v3-cuda-float16-cpt0-hst2` vs `large-v3-cuda-float16-cpt0-hstnone` seed 0: 0 hypotheses differ.
- `large-v3-cuda-float16-cpt0-hst2` vs `large-v3-cuda-float16-cpt0-hstnone` seed 1: 0 hypotheses differ.
- `large-v3-cuda-float16-cpt0-hst2` vs `large-v3-cuda-float16-cpt0-hstnone` seed 2: 0 hypotheses differ.
- `large-v3-turbo-cuda-float16-cpt1-hst2` vs `large-v3-turbo-cuda-float16-cpt1-hstnone` seed 0: 0 hypotheses differ.
- `large-v3-turbo-cuda-float16-cpt1-hst2` vs `large-v3-turbo-cuda-float16-cpt1-hstnone` seed 1: 0 hypotheses differ.
- `large-v3-turbo-cuda-float16-cpt1-hst2` vs `large-v3-turbo-cuda-float16-cpt1-hstnone` seed 2: 0 hypotheses differ.
- `large-v3-turbo-cuda-float16-cpt0-hst2` vs `large-v3-turbo-cuda-float16-cpt0-hstnone` seed 0: 0 hypotheses differ.
- `large-v3-turbo-cuda-float16-cpt0-hst2` vs `large-v3-turbo-cuda-float16-cpt0-hstnone` seed 1: 0 hypotheses differ.
- `large-v3-turbo-cuda-float16-cpt0-hst2` vs `large-v3-turbo-cuda-float16-cpt0-hstnone` seed 2: 1 hypotheses differ.

## Looping utterances

One row per configuration, utterance and rule; the hypothesis is from the first listed seed.

| Run | Seeds | Utterance | Rule | Hypothesis tail |
|---|---|---|---|---|
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:61-70970-0038 | repeat, runaway, appended | …forest and that geoffrey for the time was hiding in the forest |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:3729-6852-0045 | repeat, runaway, appended | …at least twenty cats with which he would amuse himself all day |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:2961-960-0000 | repeat, runaway, appended | …and is dreaming of geometrical figures lost in a flux of sense |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:4970-29095-0026 | repeat, runaway, appended | …i can see the trees and hear the stir of the leaves |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:4077-13751-0006 | repeat, runaway, appended | …there established and that the work of proselytizing should be there established |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:7021-85628-0013 | repeat, runaway, appended | …on any condition and he would not give up on any condition |
| `large-v3-cuda-float16-cpt1-hstnone` | 0 | librispeech:2961-960-0013 | repeat, runaway, appended | …and also the relationship of god and the world continued to change. |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:5639-40744-0022 | repeat, runaway, appended | …the Holy Spirit and the Holy Spirit and the Holy Spirit and |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:2961-960-0005 | repeat, runaway, appended | …the contemporary history of thought and by the contemporary history of thought. |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:1188-133604-0016 | repeat, runaway, appended | …and that in fact you are producing jeweller's work rather than pictures |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:5683-32865-0012 | repeat, runaway, appended | …more he handed it very innocently back to mrs dorothy only remarking |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:6829-68771-0029 | repeat, runaway, appended | …surpassed her in natural charm and seemed well aware of the fact |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:121-127105-0024 | repeat, runaway, appended | …read to our hushed little circle on the night of the fourth |
| `large-v3-cuda-float16-cpt1-hstnone` | 1, 2 | librispeech:2961-960-0013 | runaway, appended | …same way that the relationship between god and the world was different. |
| `large-v3-cuda-float16-cpt1-hstnone` | 1 | librispeech:4992-23283-0004 | runaway, appended | …been in this particular incoherent and unaccountable For more information visit www.fema.org |
| `large-v3-cuda-float16-cpt1-hstnone` | 2 | librispeech:908-31957-0004 | repeat, runaway, appended | …on a new range of walls and floors another home than this |
| `large-v3-cuda-float16-cpt1-hstnone` | 2 | librispeech:4970-29093-0004 | appended | …unable to decide exactly what it should be © transcript Emily Beynon |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:61-70970-0038 | repeat, runaway, appended | …forest and that geoffrey for the time was hiding in the forest |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:3729-6852-0045 | repeat, runaway, appended | …at least twenty cats with which he would amuse himself all day |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:2961-960-0000 | repeat, runaway, appended | …and is dreaming of geometrical figures lost in a flux of sense |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:4970-29095-0026 | repeat, runaway, appended | …i can see the trees and hear the stir of the leaves |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:4077-13751-0006 | repeat, runaway, appended | …there established and that the work of proselytizing should be there established |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:7021-85628-0013 | repeat, runaway, appended | …on any condition and he would not give up on any condition |
| `large-v3-cuda-float16-cpt1-hst2` | 0 | librispeech:2961-960-0013 | repeat, runaway, appended | …and also the relationship of god and the world continued to change. |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:5639-40744-0022 | repeat, runaway, appended | …the Holy Spirit and the Holy Spirit and the Holy Spirit and |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:2961-960-0005 | repeat, runaway, appended | …the contemporary history of thought and by the contemporary history of thought. |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:1188-133604-0016 | repeat, runaway, appended | …and that in fact you are producing jeweller's work rather than pictures |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:5683-32865-0012 | repeat, runaway, appended | …more he handed it very innocently back to mrs dorothy only remarking |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:6829-68771-0029 | repeat, runaway, appended | …surpassed her in natural charm and seemed well aware of the fact |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:121-127105-0024 | repeat, runaway, appended | …read to our hushed little circle on the night of the fourth |
| `large-v3-cuda-float16-cpt1-hst2` | 1, 2 | librispeech:2961-960-0013 | runaway, appended | …same way that the relationship between god and the world was different. |
| `large-v3-cuda-float16-cpt1-hst2` | 1 | librispeech:4992-23283-0004 | runaway, appended | …been in this particular incoherent and unaccountable For more information visit www.fema.org |
| `large-v3-cuda-float16-cpt1-hst2` | 2 | librispeech:908-31957-0004 | repeat, runaway, appended | …on a new range of walls and floors another home than this |
| `large-v3-cuda-float16-cpt1-hst2` | 2 | librispeech:4970-29093-0004 | appended | …unable to decide exactly what it should be © transcript Emily Beynon |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:6829-68771-0011 | appended | …dainty but substantial repast was to be served Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:6829-68771-0030 | appended | …but rather one of well-bred composure and calm reliance Thanks for watching. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:1320-122617-0028 | appended | …faith in the lord even in the greatest straits Thanks for watching! |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:4970-29093-0004 | appended | …unable to decide exactly what it should be Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:4970-29095-0018 | appended | …in it for the accommodation of any body Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:3575-170457-0043 | appended | …silent and may be all for the best Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:2300-131720-0001 | appended | …and dwellings in the vicinity of holborn viaduct We'll be right back. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:5639-40744-0041 | appended | …not doubt since it was authenticated by his parents Thanks for watching! |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:5683-32865-0012 | appended | …very innocently back to mrs dorothy only remarking Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:121-127105-0024 | appended | …little circle on the night of the fourth Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:6829-68771-0011 | appended | …dainty but substantial repast was to be served Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:6829-68771-0030 | appended | …but rather one of well-bred composure and calm reliance Thanks for watching. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:1320-122617-0028 | appended | …faith in the lord even in the greatest straits Thanks for watching! |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:4970-29093-0004 | appended | …unable to decide exactly what it should be Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:4970-29095-0018 | appended | …in it for the accommodation of any body Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:3575-170457-0043 | appended | …silent and may be all for the best Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:2300-131720-0001 | appended | …and dwellings in the vicinity of holborn viaduct We'll be right back. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:5639-40744-0041 | appended | …not doubt since it was authenticated by his parents Thanks for watching! |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:5683-32865-0012 | appended | …very innocently back to mrs dorothy only remarking Thank you for watching. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:121-127105-0024 | appended | …little circle on the night of the fourth Thank you for watching. |
| `large-v3-turbo-cuda-float16-cpt0-hstnone` | 2 | librispeech:2961-960-0000 | appended | …lost in a flux of sense We'll see you next time. Thanks. |
| `asr-small-cpu-int8` (#3) | — | librispeech:4077-13754-0015 | repeat, appended | …property. The Church was disincorporated, and its property both real and personal. |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:61-70970-0038 | repeat, runaway, appended | …forest and that geoffrey for the time was hiding in the forest |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:3729-6852-0045 | repeat, runaway, appended | …at least twenty cats with which he would amuse himself all day |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:2961-960-0000 | repeat, runaway, appended | …and is dreaming of geometrical figures lost in a flux of sense |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:4970-29095-0026 | repeat, runaway, appended | …i can see the trees and hear the stir of the leaves |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:4077-13751-0006 | repeat, runaway, appended | …there established and that the work of proselytizing should be there established |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:7021-85628-0013 | repeat, runaway, appended | …on any condition and he would not give up on any condition |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:2961-960-0013 | repeat, runaway, appended | …world was differently conceived by him at different times of his life |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:5639-40744-0022 | repeat, runaway, appended | …the Holy Spirit and the Holy Spirit and the Holy Spirit and |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:2961-960-0005 | repeat, runaway, appended | …the contemporary history of thought and by the contemporary history of thought. |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:1188-133604-0016 | repeat, runaway, appended | …and that in fact you are producing jeweller's work rather than pictures |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:4970-29093-0004 | appended | …was unable to decide exactly what it should be To be continued... |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:5683-32865-0012 | repeat, runaway, appended | …more he handed it very innocently back to mrs dorothy only remarking |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:6829-68771-0029 | repeat, runaway, appended | …surpassed her in natural charm and seemed well aware of the fact |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:121-127105-0024 | repeat, runaway, appended | …read to our hushed little circle on the night of the fourth |

## Unflagged utterances above 20% WER (possible misses)

| Run | Seeds | Utterance | WER | Hypothesis |
|---|---|---|---:|---|
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:121-121726-0005 | 0.67 | hedge offense |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:7021-85628-0017 | 0.40 | "'So it is,' said Anders. |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.38 | "'Stuff it into you,' his belly counseled him. |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:8555-284449-0009 | 0.33 | "'You are, mate,' replied the sailor. |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:1580-141084-0005 | 0.33 | "'That is very important,' said Holmes. |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:5683-32865-0014 | 0.29 | "'He's not a man for country quarters.' |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:5142-33396-0035 | 0.33 | "'Did you ever have such a lordly guest before?' "'I went on.' |
| `large-v3-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:5683-32865-0001 | 0.40 | "'said Lord Shelford, addressing me. |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:121-121726-0005 | 0.67 | hedge offense |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:7021-85628-0017 | 0.40 | "'So it is,' said Anders. |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.38 | "'Stuff it into you,' his belly counseled him. |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:8555-284449-0009 | 0.33 | "'You are, mate,' replied the sailor. |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:1580-141084-0005 | 0.33 | "'That is very important,' said Holmes. |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:5683-32865-0014 | 0.29 | "'He's not a man for country quarters.' |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:5142-33396-0035 | 0.33 | "'Did you ever have such a lordly guest before?' "'I went on.' |
| `large-v3-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:5683-32865-0001 | 0.40 | "'said Lord Shelford, addressing me. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:121-121726-0005 | 0.67 | hedge offense |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:7021-85628-0017 | 0.40 | "'So it is,' said Anders. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.38 | "'Stuff it into you,' his belly counseled him. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:8555-284449-0009 | 0.33 | "'You are, mate,' replied the sailor. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:1580-141084-0005 | 0.33 | "'That is very important,' said Holmes. |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:5683-32865-0014 | 0.29 | "'He's not a man for country quarters.' |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:5142-33396-0035 | 0.33 | "'Did you ever have such a lordly guest before?' "'I went on.' |
| `large-v3-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:5683-32865-0001 | 0.40 | "'said Lord Shelford, addressing me. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:121-121726-0005 | 0.67 | hedge offense |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:7021-85628-0017 | 0.40 | "'So it is,' said Anders. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.38 | "'Stuff it into you,' his belly counseled him. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:8555-284449-0009 | 0.33 | "'You are, mate,' replied the sailor. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:1580-141084-0005 | 0.33 | "'That is very important,' said Holmes. |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:5683-32865-0014 | 0.29 | "'He's not a man for country quarters.' |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:5142-33396-0035 | 0.33 | "'Did you ever have such a lordly guest before?' "'I went on.' |
| `large-v3-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:5683-32865-0001 | 0.40 | "'said Lord Shelford, addressing me. |
| `large-v3-turbo-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:8463-294825-0018 | 0.33 | meter, roughly 1 yard 3 inches. |
| `large-v3-turbo-cuda-float16-cpt1-hstnone` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.25 | "'Stuff it into you,' his belly counselled him. |
| `large-v3-turbo-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:8463-294825-0018 | 0.33 | meter, roughly 1 yard 3 inches. |
| `large-v3-turbo-cuda-float16-cpt1-hst2` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.25 | "'Stuff it into you,' his belly counselled him. |
| `large-v3-turbo-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:8463-294825-0018 | 0.33 | meter, roughly 1 yard 3 inches. |
| `large-v3-turbo-cuda-float16-cpt0-hstnone` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.25 | "'Stuff it into you,' his belly counselled him. |
| `large-v3-turbo-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:8463-294825-0018 | 0.33 | meter, roughly 1 yard 3 inches. |
| `large-v3-turbo-cuda-float16-cpt0-hst2` | 0, 1, 2 | librispeech:1089-134686-0001 | 0.25 | "'Stuff it into you,' his belly counselled him. |
| `asr-small-cpu-int8` (#3) | — | librispeech:5142-33396-0027 | 0.22 | He acts as though he's not expected us. |
| `asr-small-cpu-int8` (#3) | — | librispeech:1580-141084-0005 | 0.33 | That is very important in homes. |
| `asr-small-cpu-int8` (#3) | — | librispeech:2094-142345-0028 | 0.25 | No, no, no, Tottie, get her feet wet," said Mrs. Poiser, carrying away her iron. |
| `asr-small-cpu-int8` (#3) | — | librispeech:237-134493-0010 | 0.29 | I never see loose side over here. |
| `asr-small-cuda-float16` (#3) | — | librispeech:8463-294825-0018 | 0.33 | Meter, roughly 1 yard, 3 inches. |
| `asr-small-cuda-float16` (#3) | — | librispeech:5142-33396-0027 | 0.22 | He acts as though he's not expected us. |
| `asr-small-cuda-float16` (#3) | — | librispeech:1580-141084-0005 | 0.33 | That is very important in homes. |
| `asr-small-cuda-float16` (#3) | — | librispeech:2094-142345-0028 | 0.25 | No, no, no, Tottie, get her feet wet," said Mrs. Poiser, carrying away her iron. |
| `asr-small-cuda-float16` (#3) | — | librispeech:237-134493-0010 | 0.29 | I never see loose side over here. |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:121-121726-0005 | 0.67 | hedge offense |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:7021-85628-0017 | 0.40 | "'So it is,' said Anders. |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:1089-134686-0001 | 0.38 | "'Stuff it into you,' his belly counseled him. |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:8555-284449-0009 | 0.33 | "'You are, mate,' replied the sailor. |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:1580-141084-0005 | 0.33 | "'That is very important,' said Holmes. |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:5683-32865-0014 | 0.29 | "'He's not a man for country quarters.' |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:5142-33396-0035 | 0.33 | "'Did you ever have such a lordly guest before?' "'I went on.' |
| `asr-large-v3-cuda-float16` (#3) | — | librispeech:5683-32865-0001 | 0.40 | "'said Lord Shelford, addressing me. |
