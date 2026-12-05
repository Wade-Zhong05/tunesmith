# tunesmith

tunesmith writes original music from a short English description. A fine-tuned
Qwen2.5-0.5B reads the request, and Transformers trained from scratch on MidiCaps
(Melechovsky et al., ISMIR 2024) and fine-tuned on human-written PDMX scores (Long et al.,
ICASSP 2025) compose a melody or a small band arrangement as MIDI, played back in the
browser. The project asks how closely such a two-stage text-to-music system, the design
of MuseCoco (Lu et al., 2023) and an alternative to end-to-end Text2midi (Bhandari et al.,
AAAI 2025), can follow the key, meter, instruments and mood that a user asks for.

## What it Does

You type something like "a gentle piano waltz in A minor, slow and a little sad". A
LoRA-tuned Qwen2.5-0.5B turns it into attributes (key, tempo, meter, instruments, drums,
mood, genre, length), and a decoder-only Transformer writes REMI music tokens conditioned
on them: either one melody line or up to four instruments plus drums. The composers learn
from 168K MidiCaps files first and are then fine-tuned on 10K rated public-domain scores
from PDMX, which made them follow the requested key more closely. A token grammar
keeps every output valid, and classifier-free guidance and an in-key bias make the music
follow the request more closely. The web app shows what it understood, lets you change
it and pick which trained model writes the piece, plays the result on a piano roll and
gives you the MIDI file. An experimental
diffusion model (a U-Net over 8-bar piano rolls) can also rewrite chosen bars of a piece.
Each part is compared with baselines: keyword rules and zero/few-shot prompting for the
parser, and random, bigram and GRU composers for the music.

![The tunesmith web page: a description, the model picker and a band piece on the piano roll](docs/figures/app.png)

## Quick Start

On Windows, double-click `start_tunesmith.bat`. It installs pixi and the environment,
downloads the models on the first run and opens the app in the browser. Elsewhere:

```bash
pixi install
pixi run download-models --all   # trained models, Qwen base model, SoundFont
pixi run app                     # automatic GPU/CPU, http://127.0.0.1:8000
```

The app checks whether CUDA actually works and uses the GPU when it can. If the current
environment has CPU-only PyTorch, it prepares and switches to the CUDA environment;
if GPU setup or the CUDA check fails, it starts on the CPU. Use `pixi run app --device cpu`
to force CPU mode. An NVIDIA GPU with a compatible driver is required for CUDA;
the CUDA toolkit is not needed. From the command line:

```bash
pixi run generate "a gentle piano waltz in A minor, slow" --n 2
pixi run generate "an upbeat pop song with piano, electric guitar and bass, with drums" --mode ensemble
```

Training and evaluation are covered in [SETUP.md](SETUP.md).

The completed [self-assessment](docs/self_assessment.docx) is included in the repository.
Submit the editable Word file separately on Gradescope with the repository link.

## Video Links

- [Demo video (4 min 12 sec)](videos/demo.mp4)
- [Technical walkthrough (9 min 45 sec)](videos/walkthrough.mp4)

## Evaluation

Every composer generates through the same constrained decoder for 200 MidiCaps test
prompts (attributes from the metadata, seed 0, temperature 1.0, no top-p unless noted).
Key, meter, bar and instrument match measure whether a piece follows the request; note
density, repetition and empty bars measure whether it resembles real music. The metrics
are defined in [docs/architecture.md](docs/architecture.md#evaluation).

**Melody, 16 bars**

| System | key match | in-scale notes | pitch-class entropy | 4-gram repetition | notes / bar | empty bars | val. perplexity |
|---|---|---|---|---|---|---|---|
| real test melodies | 0.40 | 0.93 | 2.38 | 0.27 | 6.8 | 0.11 | — |
| uniform random | 0.02 | 0.62 | 3.41 | 0.00 | 3.1 | 0.03 | — |
| bigram | 0.08 | 0.67 | 3.27 | 0.00 | 2.4 | 0.12 | 12.58 |
| GRU (24.4M) | 0.29 | 0.92 | 2.36 | 0.17 | 5.1 | 0.14 | 2.33 |
| GRU, guidance 1.5 | 0.45 | 0.96 | 2.37 | 0.15 | 5.1 | 0.17 | 2.33 |
| Transformer (26.0M) | 0.32 | 0.92 | 2.36 | 0.29 | 4.7 | 0.18 | 2.13 |
| Transformer, guidance 1.5 | 0.50 | 0.96 | 2.37 | 0.24 | 4.4 | 0.22 | 2.13 |
| Transformer, guidance 1.5, key bias, rest limit (app) | 0.53 | 0.99 | 2.37 | 0.25 | 5.3 | 0.06 | 2.13 |
| same, temperature 0.9, top-p 0.92 | 0.42 | 1.00 | 1.83 | 0.75 | 7.1 | 0.02 | 2.13 |

At the same size and number of steps, the Transformer reaches lower perplexity than the
GRU and repeats motifs about as often as real melodies do (0.29 vs 0.27; GRU 0.17).
Guidance raises key match for both. Real melodies agree with their MidiCaps key label only
40% of the time, because the label describes the whole song, so this metric tops out
around 0.5. Two decoding fixes came from listening to the app. The rest limit (notes in
bar 1, at most one silent bar in a row) cuts empty bars from 0.22 to 0.06. The old web
defaults with top-p truncation made melodies monotonous (repetition 0.75), so the app now
samples without it. Both models were trained for 40,000 steps of 48 sequences on an RTX
4070 laptop GPU: 76 minutes for the Transformer, 5.1 hours for the GRU.

The current melody app also applies a soft phrase-repetition penalty: after two exact
occurrences, continuing a matching 4/8-note context or a consecutive 2-16-note
pitch/rhythm cycle is less likely.
This preserves initial motif repetition and leaves band accompaniment unchanged.
Set `defaults.melody_repetition_penalty` in `configs/app.yaml` to `0` to disable it.
The evaluation tables use the original decoder without this additional heuristic;
reducing exact loops alone does not establish better musical quality.

**Band, 8 bars**

| System | instrument recall | instrument precision | drums match | key match | notes per onset | notes / bar | 4-gram repetition | bars match | val. perplexity |
|---|---|---|---|---|---|---|---|---|---|
| real test windows | 1.00 | 1.00 | 1.00 | 0.52 | 2.85 | 22.8 | 0.20 | — | — |
| uniform random | 1.00 | 1.00 | 1.00 | 0.02 | 2.11 | 5.8 | 0.00 | 1.00 | — |
| bigram | 0.99 | 1.00 | 1.00 | 0.06 | 2.95 | 8.8 | 0.00 | 1.00 | 15.97 |
| Transformer (26.5M) | 0.98 | 1.00 | 0.995 | 0.50 | 2.97 | 22.5 | 0.13 | 0.99 | 1.72 |
| Transformer, guidance 1.5 | 1.00 | 1.00 | 1.00 | 0.60 | 2.84 | 21.8 | 0.14 | 1.00 | 1.72 |
| Transformer, guidance 1.5, no grammar | 1.00 | 0.97 | 1.00 | 0.62 | 2.84 | 21.3 | 0.12 | 0.75 | 1.72 |

With the grammar switched off, the model still plays the requested instruments and
follows the drums request, so it learned instrument control on its own. The grammar
mainly fixes the bar count (0.75 to 1.00). Density and polyphony match the real windows.
Training took 6.5 hours (40,000 steps, about three passes over 625M tokens).

**Fine-tuning on PDMX scores, and model size**

MidiCaps is mostly amateur internet MIDI with machine-made labels. The composers were
therefore fine-tuned on 10,266 rated, deduplicated public-domain scores from PDMX, whose
meter, tempo and instruments come from the score itself, mixed with 30% MidiCaps windows
so that drums and pop styles are not forgotten. All rows below use the same decoding
(guidance 1.5, key bias 1.0, rest limit) on 200 MidiCaps and 200 PDMX test prompts; "in key"
is the share of notes in the piece's detected key.

| Band model | val. loss, PDMX mix | key match, MidiCaps / PDMX | in key | 4-gram repetition | notes / bar | s / piece |
|---|---|---|---|---|---|---|
| real test windows | — | 0.52 / 0.96 | 0.93 / 0.92 | 0.20 / 0.20 | 22.8 / 15.0 | — |
| 26.5M, MidiCaps only | — | 0.68 / 0.65 | 0.97 / 0.96 | 0.15 / 0.15 | 22.5 / 12.7 | 1.0 |
| 26.5M, MidiCaps + PDMX | 0.511 | 0.77 / 0.76 | 0.98 / 0.98 | 0.12 / 0.16 | 23.6 / 12.5 | 1.0 |
| 26.5M, PDMX only | 0.638 | 0.66 / 0.67 | 0.98 / 0.97 | 0.07 / 0.11 | 24.1 / 13.6 | 1.0 |
| 87M, MidiCaps only | — | 0.69 / 0.75 | 0.97 / 0.97 | 0.11 / 0.15 | 22.3 / 12.5 | 2.0 |
| 87M, MidiCaps + PDMX | 0.519 | 0.77 / 0.82 | 0.98 / 0.97 | 0.12 / 0.20 | 23.3 / 14.3 | 2.0 |
| 87M, PDMX only | 0.616 | 0.63 / 0.79 | 0.97 / 0.98 | 0.09 / 0.14 | 24.5 / 13.6 | 2.0 |
| diffusion U-Net (26.6M) | — | 0.05 / 0.06 | 0.88 / 0.86 | 0.005 / 0.006 | 26.6 / 17.8 | 5.4 |
| diffusion U-Net with coordinate inputs (28.0M) | — | 0.07 / 0.06 | 0.89 / 0.86 | 0.009 / 0.005 | 30.3 / 21.4 | 7.5 |
| diffusion U-Net with key planes (28.0M) | — | 0.36 / 0.39 | 0.95 / 0.93 | 0.012 / 0.011 | 37.6 / 26.1 | 7.4 |

| Melody model | key match, MidiCaps / PDMX | in key | 4-gram repetition | empty bars |
|---|---|---|---|---|
| real test melodies | 0.40 / 0.99 | 0.94 / 0.94 | 0.27 / 0.27 | 0.11 / 0.04 |
| 26.0M, MidiCaps only | 0.53 / 0.49 | 0.97 / 0.96 | 0.25 / 0.16 | 0.06 / 0.03 |
| 26.0M, MidiCaps + PDMX | 0.68 / 0.80 | 0.98 / 0.98 | 0.30 / 0.24 | 0.05 / 0.02 |

Pretraining on MidiCaps matters most. Trained on the PDMX mixture alone, both band models
reach a validation loss about 0.1 higher and write far less repeated material. Fine-tuning
on PDMX raises key match by 0.07 to 0.31 for every model while instrument and drum control
stay at 1.00. With pretraining, the bigger model helps: the 87M model fits MidiCaps better
(validation loss 0.507 against 0.542) and after fine-tuning is the best on score-like
prompts, with the repetition of real scores, and level on MidiCaps prompts, at twice the
generation time. The app uses it on a GPU and the 26.5M model on a CPU. The models now use
fewer out-of-key notes than real music (0.98 against 0.93), so they play it safe. The
diffusion model follows the instruments but not the key and writes almost no repeated
material. Its convolutions could not tell one pitch or beat from another, so a second
version was given pitch and beat coordinate planes as extra inputs (CoordConv). It is no
better: the requested key still reaches the U-Net only as one global scale-and-shift
vector, and knowing which row is which pitch does not tell it which notes the key allows.
The third version therefore gets the requested key as two input planes aligned with the
pitch axis, the rows of the scale and of the tonic, as Polyffusion (Min et al., ISMIR 2023)
and cascaded whole-song diffusion (Wang et al., ICLR 2024) give their conditions to the
network as images. Started from the second version with the new input channels at zero,
it raises key match from 0.06 to 0.36 / 0.39. In the major-key pitch-class analysis,
about 96% of its notes fit the requested scale, compared with 57% for the coordinate
version. Scale adherence and detected-key match are different metrics.
Its pieces are still denser than real ones and repeat almost nothing, so the
Transformers stay the main composers and the diffusion model is the app's experiment.
These runs used an RTX A5000 on Duke CS OnDemand: the 87M pretraining took 6.9 hours,
each fine-tune under 40 minutes, the coordinate diffusion model 5.7 hours and the
key-plane version 2.8 hours.

![Validation loss during training: GRU vs Transformer, 26.5M vs 87M, fine-tuning vs training from scratch](docs/figures/training_curves.png)

The error analysis in [notebooks/analysis.ipynb](notebooks/analysis.ipynb) counts where each
model's notes fall relative to the requested tonic. The 87M Transformer keeps 98-99% of its
notes on the requested scale, with the tonic, third and fifth peaks of real music. The
second diffusion version spreads its notes evenly: 57% land on the scale for major
requests, which is chance (7 of 12 pitch classes), although 86% fit the key detected in its
own piece. With key planes, 96% do; the remaining gap is that it favours the second and
sixth degrees over the tonic triad, so the key finder often hears a neighbouring key.

![Key match by model, and where the notes fall relative to the requested tonic](docs/figures/error_analysis.png)

![One PDMX request (D major; cello, violin and strings) written by a person, by Grand and by the second and third diffusion versions; orange notes are outside the requested key](docs/figures/pianorolls.png)

The web app offers these models by name under the text box. The choice is remembered in
the browser, and the caption under the piano roll names the model that wrote the piece.

| Name in the app | Mode | Model |
|---|---|---|
| Cantabile | melody | 26.0M Transformer, MidiCaps + PDMX |
| Grand | band | 87M Transformer, MidiCaps + PDMX (default on a GPU) |
| Chamber | band | 26.5M Transformer, MidiCaps + PDMX (default on a CPU) |
| Canvas | band | diffusion U-Net with key planes, experimental (GPU only) |

The current [models-v3 release](https://github.com/Wade-Zhong05/tunesmith/releases/tag/models-v3)
contains `cantabile.pt`, `grand.pt`, `chamber.pt`, `canvas.pt`, and `parser-lora.zip`.
`pixi run download-models --all` installs these current models, the Qwen base model and
the SoundFont. The other models in the tables above (MidiCaps-only versions, the GRU,
the first two diffusion versions) remain in the historical
[models-v2 archive](https://github.com/Wade-Zhong05/tunesmith/releases/tag/models-v2).
Use `--with-training-runs` to additionally install archived models and logs for reproducing
the comparisons; they are not offered or used as fallbacks by the app.

**Parser** (1,500 test rows: 1,000 held-out MidiCaps captions, 500 template queries)

| Parser | field accuracy | exact match | exact match, captions | hallucination | instruments F1 | ms / query |
|---|---|---|---|---|---|---|
| keyword rules | 0.945 | 0.561 | 0.372 | 0.102 | 1.00* | 1.3 |
| Qwen2.5-0.5B, zero-shot | 0.519 | 0.000 | 0.000 | 0.667 | 0.30 | 392 |
| Qwen2.5-0.5B, five examples | 0.626 | 0.029 | 0.004 | 0.282 | 0.37 | 359 |
| Qwen2.5-0.5B + LoRA (r=16) | 0.953 | 0.755 | 0.632 | 0.016 | 1.00 | 646 |

\* The test labels were cleaned with the same keyword tables the rule parser uses, so the
rules get instruments right by construction and are favoured elsewhere too.

Prompting alone does not work at this model size. LoRA fine-tuning (8.8M trainable
parameters, 2.6 hours) makes the 0.5B model the most accurate parser, with almost no
invented fields, and the app uses it.

**Speed and reliability on a fresh machine**

`pixi run benchmark` sends requests to the app the way the web page does: every model in
the picker, six typical descriptions with one and two versions, 14 edge cases, four versions
on the largest model, and three concurrent requests. The repository was cloned on two
machines that had never run it, set up with the Quick Start commands, and benchmarked on
the CPU (results in [docs/results/benchmark/](docs/results/benchmark/)).

| | Windows laptop, Ryzen 9 7945HX (16 threads) | Linux server, EPYC 9554 (8 cores) |
|---|---|---|
| clone, install and model download | 3 min* | 1 min, pixi included |
| app start until it can compose | 32 s | 11 s |
| requests that succeeded | 97 / 97 | 97 / 97 |
| reading a new description (Qwen + LoRA) | 7.4 s (max 10.3) | 9.9 s (max 12.1) |
| one melody version, Cantabile | 2.4 s (max 6.5) | 1.9 s (max 3.9) |
| one band version, Chamber (26.5M) | 11.4 s (max 33.9) | 6.0 s (max 18.3) |
| one band version, Grand (87M) | 23.7 s (max 47.1) | 14.8 s (max 31.1) |
| Grand, four versions (the slowest request) | 162 s | 105 s |
| peak memory | 3.6 GB | 5.4 GB |

\* The laptop reused packages pixi had downloaded before; the server started from nothing.

Every request succeeded, including the edge cases (empty, 500-character, unrelated and
non-English text, a lyrics request, six instruments, 32 bars, unknown model names), which
get music or a clear error message. Generation time is bounded, because the grammar stops
at the requested number of bars, but it grows with the number of notes: a dense band piece
takes three times as long as a sparse one. Repeated descriptions skip the parser, whose
answers are cached.

`pixi run listening` builds blind listening pages that mix real test excerpts with
generated pieces; once built, the app links to them at the bottom of the page. With
`--compare-checkpoint` they put a model before and after fine-tuning next to the real
excerpt.

## Individual Contributions

Solo project.
