# Attribution

<!-- AI attribution: OpenAI Codex, 2026-11-28 (PDMX audit additions). -->

## AI tools

Most of the code and documentation was written with Claude Code (Claude Opus 5.5,
Anthropic), following designs discussed with the author. Each file written this way
says so in its module docstring. OpenAI Codex set up the repository, ran the GRU training
and packaged the model release.

| Part | Files | Tool, date |
|---|---|---|
| Framework: data pipeline, tokenizer, GRU, constrained generation, parser, evaluation, app, tests | `src/tunesmith/**`, `configs/`, `tests/`, `src/web/`, `pyproject.toml`, `requirements.txt`, the documentation | Claude Code, 2026-11-10 |
| Transformer composer (GPT-style decoder with a KV cache) | `model/transformer.py`, `configs/composer_transformer.yaml` | Claude Code, 2026-11-14 |
| Ensemble (multi-instrument) mode | `music/ensemble.py`; ensemble parts of the tokenizer, grammar, metrics, rendering, pipeline, parser and UI; `tests/test_ensemble.py` | Claude Code, 2026-11-22 |
| Diffusion composer | `diffusion/`, `configs/diffusion_*.yaml`, `tests/test_diffusion.py` | Claude Code, 2026-11-23 |
| Web UI redesign, demo piece, listening-test pages | `src/web/`, `app/make_demo.py`, `eval/listening.py` | Claude Code, 2026-11-23 |
| Music-driven UI animations: staff lines plucked by the notes, lit keys, beat ring, typed examples | `src/web/` | Claude Code, 2026-11-24 |
| Sampling filters (temperature, top-k, top-p), tinysoundfont rendering, rest limit in the grammar, spelling repair in the rule parser | `model/sampling_filters.py`, `render/render.py`, `model/generate.py`, `understand/rules.py` | Claude Code, 2026-11-23 |
| Repository setup and `.gitignore` | | Codex, 2026-11-10 |
| GRU training run | `models/composer/gru-base` | Codex, 2026-11-10 |
| Model release, download script, missing-model notice | `download_models.py`, `configs/model_release.yaml`, `tests/test_download_models.py`, `src/web/` | Codex, 2026-11-23 |
| PDMX v6 subset audit and selective MusicXML extraction | `data/pdmx.py`, `tests/test_pdmx.py` | OpenAI Codex, 2026-11-28 |
| MusicXML conversion, score-window filters, replay mixture, fresh checkpoint initialization, sounding-interval metrics and tests | `data/prepare_pdmx.py`, `train/train_composer.py`, `eval/metrics.py`, `configs/composer_*_pdmx.yaml`, `tests/test_pdmx_training.py`, `tests/test_harsh_intervals.py`, dependency manifests | OpenAI Codex, 2026-11-28 |
| Paired before/after/real listening pages | `eval/listening.py`, `tests/test_listening_compare.py` | OpenAI Codex, 2026-11-28 |
| 87.0M parameter capacity experiment and matching 26.5M scratch control | `configs/composer_ensemble_pdmx_large.yaml`, `configs/composer_ensemble_pdmx_scratch.yaml` | OpenAI Codex, 2026-11-28 |
| 87M MidiCaps pretraining and PDMX fine-tune (fair size comparison), cluster jobs and supervision, result analysis | `configs/composer_ensemble_medium.yaml`, `configs/composer_ensemble_pdmx_medium.yaml` | Claude Code, 2026-11-28 |
| Diffusion sampling fix (1,000-step ancestral sampling) and coordinate inputs for the U-Net | `diffusion/composer.py`, `diffusion/unet.py`, `configs/diffusion_ensemble*.yaml`, `tests/test_diffusion.py` | Claude Code, 2026-11-28/29 |
| App uses the fine-tuned models, a smaller band model on CPU, and names them in the page footer; named model picker (Cantabile, Sketch, Echo, Grand, Chamber, Garage, Canvas) with a `model` field in the API | `pipeline.py`, `app/server.py`, `model/__init__.py`, `configs/app.yaml`, `src/web/index.html`, `src/web/app.js`, `src/web/style.css`, `tests/test_app.py` | Claude Code, 2026-11-29 |
| models-v2 release: packaging, manifest, release notes | `configs/model_release.yaml`, `download_models.py`, `SETUP.md` | OpenAI Codex, 2026-11-29 |
| Analysis notebook, README figures and result tables; repository layout (`src/web/`, data and model guides) | `notebooks/analysis.ipynb`, `docs/figures/`, `docs/results/`, `docs/examples/`, `data/README.md`, `models/README.md` | Claude Code, 2026-11-30 |

Claude Code also ran the Transformer, ensemble, diffusion and LoRA training runs and the
evaluations.

The author chose the project and the direction of each stage (multi-instrument mode, PDMX
fine-tuning, the fair size comparison, the diffusion experiment, the look of the app),
and reviewed and listened to the results.

Problems found by running and testing the generated code, and fixed:

- miditok counts a 6/8 bar in eighth notes (48 positions, not 24). A 6/8 round-trip test
  exposed the wrong bar length in the grammar.
- Melodies rang past the last bar (19–20 bars measured for 16 requested). Notes are now
  clipped at the final bar line.
- Requests without a meter could produce rare time signatures. They are now limited to
  4/4, 3/4, 2/4 and 6/8.
- `build_model` passed `vocab_size` twice to the Transformer config.
- The first full data run crashed on the meter label "other". Malformed rows now skip
  the file instead of stopping the run.
- Unconstrained band requests used up to 22 instruments. Requests that name none are
  capped at four.
- The melody model sometimes opened with 9–11 silent bars, which led to the rest limit.

## Datasets

| Dataset | Use | Licence |
|---|---|---|
| MidiCaps (Melechovsky, Roy, Herremans, ISMIR 2024), `amaai-lab/MidiCaps` | MIDI files, captions, attribute labels | CC BY-SA 4.0 |
| Lakh MIDI dataset (Raffel, 2016) | the MIDI files inside MidiCaps | CC BY 4.0 |
| [PDMX v6](https://zenodo.org/records/14648209) (Long et al., ICASSP 2025) | Rated, deduplicated scores with no flagged license conflict | Dataset CC BY 4.0; selected scores declared CC0 / public domain |

The released composer weights and bigram baselines are trained on MidiCaps, some
composers then on the PDMX subset, and are shared under CC BY-SA 4.0.
`docs/examples/real_pdmx.mid` is an 8-bar excerpt of a PDMX test score (public domain or
CC0), used in a README figure.

## Pretrained models and assets

| Asset | Use | Licence |
|---|---|---|
| Qwen2.5-0.5B-Instruct (Qwen team, Alibaba) | parser base model, fine-tuned with LoRA | Apache-2.0 |
| MuseScore General SoundFont (S. Christian Collins) | audio rendering | MIT |
| Instrument Sans | web typeface, `src/web/fonts/` | SIL Open Font License 1.1 |

## Libraries

PyTorch, miditok, symusic, tinysoundfont, Hugging Face transformers, PEFT,
huggingface_hub, accelerate, FastAPI, Uvicorn, pydantic, NumPy, Matplotlib, PyYAML,
tqdm, pytest; pixi for environments.

MusicXML conversion uses music21 (BSD-3-Clause). PDMX uses the fixed v6 record above;
only rated/deduplicated scores without a flagged license conflict are included.
POP909 is not used.

## Methods from prior work

- REMI tokens: Huang & Yang, Pop Music Transformer (ACM MM 2020).
- Text to attributes to music: MuseCoco (Lu et al., 2023). End-to-end comparison and
  metrics: Text2midi (Bhandari et al., AAAI 2025).
- Multi-track tokens with program markers: Multitrack Music Transformer (Dong et al.,
  ICASSP 2023).
- Classifier-free guidance: Ho & Salimans (2022). Nucleus sampling: Holtzman et al.
  (ICLR 2020). LoRA: Hu et al. (ICLR 2022).
- Key finding: Krumhansl–Schmuckler algorithm with Krumhansl & Kessler profiles (1982).
- Diffusion: DDPM (Ho et al., NeurIPS 2020), cosine schedule (Nichol & Dhariwal, ICML
  2021), U-Net with scale-shift conditioning (Dhariwal & Nichol, NeurIPS 2021; Ronneberger
  et al., MICCAI 2015), DDIM (Song et al., ICLR 2021), inpainting by replacement (Song et
  al., ICLR 2021; Lugmayr et al., CVPR 2022), onset and sustain piano rolls (Polyffusion,
  Min et al., ISMIR 2023), coordinate input planes (CoordConv, Liu et al., NeurIPS 2018). No code was copied from these projects.
