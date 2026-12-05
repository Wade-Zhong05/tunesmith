# Setup

## Install

[pixi](https://pixi.sh) installs Python and every package. Install pixi once (on Windows,
`winget install prefix-dev.pixi`), then in the repository:

```bash
pixi install            # CPU
pixi install -e cuda    # PyTorch with CUDA 12.6, for training and fast inference
```

The web app selects a working GPU environment automatically; add `-e cuda` to other
tasks to run them on the GPU. Without pixi, install PyTorch, run
`pip install -r requirements.txt`, and start the modules listed under `[tool.pixi.tasks]`
in `pyproject.toml` with `python -m`.

## Trained models

```bash
pixi run download-models --all
```

This downloads the `models-v3` GitHub release: Cantabile, Grand, Chamber, Canvas and
the parser LoRA adapter, using the same names as the app. It also downloads the
Qwen2.5-0.5B base model and the MuseScore SoundFont from their original sources.
Every file is checked against the SHA-256 hashes in `configs/model_release.yaml`,
and a second run skips files that are already correct.
Other options: `--with-parser-base` and `--with-soundfont` (both included in `--all`),
`--with-training-runs` additionally installs logs, loss curves and the historical
comparison models from `models-v2` using `configs/model_archive.yaml`;
`--base-url` selects a mirror. The default download contains only the current app models.

Without the models the app still starts, but it shows a notice and composes with a random
baseline.

## Run

```bash
pixi run app                                         # automatic GPU/CPU, http://127.0.0.1:8000
pixi run app --device cpu                            # force CPU mode
pixi run generate "an epic brass theme at 140 bpm" --n 2
pixi run generate "a calm piece for strings and harp, no drums" --mode ensemble
pixi run parse "a playful flute tune in D major"
pixi run test                                        # unit tests
pixi run smoke                                       # tiny synthetic training run, about a minute on CPU
```

On Windows, `start_tunesmith.bat` does all of this in one step: it installs pixi and the
environment, downloads missing models, starts the app on the first free port from 8000
and opens the browser. Both this launcher and `pixi run app` prefer the GPU, checking
an actual CUDA operation before using it. If CUDA setup or the GPU check fails, they
fall back to the CPU. Run `start_tunesmith.bat cpu` or `pixi run app --device cpu` to
stay on the CPU. The page footer reports the device actually in use. GPU models such
as Canvas become available only when that device is CUDA.

The app reads descriptions with the LoRA parser (`parser: lm` in `configs/app.yaml`).
A new description takes about 0.5 s on a GPU and 7–10 s on a CPU; repeated ones are
cached. If the parser model is missing, the app falls back to keyword rules.

## Train from scratch

Data (MidiCaps from the Hugging Face Hub, about 2 GB):

```bash
pixi run download-data
pixi run prepare-data         # melody windows
pixi run prepare-ensemble     # multi-track windows
pixi run make-parser-data
pixi run download-parser-base
```

Models, with times on an RTX 4070 laptop GPU:

```bash
pixi run -e cuda train-composer --config configs/composer_transformer.yaml   # melody Transformer, 1.3 h
pixi run -e cuda train-composer --config configs/composer_gru.yaml           # GRU baseline, 5 h
pixi run -e cuda train-ensemble                                                 # band Transformer, 6.5 h
pixi run -e cuda train-diffusion                                                # diffusion U-Net, 4.7 h
pixi run -e cuda train-parser --out-dir models/parser/qwen-lora                 # LoRA parser, 2.6 h
```

Add `--resume` to continue a run from its `last.pt`. On Duke CS OnDemand, start
JupyterLab on the `compsci-gpu` partition, install pixi with
`curl -fsSL https://pixi.sh/install.sh | bash`, clone the repository and run
`pixi install -e cuda`.

The diffusion model can also edit an existing MIDI file:

```bash
pixi run -e cuda diffusion-sample --text "a jazz groove with electric piano, sax and bass" --n 2
pixi run -e cuda diffusion-sample --edit song.mid --bars 5 6    # rewrite bars 5 and 6
pixi run -e cuda diffusion-sample --edit song.mid --keep 1      # keep part 1, rewrite the rest
```

## PDMX fine-tuning

<!-- AI attribution: OpenAI Codex, 2026-11-28. -->

Keep the processed MidiCaps data and download the original checkpoints first.
The audit downloads the fixed PDMX v6 metadata (209.6 MB) and MusicXML archive
(1.89 GB), verifies the official checksums, and extracts only the selected scores.

```bash
pixi run python -m tunesmith.data.pdmx --download
pixi run python -m tunesmith.data.prepare_pdmx --workers 4 --mix
pixi run -e cuda train-composer --config configs/composer_transformer_pdmx.yaml
pixi run -e cuda train-composer --config configs/composer_ensemble_pdmx.yaml
```

`--workers` should match the allocated CPU cores. Preparation caches converted MIDI;
completed processed datasets are protected from overwrite. The mixed training set
contains 30% original MidiCaps training windows. Validation and test remain PDMX only.
`init_checkpoint` loads weights with a new optimizer/schedule; `--resume` restores the
new run's own `last.pt`. Original checkpoints are unchanged.

Capacity controls train from scratch on the same mixture for at most 6,000 steps,
with effective batch size 48. The 26.5M control uses 8 layers/width 512; the 87.0M
model uses 12 layers/width 768. Compare these two to isolate capacity; the fine-tuned
model has a different pretraining history.

```bash
pixi run -e cuda train-composer --config configs/composer_ensemble_pdmx_scratch.yaml
pixi run -e cuda train-composer --config configs/composer_ensemble_pdmx_large.yaml
```

The fair size comparison pretrains the 87M model on MidiCaps for the same 40,000 steps as
the 26.5M model (about 7 hours on an RTX A5000; batch 6 x 8 fits in 24 GB), then
fine-tunes it like the 26.5M model:

```bash
pixi run -e cuda train-composer --config configs/composer_ensemble_medium.yaml
pixi run -e cuda train-composer --config configs/composer_ensemble_pdmx_medium.yaml
```

The second diffusion version adds pitch and beat coordinate inputs and trains with batch
32 (about 5.5 hours on an A5000):

```bash
pixi run -e cuda train-diffusion --config configs/diffusion_ensemble_coord.yaml
```

The third version adds the requested key as input planes and starts from the second
(30,000 steps, about 2.8 hours on an A5000):

```bash
pixi run -e cuda train-diffusion --config configs/diffusion_ensemble_key.yaml
```

The app uses `ensemble_checkpoint` (the 87M fine-tune) on a GPU and
`ensemble_checkpoint_cpu` (the 26.5M fine-tune) on a CPU, and falls back to the
MidiCaps-only models when the fine-tuned ones are missing.

## Evaluate

```bash
pixi run evaluate --system data --name reference
pixi run evaluate --system bigram
pixi run evaluate --system models/composer/transformer-ref/best.pt --name transformer
pixi run evaluate --data-dir data/processed/midicaps_ensemble --system models/composer/ensemble-ref/best.pt --name band
pixi run evaluate-parser --parser lm --mode lora
pixi run listening --mode ensemble --checkpoint models/composer/ensemble-ref/best.pt
pixi run -e cuda listening --mode ensemble --checkpoint models/composer/ensemble-ref/best.pt --compare-checkpoint models/composer/ensemble-ref-pdmx/best.pt --data-dir data/processed/pdmx_ensemble --out-dir outputs/app/listening/pdmx_study/pdmx/ensemble --seed 0
```

`pixi run benchmark` measures start-up, speed, memory and error handling of the app on the
current machine and writes `outputs/benchmark/<machine>/` (`--quick` for the default models
only). The README reports it for two fresh machines.

`pixi run notebook` opens `notebooks/analysis.ipynb`, which rebuilds the README figures
from the training logs (`pixi run download-models --with-training-runs`) and from
`outputs/eval/pdmx_study/`, or from the copies in `docs/results/` when that folder is
missing.

Results are written to `outputs/eval/<name>/` and `outputs/eval_parser/<name>/`. Add
`--render` to `evaluate` for audio files.

## Troubleshooting

- On Windows, the Qwen base-model downloader uses regular HTTP by default to avoid
  Xet file-write errors seen in setup checks. An explicit `HF_HUB_DISABLE_XET` value
  takes precedence ([Hugging Face documentation](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhubdisablexet)).
- The Compose button reads "Loading 12 s" right after start: the app is loading the
  language model and the composers, which takes about half a minute on a CPU. Pressing
  Compose with an empty box writes the example shown in it.
- A request takes a minute or more: on a CPU, Grand (87M) and four versions are slow
  (README, speed table). Choose Chamber or fewer versions, or use `pixi run -e cuda app`.
- `torch.cuda.is_available()` is False in the cuda environment: update the NVIDIA driver.
  No CUDA toolkit is needed.
- Hugging Face is unreachable: download the data and the Qwen model on another network
  (OnDemand works) and copy `data/raw/midicaps` and `models/parser/base`.
- The audio sounds harsh and synthetic: the SoundFont is missing and the built-in synth is
  used. Run `pixi run fetch-soundfont`.
