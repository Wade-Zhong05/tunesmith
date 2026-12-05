## Student contribution and project direction

I, Feiyang Zhong, led the project design and the experimental decision-making. I chose
the research question, the two-stage text-to-attributes-to-music architecture, the
model families, and the overall direction, including post-training and comparisons
between smaller and larger models.

My work continued throughout the experiments. I observed the generated music and
model results, compared evaluation outputs, identified weaknesses, and decided which
improvements or follow-up experiments to pursue. The development cycle was to review
results, choose the next change, have that change implemented and tested, and then
review the new results. This process guided the project's iterations.

I reviewed the main model code and used my own research and discussions with AI tools
to consider technical alternatives. I found candidate datasets through my own searches
and made the final selections after discussing their suitability with AI tools.

## Division of work

| Area | My contribution | AI-agent assistance |
|---|---|---|
| Architecture and model selection | Chose the overall architecture, model families, and the roles of the parser, composers, baselines, and diffusion experiment. | Explained alternatives, offered technical suggestions, and implemented the selected components. |
| Dataset selection | Searched for candidate datasets, considered their suitability, and made the final selections. | Helped discuss the options and wrote download, audit, conversion, and preparation code. |
| Observation and evaluation | Observed model outputs, listened to generated music, examined metrics and failure cases, and judged what needed improvement. | Implemented and ran evaluation scripts and produced plots, metrics, and summaries for review. |
| Iteration and post-training | Used the observed results to decide which improvements and experiments to pursue, including fine-tuning and model-size comparisons. | Implemented the selected changes, prepared configurations, and ran the corresponding experiments. |
| Code implementation and testing | Specified the intended behavior, reviewed the main model implementations, and reviewed test and application results. | Generated and revised substantial portions of the code, diagnosed implementation errors, and wrote and ran tests. |
| Training and experiment execution | Decided which models and experiments to investigate and how their results should guide the next step. | Helped operate training and fine-tuning jobs, monitor runs, and organize checkpoints and training records. |

For example, the PDMX post-training study and the smaller/larger-model comparisons
were directions I chose to investigate. I used the resulting comparisons to decide
what to prioritize next; the agents helped implement, train, and test those experiments.

## Use of AI agents

OpenAI Codex and Claude Code (Claude Opus 5.5, Anthropic) were used primarily for coding
and for training, evaluation, and test execution under my direction. They generated
or revised much of the implementation code and supporting documentation. They also
provided explanations, technical suggestions, and interpretation assistance during
discussions. I considered that assistance alongside my own observations when making
the project's decisions.

The [implementation and execution record](#ai-assisted-implementation-and-execution-record)
below identifies the affected files, tools, and dates. It attributes implementation
and operational assistance; my responsibilities for project direction, result
observation, and subsequent improvement decisions are described above.

## Datasets

I found candidate datasets through my own searches, discussed their suitability with
AI tools, and made the final dataset selections. The datasets themselves were created
by the researchers credited below. AI agents helped implement the download, audit,
conversion, filtering, and preparation scripts.

| Dataset | Use | Licence |
|---|---|---|
| [MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps) (Melechovsky, Roy, Herremans, ISMIR 2024), `amaai-lab/MidiCaps` | MIDI files, captions, and attribute labels for composer training, parser adaptation, and evaluation | CC BY-SA 4.0 |
| [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) (Raffel, 2016) | Original MIDI collection underlying the MIDI files distributed with MidiCaps | CC BY 4.0 |
| [PDMX v6](https://zenodo.org/records/14648209) (Long et al., ICASSP 2025) | Rated, deduplicated scores with no flagged license conflict | Dataset CC BY 4.0; selected scores declared CC0 / public domain |

The MidiCaps dataset authors generated its captions with Claude 3 from extracted
musical features. These are inherited AI-generated dataset annotations; see the linked
dataset card.

PDMX uses the fixed v6 record above; only rated, deduplicated scores without a flagged
license conflict are included. POP909 is not used.

The released composer weights and bigram baselines are trained on MidiCaps, some
composers then on the PDMX subset, and are shared under CC BY-SA 4.0.
`docs/examples/real_pdmx.mid` is an 8-bar excerpt of a PDMX test score (public domain or
CC0), used in a README figure.

## Pretrained models and assets

| Asset | Use | Licence |
|---|---|---|
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Qwen team, Alibaba) | External pretrained parser base model, adapted with a project-trained LoRA adapter | Apache-2.0 |
| [MuseScore General SoundFont](https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3) (S. Christian Collins) | Instrument sounds used to render generated MIDI into audio | MIT |
| Instrument Sans (The Instrument Sans Project Authors) | Web typeface, `src/web/fonts/`; the bundled license is in [`src/web/fonts/OFL.txt`](src/web/fonts/OFL.txt) | SIL Open Font License 1.1 |

The GRU, Transformer, and diffusion composers were trained for this project using the
repository's training code. The text parser uses the external pretrained Qwen model;
its LoRA adapter was trained for this project.

## External libraries and development tools

| Library or tool | Use in this project |
|---|---|
| PyTorch | Neural-network implementations, automatic differentiation, training, checkpoint loading, and CPU/CUDA inference |
| miditok | REMI-style MIDI tokenization and detokenization |
| symusic | Reading, writing, and manipulating MIDI scores |
| music21 | MusicXML-to-MIDI conversion for PDMX preparation; BSD-3-Clause |
| Hugging Face transformers | Loading the Qwen tokenizer and pretrained model, parser generation, and training utilities |
| PEFT | LoRA adapter training and loading |
| huggingface_hub | Downloading MidiCaps and the Qwen base model |
| accelerate | Support for the Hugging Face training and device-management stack |
| tinysoundfont | SoundFont-based rendering of generated MIDI into WAV audio |
| PyAudio | Platform dependency of the SoundFont package; the web app plays rendered audio in the browser |
| FastAPI and Uvicorn | Web API definition and HTTP serving |
| pydantic | Validation of music attributes and API requests |
| NumPy | Numerical arrays, processed datasets, baselines, metrics, and the fallback synthesizer |
| Matplotlib | Training curves, evaluation figures, and notebook plots |
| PyYAML | Reading and writing experiment and application configurations |
| tqdm | Download, preparation, and training progress reporting |
| pytest | Automated unit, integration, and regression tests |
| JupyterLab, ipykernel, and nbclient | Analysis notebook environment, Python kernel, and notebook execution tools |
| pixi | Reproducible package environments, dependency locking, and CPU/CUDA environment management |
| Git and GitHub | Version control, source distribution, and release assets for trained model downloads |

The libraries retain their respective upstream licenses. Direct dependencies are listed
in `pyproject.toml` and `requirements.txt`; `pixi.lock` records resolved versions and
transitive dependencies for the reference environments.

## Compute resources

Training, fine-tuning, evaluation, and application checks used a local NVIDIA GPU and
the Duke Computer Science OnDemand servers.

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
  Min et al., ISMIR 2023), conditions given to the network as images aligned with the music
  (cascaded whole-song diffusion, Wang et al., ICLR 2024), zero-initialised new input
  channels (ControlNet, Zhang et al., ICCV 2023), coordinate input planes (CoordConv, Liu et al., NeurIPS 2018). No code was copied from these projects.

## AI-assisted implementation and execution record

Package paths such as `model/`, `diffusion/`, and `app/` are relative to
`src/tunesmith/` unless another repository path is shown. Files can contain
contributions from both agents; file-level comments provide further context where present.

| AI-assisted implementation or execution | Files | Tool, date |
|---|---|---|
| Implementation of the data pipeline, tokenizer, GRU, constrained generation, parser, evaluation code, app, and tests | `src/tunesmith/**`, `configs/`, `tests/`, `src/web/`, `pyproject.toml`, `requirements.txt`, the documentation | Claude Code, 2026-11-10 |
| Implementation of the selected Transformer composer, including the decoder and KV cache | `model/transformer.py`, `configs/composer_transformer.yaml` | Claude Code, 2026-11-14 |
| Implementation and testing of multi-instrument composition | `music/ensemble.py`; ensemble parts of the tokenizer, grammar, metrics, rendering, pipeline, parser and UI; `tests/test_ensemble.py` | Claude Code, 2026-11-22 |
| Implementation and training code for the experimental diffusion composer | `diffusion/`, `configs/diffusion_*.yaml`, `tests/test_diffusion.py` | Claude Code, 2026-11-23 |
| Web UI implementation, demo generation, and listening-page code | `src/web/`, `app/make_demo.py`, `eval/listening.py` | Claude Code, 2026-11-23 |
| Implementation of music-driven UI animations and typed examples | `src/web/` | Claude Code, 2026-11-24 |
| Code for sampling filters, SoundFont rendering, grammar rest limits, and spelling repair | `model/sampling_filters.py`, `render/render.py`, `model/generate.py`, `understand/rules.py` | Claude Code, 2026-11-23 |
| Repository setup and `.gitignore` | | Codex, 2026-11-10 |
| GRU training run | `models/composer/gru-base` | Codex, 2026-11-10 |
| Model release, download script, missing-model notice | `download_models.py`, `configs/model_release.yaml`, `tests/test_download_models.py`, `src/web/` | Codex, 2026-11-23 |
| Packaging the author's selected current models as models-v3, using their app names; separate historical archive downloads, configuration and release checks | `configs/model_release.yaml`, `configs/model_archive.yaml`, `configs/app.yaml`, `download_models.py`, `tests/test_download_models.py`, `start_tunesmith.bat`, model documentation | OpenAI Codex, 2026-12-04, following the author's release-scope and naming decision |
| Implementation of the PDMX v6 audit and selective MusicXML extraction | `data/pdmx.py`, `tests/test_pdmx.py` | OpenAI Codex, 2026-11-28 |
| Code for MusicXML conversion, score filtering, replay mixing, checkpoint initialization, interval metrics, and tests | `data/prepare_pdmx.py`, `train/train_composer.py`, `eval/metrics.py`, `configs/composer_*_pdmx.yaml`, `tests/test_pdmx_training.py`, `tests/test_harsh_intervals.py`, dependency manifests | OpenAI Codex, 2026-11-28 |
| Code generating paired before/after/real listening pages | `eval/listening.py`, `tests/test_listening_compare.py` | OpenAI Codex, 2026-11-28 |
| Configurations for the selected 87.0M capacity experiment and matching 26.5M scratch control | `configs/composer_ensemble_pdmx_large.yaml`, `configs/composer_ensemble_pdmx_scratch.yaml` | OpenAI Codex, 2026-11-28 |
| Execution of the 87M pretraining/fine-tuning comparison, cluster job monitoring, result summaries, and interpretation assistance | `configs/composer_ensemble_medium.yaml`, `configs/composer_ensemble_pdmx_medium.yaml` | Claude Code, 2026-11-28 |
| Implementation of the diffusion sampling fix and coordinate-input experiment | `diffusion/composer.py`, `diffusion/unet.py`, `configs/diffusion_ensemble*.yaml`, `tests/test_diffusion.py` | Claude Code, 2026-11-28/29 |
| App code integrating fine-tuned checkpoints, CPU defaults, model labels, and the model picker/API field | `pipeline.py`, `app/server.py`, `model/__init__.py`, `configs/app.yaml`, `src/web/index.html`, `src/web/app.js`, `src/web/style.css`, `tests/test_app.py` | Claude Code, 2026-11-29 |
| models-v2 release: packaging, manifest, release notes | `configs/model_release.yaml`, `download_models.py`, `SETUP.md` | OpenAI Codex, 2026-11-29 |
| Benchmark code and execution for startup, latency, memory, edge cases, and concurrency; launcher checkpoint checks | `eval/benchmark.py`, `docs/results/benchmark/`, `start_tunesmith.bat` | Claude Code, 2026-11-30 |
| Implementation and testing of app loading behavior, progress feedback, key statistics, conditional listening links, and the updated demo | `app/server.py`, `src/web/`, `SETUP.md` | Claude Code, 2026-12-02 |
| Implementation and training support for the key-plane diffusion experiment, including the warm start and zero-initialized channels | `diffusion/unet.py`, `diffusion/train.py`, `configs/diffusion_ensemble_key.yaml`, `tests/test_diffusion.py` | Claude Code, 2026-12-02 |
| Notebook code, figure/table generation, and repository-layout documentation | `notebooks/analysis.ipynb`, `docs/figures/`, `docs/results/`, `docs/examples/`, `data/README.md`, `models/README.md` | Claude Code, 2026-11-30 |
| Automatic GPU-first app startup, a CUDA operation check, CPU fallback, an explicit device override, and startup regression tests | `app/runtime.py`, `app/server.py`, `start_tunesmith.bat`, `tests/test_app_runtime.py`, `README.md`, `SETUP.md` | OpenAI Codex, 2026-12-04 |
| Windows parser-base download compatibility after an Xet resource/write failure in a fresh-clone check | `understand/download_base.py`, `SETUP.md` | OpenAI Codex, 2026-12-04 |
| Implementation of a soft melody phrase-repetition penalty and paired decoding checks after the author reported excessive loops | `model/repetition.py`, `model/generate.py`, `pipeline.py`, `configs/app.yaml`, `tests/test_melody_repetition.py`, `README.md` | OpenAI Codex, 2026-12-04, following the author's listening feedback |
| Drafting and revision of this attribution statement from the author's description of the division of work | `ATTRIBUTION.md` | OpenAI Codex, 2026-12-04, following the author's instructions |

Claude Code helped execute the Transformer, ensemble, diffusion, and LoRA training
runs and evaluations; Codex helped with the GRU run and other tasks listed above.
The agents also produced evaluation summaries and documentation to support my review
of the results and decisions about subsequent experiments.

### Debugging and validation history

The following issues were identified through running and testing the implementation
and were addressed with AI assistance:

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
- A machine with an NVIDIA GPU could still start the app in the CPU-only Python
  environment. Startup now checks a CUDA operation, switches environments when needed,
  and falls back to CPU when the GPU check or environment preparation fails.
