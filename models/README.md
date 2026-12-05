# Models

The [models-v3 release](https://github.com/Wade-Zhong05/tunesmith/releases/tag/models-v3)
contains only the models currently used by the app. Release assets and installation
folders use their app names. The weights are excluded from git; download them with:

```bash
pixi run download-models --all
```

Every asset and extracted adapter file is verified against SHA-256 hashes in
`configs/model_release.yaml`.

| Asset | Installed path | Role |
|---|---|---|
| `cantabile.pt` | `composer/cantabile/best.pt` | 26.0M melody Transformer, MidiCaps then PDMX |
| `grand.pt` | `composer/grand/best.pt` | 87M band Transformer, default on a GPU |
| `chamber.pt` | `composer/chamber/best.pt` | 26.5M band Transformer, default on a CPU |
| `canvas.pt` | `diffusion/canvas/best.pt` | 28M diffusion U-Net with key inputs, experimental and GPU only |
| `parser-lora.zip` | `parser/qwen-lora/` | Rank-16 LoRA adapter and tokenizer for Qwen2.5-0.5B-Instruct |

The Qwen base model goes in `parser/base/`, and the MuseScore General SoundFont goes in
`soundfonts/`. `--all` obtains both from their original sources. The models-v3 assets
are the same verified trained weights used by the current app, packaged with clear
names; this release does not retrain them.

## Historical comparisons

The [models-v2 archive](https://github.com/Wade-Zhong05/tunesmith/releases/tag/models-v2)
retains the MidiCaps-only composers, GRU, bigram baselines, scratch controls, earlier
diffusion versions and historical training records. These are used to reproduce the
README comparisons; they are not app choices or app fallbacks.

```bash
pixi run download-models --with-training-runs
```

This command installs the current models and the archive described by
`configs/model_archive.yaml`. Archived checkpoints retain their original training
folder names, such as `composer/transformer-ref/`, `composer/ensemble-ref-pdmx/`,
`diffusion/ensemble-unet-coord/`, and `training-runs/`, so existing evaluation and
listening commands continue to work. Old installations can retain those files;
`configs/app.yaml` selects only the named current models.

Model configurations are in [`configs/`](../configs). Loading code is in
`src/tunesmith/model/__init__.py`, `src/tunesmith/diffusion/composer.py`, and
`src/tunesmith/understand/lm_parser.py`.
