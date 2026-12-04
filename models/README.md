# Models

The trained weights are too large for git (100–350 MB each). They are published as the
[models-v2 GitHub release](https://github.com/Wade-Zhong05/tunesmith/releases/tag/models-v2)
and installed into this folder, which git ignores except for this file:

```bash
pixi run download-models --all                 # the app's models, Qwen base model, SoundFont
pixi run download-models --with-training-runs  # plus the comparison models and training logs
```

Every file is checked against the SHA-256 hashes in `configs/model_release.yaml`.

| Path | Model | Name in the app |
|---|---|---|
| `composer/transformer-ref-pdmx/` | 26.0M melody Transformer, MidiCaps then PDMX | Cantabile |
| `composer/transformer-ref/` | 26.0M melody Transformer, MidiCaps only | comparison |
| `composer/gru-base/` | 24.4M melody GRU baseline | comparison |
| `composer/ensemble-medium-pdmx/` | 87M band Transformer, MidiCaps then PDMX | Grand (default on a GPU) |
| `composer/ensemble-ref-pdmx/` | 26.5M band Transformer, MidiCaps then PDMX | Chamber (default on a CPU) |
| `composer/ensemble-ref/` | 26.5M band Transformer, MidiCaps only | comparison |
| `diffusion/ensemble-unet-key/` | 28.0M diffusion U-Net with coordinate and key inputs | Canvas (experimental, GPU only) |
| `diffusion/ensemble-unet-coord/` | 28.0M diffusion U-Net with coordinate inputs | comparison (optional) |
| `composer/ensemble-medium/`, `composer/ensemble-large-pdmx/`, `composer/ensemble-ref-pdmx-scratch/`, `diffusion/ensemble-unet/` | comparison models of the PDMX study (optional) | comparison |
| `baselines/` | bigram baselines | — |
| `parser/lora-r16-v2/` | LoRA adapter for Qwen2.5-0.5B-Instruct | — |
| `parser/base/`, `soundfonts/` | Qwen2.5-0.5B-Instruct and the MuseScore General SoundFont, from their original sources | — |
| `training-runs/` | config, loss log and curves of every training run (optional) | — |

Model configurations are in [`configs/`](../configs) (`composer_*.yaml`,
`diffusion_*.yaml`, `parser_lora.yaml`). Loading code: `load_checkpoint` in
`src/tunesmith/model/__init__.py` for the Transformer and GRU composers,
`DiffusionComposer.load` in `src/tunesmith/diffusion/composer.py`, and
`src/tunesmith/understand/lm_parser.py` for the parser. `configs/app.yaml` decides which
models the app offers.
