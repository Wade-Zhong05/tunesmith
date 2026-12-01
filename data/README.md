# Data

The datasets are not stored in the repository. The scripts in `src/tunesmith/data/` and
`src/tunesmith/understand/` download and prepare them into this folder, which git ignores
except for this file. Run the commands from the repository root; [SETUP.md](../SETUP.md)
lists them in order with their running times.

| Folder | Contents | Command |
|---|---|---|
| `raw/midicaps/` | MidiCaps captions and metadata with the Lakh MIDI files (168,385 files, about 7.5 GB) | `pixi run download-data` |
| `processed/midicaps/` | melody windows as token files, split into train / val / test | `pixi run prepare-data` |
| `processed/midicaps_ensemble/` | band windows (up to four instruments plus drums) | `pixi run prepare-ensemble` |
| `raw/pdmx/` | the PDMX v6 record (Zenodo 14648209): metadata and the selected MusicXML scores | `pixi run python -m tunesmith.data.pdmx --download` |
| `processed/pdmx/`, `processed/pdmx_ensemble/` | PDMX score windows mixed with 30% MidiCaps windows | `pixi run python -m tunesmith.data.prepare_pdmx --mix` |
| `parser/` | parser training data: captions and attribute targets in chat format | `pixi run make-parser-data` |

Splits. MidiCaps marks its own test files; 2% of the other files, chosen by a hash of the
path, form the validation split (`src/tunesmith/data/splits.py`). For melodies this gives
452,863 / 9,598 / 51,180 train / val / test windows. PDMX scores are split 90 / 5 / 5 by a
hash of the deduplicated work, so arrangements of one piece stay in one split
(`src/tunesmith/data/prepare_pdmx.py`). The PDMX audit (licence, rating and deduplication
filters) is described in [docs/architecture.md](../docs/architecture.md#data).

The app and the evaluation do not need this folder: the trained models are downloaded by
`pixi run download-models` (see [models/README.md](../models/README.md)).
