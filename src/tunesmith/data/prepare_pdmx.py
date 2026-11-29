"""Convert audited PDMX MusicXML, filter score windows, and add MidiCaps replay.

AI attribution: OpenAI Codex, 2026-11-28. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import multiprocessing
import random
import signal
import shutil
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
from symusic import Note, Score, Tempo, TimeSignature, Track

from ..attributes import GENRES, MusicAttributes, TONICS, program_to_family
from ..music.ensemble import EnsembleExcerpt, group_families
from ..music.keyfinding import detect_key
from ..music.melody import Excerpt, reduce, score_notes
from ..paths import load_json, load_yaml, read_jsonl, resolve, save_json
from ..tokenizer import TuneTokenizer
from .splits import stable_fraction

SPLITS = ("train", "val", "test")
COMMON_METERS = {(4, 4), (3, 4), (2, 4), (6, 8)}
_TOKENIZERS = {}


class ScoreTimeout(RuntimeError):
    """A single score exceeded the conversion/preparation time budget."""


def _score_timeout(signum, frame):
    raise ScoreTimeout("Score processing exceeded 45 seconds")


def midi_on_written_timeline(song):
    """Keep written measures aligned: MIDI export otherwise expands repeat signs."""
    from music21 import midi, stream
    flattened = stream.Score()
    for part in song.parts:
        flat_part = part.flatten()
        flat_part.stripTies(inPlace=True)
        flattened.insert(float(part.offset), flat_part)
    return midi.translate.streamToMidiFile(flattened, addStartDelay=False)


def source_split(row: dict) -> str:
    """Group arrangements of the same deduplicated work to prevent split leakage."""
    value = stable_fraction(row.get("best_path") or row["path"])
    return "test" if value < .05 else "val" if value < .10 else "train"


def convert_one(args) -> dict:
    """Convert once, cache MIDI and score-side metadata, and count every failure."""
    row, root, cache = args
    dest = Path(cache) / (Path(row["mxl"]).stem + ".mid")
    sidecar = dest.with_suffix(".json")
    if dest.exists() and sidecar.exists():
        try:
            cached = load_json(sidecar)
            if cached.get("version") == 3:
                return {"row": row, "midi": str(dest), "score": cached, "cached": True}
        except (OSError, ValueError):
            pass  # an interrupted earlier write is regenerated, not counted as a bad score
    if int(row.get("n_notes", 0)) > 100000:
        return {"error": "score_note_limit", "source": row["path"]}
    try:
        from music21 import converter, key, meter, midi, stream, tempo
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            song = converter.parse(str(Path(root) / row["mxl"].removeprefix("./")), forceSource=True)
            if not getattr(song, "parts", None):
                raise ValueError("No score parts")
            part = song.parts[0]
            bars = []
            for measure in part.getElementsByClass(stream.Measure):
                ts = measure.timeSignature or measure.getContextByClass(meter.TimeSignature)
                if ts is None:
                    continue
                bars.append([float(measure.getOffsetInHierarchy(song)),
                             float(measure.duration.quarterLength),
                             int(ts.numerator), int(ts.denominator)])
            tempos = []
            for mark in song.recurse().getElementsByClass(tempo.MetronomeMark):
                if mark.number is not None and not mark.numberImplicit:
                    qpm = mark.getQuarterBPM()
                    if qpm and 30 <= qpm <= 260:
                        tempos.append([float(mark.getOffsetInHierarchy(song)), float(qpm)])
            keys = [[float(k.getOffsetInHierarchy(song)), k.sharps, getattr(k, "mode", None)]
                    for k in part.recurse().getElementsByClass(key.KeySignature) if k.sharps is not None]
            # Explicitly disable lead-in silence: score offsets must align with MIDI ticks.
            mf = midi_on_written_timeline(song)
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix(".part.mid")
            mf.open(str(temporary), "wb")
            try:
                mf.write()
            finally:
                mf.close()
            temporary.replace(dest)
            info = {"version": 3, "bars": bars, "tempos": sorted(tempos), "keys": sorted(keys, key=lambda x: x[0])}
            temporary_json = sidecar.with_suffix(".json.part")
            save_json(info, temporary_json)
            temporary_json.replace(sidecar)
        return {"row": row, "midi": str(dest), "score": info, "cached": False}
    except Exception as exc:
        return {"error": f"conversion_{type(exc).__name__}", "source": row["path"], "message": str(exc)[:200]}


def candidates(bars: list, lengths: list[int], rng: random.Random) -> list[tuple]:
    """Use actual measure starts; exclude pickups, incomplete bars, and meter changes."""
    runs, run = [], []
    for bar in bars:
        start, duration, num, den = bar
        expected = 4 * num / den
        full = (num, den) in COMMON_METERS and abs(duration - expected) < .01
        continuous = not run or (run[-1][2:] == bar[2:] and abs(start-run[-1][0]-run[-1][1]) < .01)
        if not full or not continuous:
            if run:
                runs.append(run)
            run = []
        if full:
            run.append(bar)
    if run:
        runs.append(run)
    out = []
    for run in runs:
        for n in lengths:
            for i in range(0, len(run)-n+1, n):
                lo, _, num, den = run[i]
                hi = run[i+n-1][0] + run[i+n-1][1]
                out.append((lo, hi, n, num, den))
    rng.shuffle(out)
    return out


def crop_score(score: Score, lo: int, hi: int, num: int, den: int, qpm: float) -> Score:
    result = Score(score.tpq)
    for tr in score.tracks:
        target = Track(name=tr.name, program=int(tr.program), is_drum=tr.is_drum)
        for n in tr.notes:
            start, end = max(lo, int(n.time)), min(hi, int(n.time+n.duration))
            if end > start:
                target.notes.append(Note(start-lo, end-start, int(n.pitch), int(n.velocity)))
        if len(target.notes):
            result.tracks.append(target)
    result.tempos.append(Tempo(0, qpm))
    result.time_signatures.append(TimeSignature(0, num, den))
    return result


def peak_polyphony(notes) -> int:
    events = [(t, 1) for t, d, _, _ in notes if d > 0] + [(t+d, -1) for t, d, _, _ in notes if d > 0]
    active, peak = 0, 0
    for _, change in sorted(events):  # endings first at a shared tick
        active += change
        peak = max(peak, active)
    return peak


def quality_reason(notes, tpq: int, minimum: int, max_poly: int = 32,
                   grid_fraction: float = .85, key_correlation: float = .5):
    """Sequential rejection reasons; the grid check measures note onsets."""
    if len(notes) < minimum:
        return "too_few_notes", None, 0.
    if any(p < 21 or p >= 109 or d <= 0 for _, d, p, _ in notes):
        return "pitch_or_duration", None, 0.
    step = tpq / 4
    aligned = sum(abs(t/step-round(t/step)) <= .02 for t, _, _, _ in notes) / len(notes)
    if aligned < grid_fraction:
        return "off_sixteenth_grid", None, 0.
    if peak_polyphony(notes) > max_poly:
        return "excess_polyphony", None, 0.
    key, corr = detect_key(notes)
    if key is None or corr < key_correlation:
        return "weak_key", key, corr
    return None, key, corr


def tags_to_labels(row: dict):
    aliases = {"worldmusic": "world", "metal": "rock", "newage": "ambient", "country": "folk"}
    genre_tags = row.get("genres", "").lower().split("-")
    genre = next((aliases.get(t, t) for t in genre_tags if aliases.get(t, t) in GENRES), None)
    tags = set(row.get("tags", "").lower().split("-"))
    if genre is None:
        genre = next((g for g in GENRES if g in tags), None)
    # Only explicit descriptive tags; titles and composer names are never classified.
    moods = ("happy", "sad", "calm", "energetic", "romantic", "dreamy", "playful", "tense")
    mood = next((m for m in moods if m in tags), None)
    return genre, mood


def signature_agrees(detected: str, event: list | None) -> bool:
    if not event:
        return False
    _, fifths, mode = event
    major = (int(fifths)*7) % 12
    options = []
    if mode in (None, "major"):
        options.append(f"{TONICS[major]} major")
    if mode in (None, "minor"):
        options.append(f"{TONICS[(major+9)%12]} minor")
    return detected in options


def _last_event(events: list, offset: float):
    return next((e for e in reversed(events) if e[0] <= offset + 1e-6), None)


def prepare_one(args) -> dict:
    converted, configs = args
    row, info = converted["row"], converted["score"]
    score = Score(converted["midi"])
    genre, mood = tags_to_labels(row)
    output = {}
    for mode, cfg in configs.items():
        if mode not in _TOKENIZERS:
            _TOKENIZERS[mode] = TuneTokenizer(cfg["tokenizer"])
        tok = _TOKENIZERS[mode]
        rng = random.Random(int(stable_fraction(row["path"])*1e9))
        taken, windows, counts = [], [], collections.Counter()
        for lo, hi, bars, num, den in candidates(info["bars"], cfg["window_bars"], rng):
            if len(windows) >= cfg["max_windows_per_file"]:
                break
            if any(lo < b and a < hi for a, b in taken):
                continue
            counts["candidates"] += 1
            mark = _last_event(info["tempos"], lo)
            qpm = mark[1] if mark else None
            crop = crop_score(score, round(lo*score.tpq), round(hi*score.tpq), num, den, qpm or 120.)
            if mode == "ensemble" and peak_polyphony(score_notes(crop)) > 64:
                counts["excess_source_polyphony"] += 1
                continue
            if mode == "melody":
                lead = reduce(crop, "melody")
                if lead is None:
                    counts["no_melody_track"] += 1
                    continue
                notes, program = lead
                ex = Excerpt(score.tpq, num, den, qpm or 120., program, notes, bars)
                families, drums = [program_to_family(program)], False
            else:
                parts, percussion = group_families(crop, max_poly=cfg.get("max_polyphony", 6))
                names = [f for f, ns in sorted(parts.items(), key=lambda x: -len(x[1])) if len(ns) >= 8][:4]
                ex = EnsembleExcerpt(score.tpq, num, den, qpm or 120., {f: parts[f] for f in names}, percussion, bars)
                notes, families, drums = ex.pitched_notes, ex.families, bool(percussion)
            reason, detected, corr = quality_reason(notes, score.tpq, cfg["min_notes_per_window"])
            if reason:
                counts[reason] += 1
                continue
            attrs = MusicAttributes(key=detected, tempo_bpm=qpm, meter=f"{num}/{den}", bars=bars,
                                    instrument=families[0] if families else None,
                                    instruments=families if mode == "ensemble" else None,
                                    drums=drums if mode == "ensemble" else None, genre=genre, mood=mood)
            try:
                ids = tok.encode(ex.to_score(), attrs)
            except Exception:
                counts["tokenization_error"] += 1
                continue
            if len(ids) > cfg["max_seq_len"]:
                counts["too_many_tokens"] += 1
                continue
            if len(ids) <= tok.prompt_len + 4:
                counts["empty_encoding"] += 1
                continue
            agreed = signature_agrees(detected, _last_event(info["keys"], lo))
            counts["score_key_agrees"] += agreed
            counts["accepted"] += 1
            taken.append((lo, hi))
            windows.append({"ids": np.asarray(ids, dtype=np.uint16), "attrs": attrs.model_dump(),
                            "source_start_quarters": lo, "key_correlation": corr, "score_key_agrees": agreed})
        if not windows:
            counts["files_without_windows"] += 1
        output[mode] = {"windows": windows, "counts": counts}
    return {"source": row["path"], "cluster": row.get("best_path") or row["path"],
            "split": source_split(row), "modes": output}


def safe_prepare_one(args) -> dict:
    try:
        return prepare_one(args)
    except Exception as exc:
        return {"error": f"windows_{type(exc).__name__}", "source": args[0]["row"]["path"],
                "message": str(exc)[:200]}


def convert_and_prepare(args):
    row, root, cache, configs = args
    has_timer = hasattr(signal, "SIGALRM")
    previous = None
    if has_timer:
        previous = signal.signal(signal.SIGALRM, _score_timeout)
        signal.setitimer(signal.ITIMER_REAL, 45.)
    try:
        converted = convert_one((row, root, cache))
        return converted if "error" in converted else safe_prepare_one((converted, configs))
    except ScoreTimeout:
        return {"error": "score_timeout", "source": row["path"]}
    finally:
        if has_timer:
            signal.setitimer(signal.ITIMER_REAL, 0.)
            signal.signal(signal.SIGALRM, previous)
        gc.collect()  # music21 stream/site graphs contain cycles; release them between scores


def mix_replay(primary: Path, replay: Path, dest: Path, fraction: float = .30, seed: int = 0):
    """Materialize a fixed window mixture; validation/test stay pure held-out PDMX."""
    if not 0 <= fraction < 1:
        raise ValueError("Replay fraction must be in [0, 1)")
    if dest.resolve() in (primary.resolve(), replay.resolve()):
        raise ValueError("Mixed output must be a new directory")
    if (dest / "meta.json").exists():
        raise FileExistsError(f"Already prepared: {dest}")
    meta = load_json(primary / "meta.json")
    tok, other = TuneTokenizer(meta["tokenizer"]), TuneTokenizer(load_json(replay/"meta.json")["tokenizer"])
    if tok.tokens != other.tokens:
        raise ValueError("Replay tokenizer does not match")
    dest.mkdir(parents=True, exist_ok=True)
    base = np.load(primary/"index_train.npy")
    source_index = np.load(replay/"index_train.npy")
    count = round(len(base)*fraction/(1-fraction))
    if count > len(source_index):
        raise ValueError("Replay pool too small; increase the original training subset")
    order = np.random.default_rng(seed).choice(len(source_index), count, replace=False)
    shutil.copyfile(primary/"tokens_train.bin", dest/"tokens_train.bin")
    index = base.tolist()
    offset = (dest/"tokens_train.bin").stat().st_size//2
    tokens = np.memmap(replay/"tokens_train.bin", mode="r", dtype=np.uint16)
    with (dest/"tokens_train.bin").open("ab") as out:
        for i in order:
            start, length = source_index[i]
            out.write(tokens[start:start+length].tobytes())
            index.append([offset, int(length)])
            offset += int(length)
    np.save(dest/"index_train.npy", np.asarray(index, dtype=np.int64).reshape(-1, 2))
    np.save(dest/"replay_source_indices.npy", order)
    for split in ("val", "test"):
        for stem, suffix in (("tokens", "bin"), ("index", "npy"), ("files", "jsonl")):
            shutil.copyfile(primary/f"{stem}_{split}.{suffix}", dest/f"{stem}_{split}.{suffix}")
    shutil.copyfile(primary/"files_train.jsonl", dest/"files_train.jsonl")
    with (dest/"files_train.jsonl").open("a", encoding="utf-8") as out:
        for j, i in enumerate(order):
            start, length = source_index[i]
            attrs = tok.attrs_from_prompt(tokens[start:start+tok.prompt_len].tolist())
            out.write(json.dumps({"location": f"MidiCaps:train:{int(i)}", "caption": "",
                                  "attrs": attrs.model_dump(), "token_index": len(base)+j,
                                  "source_dataset": "MidiCaps", "n_windows": 1})+"\n")
    meta["windows"] = {**meta["windows"], "train": len(index)}
    meta["replay"] = {"primary": str(primary), "source": str(replay), "seed": seed,
                      "primary_train": len(base), "replay_train": count,
                      "fraction": count/len(index), "val_test": "PDMX only"}
    save_json(meta, dest/"meta.json")
    return meta


def prepare(root: Path, audit_dir: Path, workers: int = 4, limit: int | None = None,
            out_root: Path | None = None):
    if workers < 1:
        raise ValueError("workers must be positive")
    configs = {"melody": load_yaml("configs/data.yaml"), "ensemble": load_yaml("configs/data_ensemble.yaml")}
    configs["ensemble"]["tokenizer"]["mode"] = "ensemble"
    rows = list(read_jsonl(audit_dir/"scores.jsonl"))
    random.Random(0).shuffle(rows)
    if limit:
        rows = rows[:limit]
    cache = root.parent/"converted"
    cache.mkdir(parents=True, exist_ok=True)
    out_root = out_root or resolve("data/processed")
    outputs = {m: out_root/("pdmx" if m == "melody" else "pdmx_ensemble") for m in configs}
    for dest in outputs.values():
        if (dest/"meta.json").exists():
            raise FileExistsError(f"Already prepared: {dest}")
        dest.mkdir(parents=True, exist_ok=True)
    bins = {(m,s): (p/f"tokens_{s}.bin").open("wb") for m,p in outputs.items() for s in SPLITS}
    files = {(m,s): (p/f"files_{s}.jsonl").open("w",encoding="utf-8") for m,p in outputs.items() for s in SPLITS}
    indices = {(m,s): [] for m in configs for s in SPLITS}
    offsets = collections.Counter()
    stats = {m: collections.Counter() for m in configs}
    errors = collections.Counter()
    error_rows = []
    started = time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            # Keep a bounded queue busy even when one unusually large score is slow.
            # Membership/splits/window choices are deterministic; write order is completion order.
            remaining = iter(rows)
            pending = set()
            def submit_next():
                row = next(remaining, None)
                if row is not None:
                    pending.add(pool.submit(convert_and_prepare, (row,str(root),str(cache),configs)))
            for _ in range(workers*2):
                submit_next()
            completed = 0
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.remove(future)
                    result = future.result()
                    submit_next()
                    completed += 1
                    if "error" in result:
                        errors[result["error"]] += 1
                        error_rows.append(result)
                    else:
                        split = result["split"]
                        for mode, mode_result in result["modes"].items():
                            stats[mode].update(mode_result["counts"])
                            for window in mode_result["windows"]:
                                ids = window.pop("ids")
                                key = mode,split
                                index = len(indices[key])
                                bins[key].write(ids.tobytes())
                                indices[key].append((offsets[key],len(ids)))
                                offsets[key] += len(ids)
                                record = {**window,"location":result["source"],"source_cluster":result["cluster"],
                                          "token_index":index,"caption":"","n_windows":1}
                                files[key].write(json.dumps(record)+"\n")
                    if completed % 64 == 0 or completed == len(rows):
                        print(f"prepared {completed}/{len(rows)} scores; "
                              f"windows { {m:sum(len(indices[m,s]) for s in SPLITS) for m in configs} }; "
                              f"conversion failures {dict(errors)}; seconds {time.monotonic()-started:.0f}",flush=True)
    finally:
        for handle in (*bins.values(),*files.values()):
            handle.close()
    for mode,dest in outputs.items():
        tok = TuneTokenizer(configs[mode]["tokenizer"])
        for split in SPLITS:
            np.save(dest/f"index_{split}.npy",np.asarray(indices[mode,split],dtype=np.int64).reshape(-1,2))
        save_json({"tokenizer":tok.config,"vocab_size":tok.vocab_size,"prompt_len":tok.prompt_len,
                   "windows":{s:len(indices[mode,s]) for s in SPLITS},"tokens":{s:offsets[mode,s] for s in SPLITS},
                   "stats":dict(stats[mode]),"conversion_failures":dict(errors),"scores_selected":len(rows),
                   "quality_filters":{"onset_grid_fraction":.85,"minimum_key_correlation":.5,
                                      "max_polyphony":32,"max_source_ensemble_polyphony":64,
                                      "pitch_range":[21,109],"minimum_notes":configs[mode]["min_notes_per_window"]},
                   "split":"5% test, 5% validation, by best_path composition cluster", "config":configs[mode],
                   "record_order":"worker completion; membership/window sampling/splits fixed by source path",
                   "seconds":time.monotonic()-started},dest/"meta.json")
    save_json(error_rows,audit_dir/"conversion_errors.json")
    return outputs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=resolve("data/raw/pdmx/record-14648209"))
    ap.add_argument("--audit-dir",type=Path,default=resolve("outputs/pdmx_audit"))
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--limit",type=int)
    ap.add_argument("--out-root",type=Path)
    ap.add_argument("--mix",action="store_true")
    ap.add_argument("--replay-root",type=Path,default=resolve("data/processed"))
    args=ap.parse_args(argv)
    outputs=prepare(args.root,args.audit_dir,args.workers,args.limit,args.out_root)
    if args.mix:
        for mode,primary in outputs.items():
            replay=args.replay_root/("midicaps_replay" if mode=="melody" else "midicaps_ensemble_replay")
            if not replay.exists():
                replay=resolve("data/processed/"+("midicaps" if mode=="melody" else "midicaps_ensemble"))
            mix_replay(primary,replay,primary.with_name(primary.name+"_mixed"))


if __name__ == "__main__":
    main()
