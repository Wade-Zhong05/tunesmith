"""End-to-end pipeline: text -> attributes -> music -> MIDI / WAV / piano-roll data.

Two composer modes:
- melody:   one monophonic part (`composer_checkpoint`, `fallback_checkpoint`);
- ensemble: up to four instrument families plus drums (`ensemble_checkpoint`,
            `ensemble_fallback`), loaded on first use.

Used by the CLI, the web app and the smoke test. Works before any training: without a
checkpoint a mode falls back to its bigram baseline (if fitted) or the random baseline,
and says so in the result.

AI attribution: drafted with Claude Code (Claude Opus 5.5), 2026-11-10; ensemble mode
added 2026-11-22. Melody loop-penalty integration: OpenAI Codex, 2026-12-04.
See ATTRIBUTION.md.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from .attributes import COMPOSER_MODES, MusicAttributes, program_to_family
from .eval.baselines import BigramComposer, UniformComposer
from .eval.metrics import music_metrics
from .model import load_checkpoint, model_from_checkpoint, pick_device
from .model.generate import generate
from .paths import DATA, load_json, load_yaml, resolve
from .render.pianoroll import notes_for_ui
from .render.render import preload_soundfont, render_wav
from .tokenizer import TuneTokenizer

log = logging.getLogger(__name__)

# where each mode looks for prepared data (for its tokenizer) and its fitted bigram baseline
_MODE_DATA = {"melody": "midicaps", "ensemble": "midicaps_ensemble"}
_MODE_BIGRAM = {"melody": "models/baselines/bigram.npy", "ensemble": "models/baselines/bigram_ensemble.npy"}
_UI_METRICS = ("n_notes", "bars", "detected_key", "key_match", "in_scale", "meter", "repetition",
               "instrument_recall", "drums_match", "n_tracks", "polyphony")


def make_parser(kind: str, cfg: Optional[dict[str, Any]] = None):
    cfg = cfg or load_yaml("configs/app.yaml")
    if kind == "rules":
        from .understand.rules import RuleParser

        return RuleParser()
    if kind == "lm":
        from .understand.lm_parser import LMParser

        return LMParser(cfg["parser_base"], cfg.get("parser_adapter"), cfg.get("parser_mode", "lora"),
                        cfg.get("device", "auto"))
    raise ValueError(f"unknown parser {kind!r}")


def _default_tokenizer(mode: str = "melody") -> TuneTokenizer:
    meta = DATA / "processed" / _MODE_DATA[mode] / "meta.json"
    if meta.exists():
        return TuneTokenizer(load_json(meta)["tokenizer"])
    return TuneTokenizer({"mode": mode} if mode != "melody" else None)


def _as_list(value) -> list[str]:
    if not value:
        return []
    return [value] if isinstance(value, str) else list(value)


def _model_type(meta: dict[str, Any]) -> str:
    """The model type for status lines; checkpoints saved before 2026-11-29 call the Transformer transformer_ref."""
    kind = meta["model_cfg"].get("type", "transformer")
    return "transformer" if kind == "transformer_ref" else kind


@dataclass
class Composer:
    """A loaded composer for one mode."""

    mode: str
    model: Any            # a token language model, or a DiffusionComposer when kind == "diffusion"
    tok: TuneTokenizer
    name: str
    trained: bool
    kind: str = "tokens"
    path: Optional[Path] = None


class TuneSmith:
    def __init__(self, config: str | dict[str, Any] = "configs/app.yaml"):
        self.cfg = load_yaml(config) if isinstance(config, (str, Path)) else dict(config)
        self.device = pick_device(self.cfg.get("device", "auto"))
        self.out_dir = resolve(self.cfg.get("output_dir", "outputs/app"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.parse_lock = threading.Lock()
        self.parse_cache: dict[str, MusicAttributes] = {}
        self.warnings: list[str] = []
        self.composers: dict[str, Composer] = {}
        self.registry: dict[str, list[dict[str, Any]]] = self.cfg.get("models") or {}
        render_cfg = self.cfg.get("render", {})
        preload_soundfont(render_cfg.get("soundfont"), int(render_cfg.get("sample_rate", 44100)))
        self._load_parser()
        melody = self.composer("melody")
        # melody-mode aliases (kept for the CLI, tests and older callers)
        self.model, self.tok, self.composer_name, self.trained = melody.model, melody.tok, melody.name, melody.trained

    # ------------------------------------------------------------ loading

    def _load_parser(self) -> None:
        kind = self.cfg.get("parser", "rules")
        try:
            self.parser = make_parser(kind, self.cfg)
        except Exception as e:
            from .understand.rules import RuleParser

            self.warnings.append(f"LM parser unavailable ({type(e).__name__}); using the rule parser")
            log.warning("parser %s failed to load: %s", kind, e)
            self.parser = RuleParser()
        self.parser_name = getattr(self.parser, "name", kind)

    def composer(self, mode: str = "melody", model_id: Optional[str] = None) -> Composer:
        """The composer for a mode (the default, or a model from the registry), loaded on first use."""
        if mode not in COMPOSER_MODES:
            raise ValueError(f"unknown mode {mode!r}; choose one of {', '.join(COMPOSER_MODES)}")
        key = mode if not model_id else f"{mode}:{model_id}"
        if key not in self.composers:
            entry = self._model_entry(mode, model_id) if model_id else None
            with self.lock:
                if key not in self.composers:
                    self.composers[key] = self._load_named(mode, entry) if entry else self._load_composer(mode)
        return self.composers[key]

    # ------------------------------------------------------------ the model registry (web page picker)

    def _model_entry(self, mode: str, model_id: str) -> dict[str, Any]:
        entry = next((e for e in self.registry.get(mode, []) if e.get("id") == model_id), None)
        if entry is None:
            raise ValueError(f"unknown {mode} model {model_id!r}")
        return entry

    def _entry_path(self, entry: dict[str, Any]) -> Optional[Path]:
        """The first checkpoint of a registry entry that exists."""
        return next((p for p in map(resolve, _as_list(entry.get("checkpoint"))) if p.is_file()), None)

    def models(self, mode: str) -> list[dict[str, Any]]:
        """The registry for a mode, with what the page needs: availability and the default."""
        default = next((p for p in self._checkpoints(mode)[1] if p.is_file()), None)
        out = []
        for e in self.registry.get(mode, []):
            path = self._entry_path(e)
            reason = None
            if path is None:
                reason = "not downloaded"
            elif e.get("gpu_only") and self.device.type == "cpu":
                reason = "needs a GPU"
            out.append({"id": e["id"], "name": e.get("name", e["id"]), "about": e.get("about", ""),
                        "available": reason is None, "reason": reason,
                        "default": path is not None and default is not None and path == default})
        return out

    def _load_named(self, mode: str, entry: dict[str, Any]) -> Composer:
        path = self._entry_path(entry)
        name = entry.get("name", entry["id"])
        if path is None:
            raise ValueError(f"the {name} model is not downloaded")
        if entry.get("gpu_only") and self.device.type == "cpu":
            raise ValueError(f"the {name} model needs a GPU")
        for c in self.composers.values():  # the same file loaded as the default: share it
            if c.path == path and c.mode == mode:
                return c
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if ckpt.get("kind") == "diffusion":
            from .diffusion.composer import DiffusionComposer

            if mode != "ensemble":
                raise ValueError(f"the {name} model writes band pieces only")
            dc = DiffusionComposer.from_checkpoint(ckpt, self.device)
            return Composer(mode, dc, dc.tok, f"diffusion ({path.parent.name}/{path.name})", True, "diffusion", path)
        model, tok, meta = model_from_checkpoint(ckpt, self.device)
        if tok.mode != mode:
            raise ValueError(f"the {name} model is a {tok.mode} model")
        return Composer(mode, model, tok, f"{_model_type(meta)} ({path.parent.name}/{path.name})", True,
                        "tokens", path)

    def _checkpoints(self, mode: str) -> tuple[Optional[Path], list[Path]]:
        """(preferred checkpoint, then every candidate in the order they are tried)."""
        key = "composer_checkpoint" if mode == "melody" else "ensemble_checkpoint"
        primary = self.cfg.get(key, "")
        if self.device.type == "cpu" and self.cfg.get(f"{key}_cpu"):
            primary = self.cfg[f"{key}_cpu"]  # a smaller model where a large one would be slow
        fallback = _as_list(self.cfg.get("fallback_checkpoint" if mode == "melody" else "ensemble_fallback"))
        ckpt = resolve(primary) if primary else None
        return ckpt, ([ckpt] if ckpt else []) + [resolve(f) for f in fallback]

    def _load_composer(self, mode: str) -> Composer:
        ckpt, candidates = self._checkpoints(mode)
        for path in candidates:
            if path.is_file():
                model, tok, meta = load_checkpoint(path, self.device)
                if tok.mode != mode:
                    self.warnings.append(f"{path} is a {tok.mode} checkpoint; skipped for {mode} mode")
                    continue
                if ckpt is not None and path != ckpt:
                    self.warnings.append(f"{mode} checkpoint not found at {ckpt}; using {path}")
                return Composer(mode, model, tok, f"{_model_type(meta)} ({path.parent.name}/{path.name})", True,
                                "tokens", path)
        tok = _default_tokenizer(mode)
        bigram = resolve(_MODE_BIGRAM[mode])
        if self.cfg.get("fallback_composer", "markov") == "markov" and bigram.exists():
            model, name = BigramComposer.load(bigram).to(self.device), "bigram baseline (no trained composer yet)"
        else:
            model, name = UniformComposer(tok.vocab_size).to(self.device), "random baseline (no trained composer yet)"
        self.warnings.append(f"no {mode} composer checkpoint found; using the {name}")
        return Composer(mode, model, tok, name, False)

    def status(self) -> dict[str, Any]:
        """Loaded composers and which checkpoints exist (without loading the ensemble model)."""
        out = {m: {"name": c.name, "trained": c.trained, "loaded": True}
               for m, c in self.composers.items() if ":" not in m}
        if "ensemble" not in out:
            found = next((p for p in self._checkpoints("ensemble")[1] if p.is_file()), None)
            out["ensemble"] = {"name": f"{found.parent.name}/{found.name}" if found else "not loaded yet",
                               "trained": found is not None, "loaded": False}
        return out

    def _model_label(self, mode: str, model_id: Optional[str], comp: Composer) -> dict[str, Any]:
        """{id, name} of the model that answered: the chosen one, or the registry entry of the default."""
        if model_id:
            e = self._model_entry(mode, model_id)
            return {"id": model_id, "name": e.get("name", model_id)}
        for e in self.registry.get(mode, []):
            if comp.path is not None and self._entry_path(e) == comp.path:
                return {"id": e["id"], "name": e.get("name", e["id"])}
        return {"id": None, "name": comp.name}

    # ------------------------------------------------------------ use

    def parse(self, text: str) -> MusicAttributes:
        """Attributes for a description. The language-model parser is deterministic (greedy
        decoding), so results are cached: composing again with the same text skips it."""
        text = text.strip()
        if not text:
            return MusicAttributes()
        with self.parse_lock:
            if text not in self.parse_cache:
                if len(self.parse_cache) >= 256:
                    self.parse_cache.pop(next(iter(self.parse_cache)))
                self.parse_cache[text] = self.parser.parse(text)
            return self.parse_cache[text].model_copy()

    def compose(self, text: str = "", overrides: Optional[dict[str, Any]] = None, n: int = 1,
                seed: Optional[int] = None, temperature: Optional[float] = None, top_k: Optional[int] = None,
                top_p: Optional[float] = None, cfg_scale: Optional[float] = None,
                key_bias: Optional[float] = None, render: bool = True, mode: str = "melody",
                model: Optional[str] = None) -> dict[str, Any]:
        comp = self.composer(mode, model)
        d = self.cfg.get("defaults", {})
        t0 = time.time()
        attrs = self.parse(text).merged(overrides)
        if attrs.lyrics:
            raise ValueError("lyrics mode is not available yet: the instrumental version comes first")
        t_parse = time.time() - t0
        if mode == "ensemble":
            attrs = attrs.model_copy(update={"bars": int(d.get("ensemble_bars", 8))})  # trained on 8-bar windows
        elif attrs.bars is None:
            attrs = attrs.model_copy(update={"bars": int(d.get("bars", 16))})
        seed = int(seed) if seed is not None else int(time.time() * 1000) % 1_000_000
        playback = attrs if attrs.tempo_bpm else attrs.model_copy(update={"tempo_bpm": 100})
        with self.lock:
            if comp.kind == "diffusion":  # whole 8-bar rolls at once; guidance only, no sampling filters
                scores = comp.model.compose([playback] * n, seed=seed, cfg_scale=cfg_scale)
                written = [(sc, comp.model.spec.bars) for sc in scores]
            else:
                seqs = generate(comp.model, comp.tok, [attrs] * n,
                                temperature=d.get("temperature", 1.0) if temperature is None else temperature,
                                top_k=d.get("top_k", 0) if top_k is None else top_k,
                                top_p=d.get("top_p", 1.0) if top_p is None else top_p,
                                cfg_scale=(d.get("cfg_scale", 1.5) if cfg_scale is None else cfg_scale)
                                if comp.trained else 1.0,
                                key_bias=d.get("key_bias", 1.0) if key_bias is None else key_bias,
                                repetition_penalty=d.get("melody_repetition_penalty", 0.0)
                                if mode == "melody" and comp.trained else 0.0,
                                seed=seed)
                written = [(comp.tok.decode_for(ids, playback), comp.tok.count_bars(ids)) for ids in seqs]
        t_gen = time.time() - t0 - t_parse
        rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        pieces = []
        render_cfg = self.cfg.get("render", {})
        for k, (score, n_bars) in enumerate(written):
            midi = self.out_dir / f"{rid}_{k}.mid"
            score.dump_midi(str(midi))
            metrics = music_metrics(score, attrs, n_bars, ensemble=comp.tok.ensemble)
            piece: dict[str, Any] = {
                "midi": midi.name,
                "notes": notes_for_ui(score),
                "metrics": {k2: v for k2, v in metrics.items() if k2 in _UI_METRICS},
                "tracks": [{"family": "drums" if t.is_drum else (program_to_family(int(t.program)) or t.name),
                            "program": int(t.program), "is_drum": bool(t.is_drum), "n_notes": len(t.notes)}
                           for t in sorted(score.tracks, key=lambda t: t.is_drum) if len(t.notes)],
            }
            if render:
                wav = self.out_dir / f"{rid}_{k}.wav"
                piece["engine"] = render_wav(score, wav, render_cfg.get("soundfont"),
                                             int(render_cfg.get("sample_rate", 44100)))
                piece["wav"] = wav.name
            pieces.append(piece)
        return {
            "id": rid,
            "mode": mode,
            "text": text,
            "attributes": attrs.model_dump(),
            "playback_tempo": playback.tempo_bpm,
            "parser": self.parser_name,
            "composer": comp.name,
            "model": self._model_label(mode, model, comp),
            "trained": comp.trained,
            "seed": seed,
            "pieces": pieces,
            "timings": {"parse_s": round(t_parse, 3), "generate_s": round(t_gen, 3),
                        "total_s": round(time.time() - t0, 3)},
            "warnings": list(self.warnings),
        }
