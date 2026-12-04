"""Build the demo piece the web page previews before the first request (src/web/demo/).

    pixi run make-demo

Composes several band candidates with the app's default band model and app settings, keeps
the one closest to real band pieces (every requested part present, at least 95% of the notes
in the requested key, repetition and polyphony in the range of real music), then writes
src/web/demo/demo.json (the same shape as an /api/generate response, with local file names)
and src/web/demo/demo.wav (mono, 22.05 kHz, to keep the file small).

AI attribution: drafted with Claude Code (Claude Opus 5.5), 2026-11-23. See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import json

from ..paths import ROOT, load_yaml
from ..pipeline import TuneSmith
from ..render.render import render_wav
from ..render.synth import read_wav, write_wav

TEXT = "an upbeat pop song in C major with piano, electric guitar and bass, with drums"


def _variety(piece: dict) -> int:
    return len({n["pitch"] for n in piece["notes"]["notes"] if not n.get("drum")})


def _score(piece: dict) -> tuple:
    """Higher is better: hard requirements first, then closeness to real band windows
    (README: repetition about 0.2, about 2.8 notes sounding at once), then variety."""
    m = piece["metrics"]
    ok = (m.get("instrument_recall", 1.0) >= 1.0 and m.get("drums_match", True) is not False
          and m.get("in_scale", 1.0) >= 0.95 and 0.1 <= m.get("repetition", 0.0) <= 0.45)
    return ok, bool(m.get("key_match")), -abs((m.get("polyphony") or 0.0) - 2.8), _variety(piece)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    cfg = load_yaml("configs/app.yaml")
    cfg.update(device=args.device, output_dir="outputs/demo")
    smith = TuneSmith(cfg)
    res = smith.compose(args.text, n=args.candidates, seed=args.seed, mode="ensemble", render=False)
    out = ROOT / "src" / "web" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(res["pieces"]):
        m = p["metrics"]
        print(f"candidate {i}: key {m.get('detected_key')}, in key {m.get('in_scale', 0):.2f}, "
              f"repetition {m.get('repetition', 0):.2f}, polyphony {m.get('polyphony') or 0:.2f}, "
              f"{_variety(p)} distinct pitches, score {_score(p)}")
    piece = max(res["pieces"], key=_score)
    from symusic import Score

    score = Score(str(smith.out_dir / piece["midi"]))
    tmp = smith.out_dir / "demo_stereo.wav"
    render_wav(score, tmp, cfg.get("render", {}).get("soundfont"), sample_rate=22050)
    audio, sr = read_wav(tmp)  # read_wav returns mono
    write_wav(out / "demo.wav", audio, sr)
    score.dump_midi(str(out / "demo.mid"))
    piece.update(wav_url="demo/demo.wav", midi_url="demo/demo.mid")
    demo = {k: res[k] for k in ("mode", "text", "attributes", "composer", "seed")}
    demo["pieces"] = [piece]
    (out / "demo.json").write_text(json.dumps(demo), encoding="utf-8")
    print(f"demo written to {out}: {piece['metrics']}")


if __name__ == "__main__":
    main()
