"""Paired listening prompts, deterministic decoding, and blind clip provenance.

AI attribution: OpenAI Codex, 2026-11-28. See ATTRIBUTION.md.
"""

import json
from pathlib import Path

from tunesmith.attributes import MusicAttributes
from tunesmith.eval import listening


def test_comparison_keeps_null_controls_and_identical_sampling(tmp_path,tok,monkeypatch):
    attrs=MusicAttributes(key="C major",meter="4/4",instrument="piano",bars=8)
    ids=tok.prompt_ids(attrs)+[tok.eos_id]
    calls=[]
    monkeypatch.setattr(listening,"load_checkpoint",lambda path,device:(str(path),tok,{}))
    monkeypatch.setattr(listening,"real_windows",lambda *args:[(ids,attrs)])
    def fake_generate(model,tokenizer,prompts,**options):
        calls.append((model,[a.model_dump() for a in prompts],options))
        return [ids]
    monkeypatch.setattr(listening,"generate",fake_generate)
    def fake_render(score,path,soundfont):
        Path(path).write_bytes(b"RIFF")
    monkeypatch.setattr(listening,"render_wav",fake_render)
    out=tmp_path/"listening"
    listening.main(["--checkpoint","before.pt","--compare-checkpoint","after.pt",
                    "--mode","melody","--n","1","--seed","0","--device","cpu","--out-dir",str(out)])
    assert len(calls)==2 and calls[0][1:]==calls[1][1:]
    assert calls[0][1][0]["tempo_bpm"] is None
    assert calls[0][2]["temperature"]==1 and calls[0][2]["top_p"]==1
    answers=json.loads((out/"answers.json").read_text())
    assert {a["source"] for a in answers}=={"real","before","after"}
    assert {a["clip"] for a in answers}=={"A","B","C"}
    assert len(list(out.glob("*.wav")))==3
    page=(out/"index.html").read_text()
    assert "after PDMX fine-tuning" in page and "<audio controls" in page
