"""Score-window filters, replay integrity, MIDI timing, and fresh fine-tuning.

AI attribution: OpenAI Codex, 2026-11-28. See ATTRIBUTION.md.
"""

import hashlib
import json

import numpy as np
import pytest
import torch
from symusic import Score

from tunesmith.data.prepare_pdmx import (candidates, convert_one, mix_replay, peak_polyphony,
                                       quality_reason, signature_agrees, source_split, tags_to_labels)
from tunesmith.model import build_model, save_checkpoint
from tunesmith.paths import load_yaml
from tunesmith.train.train_composer import initialize_weights, train


def test_pickup_and_meter_changes_do_not_shift_windows():
    bars = [[0, 1, 4, 4]] + [[1+4*i, 4, 4, 4] for i in range(8)]
    import random
    assert candidates(bars, [8], random.Random(0)) == [(1, 33, 8, 4, 4)]
    assert not candidates([[4*i, 4, 4, 4] for i in range(7)]+[[28, 3, 3, 4]], [8], random.Random(0))


def test_filters_measure_onsets_and_sustained_polyphony():
    assert peak_polyphony([(0, 480, 60, 80), (240, 480, 64, 80), (480, 120, 67, 80)]) == 2
    assert quality_reason([(0, 120, 60, 80)], 480, 8)[0] == "too_few_notes"
    assert quality_reason([(i*160, 100, 60+i%7, 80) for i in range(12)],480,8)[0] == "off_sixteenth_grid"
    assert quality_reason([(0,120,60+i,80) for i in range(40)],480,8)[0] == "excess_polyphony"
    assert quality_reason([(i*120,120,60+i,80) for i in range(12)],480,8)[0] == "weak_key"
    assert quality_reason([(i*120,120,12,80) for i in range(12)],480,8)[0] == "pitch_or_duration"


def test_labels_do_not_invent_mood_or_major_mode():
    assert tags_to_labels({"genres":"NA","tags":"NA","title":"Happy Classical Piano"}) == (None,None)
    assert tags_to_labels({"genres":"worldmusic","tags":"calm"}) == ("world","calm")
    assert signature_agrees("A minor", [0,0,None])
    assert signature_agrees("C major", [0,0,None])
    assert not signature_agrees("C major", [0,0,"minor"])
    assert source_split({"path":"a","best_path":"work"}) == source_split({"path":"b","best_path":"work"})


def test_musicxml_midi_conversion_preserves_zero_and_measure_starts(tmp_path):
    from music21 import bar, instrument, meter, note, stream, tempo
    song, part = stream.Score(), stream.Part()
    part.insert(0,instrument.Piano())
    part.insert(0,meter.TimeSignature("4/4"))
    part.insert(0,tempo.MetronomeMark(number=72))
    for i in range(64):
        part.append(note.Note("C4",quarterLength=.5))
    song.insert(0,part)
    song.makeMeasures(inPlace=True)
    measures=list(song.parts[0].getElementsByClass(stream.Measure))
    measures[0].leftBarline=bar.Repeat(direction="start")
    measures[-1].rightBarline=bar.Repeat(direction="end",times=2)
    path=tmp_path/"test.mxl"
    song.write("mxl",fp=path)
    row={"mxl":"test.mxl","path":"test.json","n_notes":"64"}
    result=convert_one((row,str(tmp_path),str(tmp_path/"converted")))
    assert "error" not in result, result
    score=Score(result["midi"])
    assert min(n.time for tr in score.tracks for n in tr.notes) == 0
    assert sum(len(tr.notes) for tr in score.tracks) == 64  # no automatic repeat expansion
    assert result["score"]["bars"][1][0] == 4
    assert result["score"]["tempos"][0] == [0,72]
    from pathlib import Path
    Path(result["midi"]).with_suffix(".json").write_text("{")
    assert "error" not in convert_one((row,str(tmp_path),str(tmp_path/"converted")))


def _dataset(path,tok,n):
    path.mkdir()
    seq=np.asarray(tok.null_prompt_ids()+[tok.eos_id],dtype=np.uint16)
    for split,count in (("train",n),("val",1),("test",1)):
        np.tile(seq,count).tofile(path/f"tokens_{split}.bin")
        np.save(path/f"index_{split}.npy",np.asarray([[i*len(seq),len(seq)] for i in range(count)],dtype=np.int64))
        with (path/f"files_{split}.jsonl").open("w") as f:
            for i in range(count):f.write(json.dumps({"token_index":i})+"\n")
    (path/"meta.json").write_text(json.dumps({"tokenizer":tok.config,"vocab_size":tok.vocab_size,
                                           "windows":{"train":n,"val":1,"test":1}}))


def test_replay_is_30_percent_and_never_changes_held_out_data(tmp_path,tok):
    primary,replay,dest=[tmp_path/name for name in ("primary","replay","mixed")]
    _dataset(primary,tok,7)
    _dataset(replay,tok,8)
    before=hashlib.sha256((primary/"tokens_train.bin").read_bytes()).hexdigest()
    meta=mix_replay(primary,replay,dest)
    assert meta["replay"]["fraction"] == .3 and meta["windows"]["train"] == 10
    assert (dest/"tokens_test.bin").read_bytes() == (primary/"tokens_test.bin").read_bytes()
    assert hashlib.sha256((primary/"tokens_train.bin").read_bytes()).hexdigest() == before
    assert len((dest/"files_train.jsonl").read_text().splitlines()) == 10
    with pytest.raises(ValueError,match="new directory"):
        mix_replay(primary,replay,primary)


def test_initialization_resets_steps_and_resume_keeps_optimizer(tmp_path,synth_data,tok):
    cfg=load_yaml("configs/composer_tiny.yaml")
    cfg["model"].update(d_model=8,n_layers=1,dropout=0.)
    source=tmp_path/"source"/"best.pt"
    model=build_model(cfg["model"],tok.vocab_size)
    save_checkpoint(source,model,cfg["model"],tok,{"step":9999,"best_val":0.,
                                                "optimizer":{"obsolete":True},"scheduler":{"obsolete":True}})
    initial=hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="differ"):
        initialize_weights(model,tok,cfg["model"],source,source.parent)
    cfg.update(data_dir=str(synth_data[1]),out_dir=str(tmp_path/"new"),init_checkpoint=str(source),augment={})
    cfg["train"].update(batch_size=2,grad_accum=1,num_workers=0,max_steps=1,warmup_steps=1,
                        eval_every=1,eval_batches=1,log_every=1,save_every=1,amp="off")
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        summary=train(cfg,device_name="cpu")
        assert summary["steps"] == 1 and summary["best_val"] > 0
        source.rename(source.with_name("held.pt"))  # resume must not try to reinitialize
        cfg["train"]["max_steps"]=2
        assert train(cfg,resume=True,device_name="cpu")["steps"] == 2
        ck=torch.load(tmp_path/"new"/"last.pt",weights_only=False)
        assert ck["scheduler"]["last_epoch"] == 2
        assert all(int(s["step"])==2 for s in ck["optimizer"]["state"].values())
        assert hashlib.sha256(source.with_name("held.pt").read_bytes()).hexdigest() == initial
    finally:
        torch.set_num_threads(previous)
