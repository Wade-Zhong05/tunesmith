"""Excessive phrase repetition is discouraged without banning useful motifs.

AI attribution: OpenAI Codex, 2026-12-04. See ATTRIBUTION.md.
"""

from types import SimpleNamespace

import torch

from tunesmith.attributes import MusicAttributes
from tunesmith.eval.baselines import UniformComposer
from tunesmith.model.generate import generate
from tunesmith.model.repetition import MelodyRepetitionPenalty
from tunesmith.tokenizer import T_PITCH, T_VELOCITY


def test_phrase_may_play_twice_before_soft_penalty():
    guard = MelodyRepetitionPenalty(2.0)
    motif = [60, 62, 64, 65]
    for i in range(11):
        if i in (3, 7):
            assert guard.penalties(i * 8) == {}
        guard.add_note(i * 8, motif[i % 4], 8)
    assert guard.penalties(88) == {65: 2.0}


def test_rhythm_and_duration_changes_are_new_material():
    guard = MelodyRepetitionPenalty(2.0)
    for i in range(11):
        guard.add_note(i * 8, [60, 62, 64, 65][i % 4], 8)
    assert guard.penalties(89) == {}  # changing the next onset avoids an exact loop
    guard.add_note(88, 65, 16)
    assert guard.penalties(96) == {}  # a different last duration changes the context


def test_short_cycle_penalty_starts_before_third_copy():
    guard = MelodyRepetitionPenalty(1.5)
    for i, pitch in enumerate([60, 62, 60, 62]):
        guard.add_note(i * 8, pitch, 8)
    assert guard.penalties(32) == {60: 1.5}
    assert guard.penalties(33) == {}  # a changed onset is not the same loop


class _LoopComposer(UniformComposer):
    """Strongly prefers a fixed four-note phrase, with a plausible alternate pitch."""

    def __init__(self, tok, attrs):
        super().__init__(tok.vocab_size)
        self.cfg = SimpleNamespace(max_seq_len=512)
        self.tok = tok
        self.script = tok.prompt_ids(attrs)
        velocity = next(i for i, kind in enumerate(tok.types) if kind == T_VELOCITY)
        for _ in range(attrs.bars):
            self.script += [tok.token_to_id['Bar_None'], tok.timesig_id('4/4')]
            for pos, pitch in zip([0, 8, 16, 24], [60, 62, 64, 65]):
                self.script += [tok.token_to_id[f'Position_{pos}'], tok.token_to_id[f'Pitch_{pitch}'],
                                velocity, tok.token_to_id['Duration_1.0.8']]
        self.script.append(tok.eos_id)

    def forward(self, idx, past_kv=None, use_cache=False):
        logits = torch.full((*idx.shape, self.tok.vocab_size), -100.0)
        preferred = self.script[min(idx.shape[1], len(self.script) - 1)]
        logits[:, -1, preferred] = 4.0
        if self.tok.types[preferred] == T_PITCH:
            alternate = self.tok.token_to_id[f'Pitch_{int(self.tok.pitch[preferred]) + 2}']
            logits[:, -1, alternate] = 2.5
        return logits, None


def test_generation_breaks_third_loop_and_keeps_batch_grammar(tok):
    attrs = MusicAttributes(key='C major', meter='4/4', bars=8, instrument='piano')
    model = _LoopComposer(tok, attrs)
    old = generate(model, tok, [attrs], temperature=0, repetition_penalty=0)[0]
    fixed = generate(model, tok, [attrs, attrs], temperature=0, repetition_penalty=2.0)
    pitches = lambda seq: [int(tok.pitch[i]) for i in seq if tok.types[i] == T_PITCH]
    original = pitches(old)
    assert original == [60, 62, 64, 65] * 8
    for seq in fixed:
        assert seq[-1] == tok.eos_id and tok.count_bars(seq) == 8
        assert pitches(seq)[:8] == original[:8]  # preserve two motif statements
        assert pitches(seq)[8:12] != original[8:12]
        assert len(tok.decode_for(seq, attrs).tracks[0].notes) == 32
    assert fixed[0] == fixed[1]  # histories do not leak across batch rows


def test_penalty_sampling_remains_reproducible(tok):
    attrs = MusicAttributes(key='C major', meter='4/4', bars=8)
    model = _LoopComposer(tok, attrs)
    kwargs = dict(seed=123, repetition_penalty=2.0)
    assert generate(model, tok, [attrs], **kwargs) == generate(model, tok, [attrs], **kwargs)


def test_app_default_reduces_loops_in_written_midi(tmp_path, tok):
    from symusic import Score

    from tunesmith.paths import load_yaml
    from tunesmith.pipeline import TuneSmith

    attrs = MusicAttributes(key='C major', meter='4/4', bars=8, instrument='piano')
    cfg = load_yaml('configs/app.yaml')
    cfg.update(parser='rules', device='cpu', composer_checkpoint=str(tmp_path / 'missing.pt'),
               fallback_checkpoint=[], fallback_composer='random', output_dir=str(tmp_path / 'out'))
    cfg['render']['soundfont'] = None
    smith = TuneSmith(cfg)
    composer = smith.composer('melody')
    composer.model, composer.tok, composer.trained = _LoopComposer(tok, attrs), tok, True
    fixed = smith.compose(overrides=attrs.model_dump(), temperature=0, render=False)
    cfg['defaults']['melody_repetition_penalty'] = 0
    original = smith.compose(overrides=attrs.model_dump(), temperature=0, render=False)
    pitches = lambda result: [n.pitch for n in Score(str(smith.out_dir / result['pieces'][0]['midi'])).tracks[0].notes]
    assert pitches(fixed)[:8] == pitches(original)[:8]
    # This is a soft penalty: a tied greedy score may still repeat once more.
    assert pitches(fixed)[8:] != pitches(original)[8:]
    assert fixed['pieces'][0]['metrics']['repetition'] < original['pieces'][0]['metrics']['repetition']
    assert fixed['pieces'][0]['metrics']['bars'] == 8
