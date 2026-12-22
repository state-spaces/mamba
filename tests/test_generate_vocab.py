import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

GENERATION = Path(__file__).resolve().parents[1] / "mamba_ssm" / "utils" / "generation.py"
SPEC = importlib.util.spec_from_file_location("mamba_generation", GENERATION)
generation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generation)


def test_sample_can_pick_a_padded_vocab_id():
    logits = torch.full((1, 50288), -10.0)
    logits[0, 50280] = 10.0
    token = generation.sample(logits, top_k=1)
    assert int(token.item()) == 50280


def test_generate_passes_config_vocab_size(monkeypatch):
    seen = {}

    def fake_decode(input_ids, model, max_length, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(sequences=input_ids, scores=None)

    monkeypatch.setattr(generation, "decode", fake_decode)

    class Model(generation.GenerationMixin):
        config = SimpleNamespace(vocab_size=50277)

    Model().generate(torch.zeros(1, 2, dtype=torch.long), max_length=4)
    assert seen["vocab_size"] == 50277
