"""Optional integration test; creates a tiny random decoder without downloading weights."""
import pytest
import torch
from inferopt.config import VARIANTS, Workload
from inferopt.model import generation_kwargs


@pytest.mark.hf
def test_tiny_qwen_cache_equivalence():
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from types import SimpleNamespace
    torch.manual_seed(17)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=64, eos_token_id=63, pad_token_id=0)
    model = Qwen2ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(ids)
    w = Workload(prompt_tokens=4, new_tokens=4)
    tok = SimpleNamespace(pad_token_id=0)
    outputs = [model.generate(input_ids=ids, attention_mask=mask,
                              **generation_kwargs(VARIANTS[name], w, tok))
               for name in ("fp16", "no-cache", "static")]
    assert all(torch.equal(outputs[0], x) for x in outputs[1:])
