"""Padding, caching and masks, on a tiny random model. No download."""
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from posttrain.losses import sft_loss
from posttrain.model import generate, score


@pytest.fixture(scope="module")
def tiny():
    vocab = {"<pad>": 0, "<eos>": 1} | {w: i + 2 for i, w in enumerate("abcdefghijklmn")}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>")
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, pad_token_id=0, bos_token_id=None, eos_token_id=1))
    return model.eval(), tok


def test_score_ignores_padding_and_matches_transformers_loss(tiny):
    model, tok = tiny
    prompts, answers = ["a b c d e f", "g h"], [[5, 6, 1], [7, 1]]
    together, _ = score(model, tok, prompts, answers)
    for i in range(2):
        alone, mask = score(model, tok, prompts[i:i + 1], answers[i:i + 1])
        assert torch.isclose(alone[0], together[i], atol=1e-5)
        prompt = tok(prompts[i])["input_ids"]
        library = model(input_ids=torch.tensor([prompt + answers[i]]),
                        labels=torch.tensor([[-100] * len(prompt) + answers[i]])).loss
        assert torch.isclose(sft_loss(alone, mask), library, atol=1e-5)


def test_cached_batch_generation_matches_naive_greedy(tiny):
    model, tok = tiny
    prompts = ["a b c d e f", "g h"]
    _, got = generate(model, tok, prompts, max_new=6)
    for prompt, ids in zip(prompts, got):
        row = tok(prompt)["input_ids"]
        for expected in ids:
            best = model(input_ids=torch.tensor([row])).logits[0, -1].argmax().item()
            assert best == expected
            row.append(best)


def test_copies_stay_with_their_prompt(tiny):
    model, tok = tiny
    one, _ = generate(model, tok, ["a b c", "g h"], max_new=5)
    many, _ = generate(model, tok, ["a b c", "g h"], copies=3, max_new=5)
    assert many == [one[0]] * 3 + [one[1]] * 3
