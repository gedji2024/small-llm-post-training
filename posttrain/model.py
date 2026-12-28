"""Load the model, add LoRA, build batches and generate answers."""
from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from posttrain.incidents import FAULTS, NORMAL, Incident, render
from posttrain.losses import answer_logprobs

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"  # Apache-2.0
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
RULEBOOK = "You diagnose server incidents. Faults, their actions and their signs:\n" + "\n".join(
    f"- {f} -> {a}: " + (", ".join(f"{m} {'low' if v < NORMAL[m][0] else 'high'}"
                                   for m, v in w.items()) or "all metrics normal")
    for f, (a, w, _) in FAULTS.items()) + '\nReply only with JSON: {"fault": "...", "action": "..."}'


def load(lora: bool, seed: int = 0):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    if lora:  # dropout 0: the policy that samples is then exactly the policy that is trained
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    return model, tok


def chat(tok, text: str, system: str = "You diagnose server incidents.", shots: list[tuple[str, str]] = ()) -> str:
    turns = [{"role": "system", "content": system}]
    for q, a in shots:
        turns += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return tok.apply_chat_template(turns + [{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True)


def encode(tok, incidents: list[Incident]) -> tuple[list[str], list[list[int]]]:
    """Prompts as text and labelled answers as token ids, end token included."""
    return ([chat(tok, render(x, "plain")) for x in incidents],
            [tok(x.answer)["input_ids"] + [tok.eos_token_id] for x in incidents])


def score(model, tok, prompts: list[str], answers: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probability of each answer after its prompt, with gradient. Also returns the answer mask.

    Prompts are padded on the left and answers on the right, so all answers start at the same column
    and the large vocabulary layer only runs on the answer positions.
    """
    enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left")
    width = max(map(len, answers))
    ids = torch.tensor([a + [tok.pad_token_id] * (width - len(a)) for a in answers])
    mask = torch.tensor([[1] * len(a) + [0] * (width - len(a)) for a in answers])
    attention = torch.cat([enc["attention_mask"], mask], 1)
    out = model(input_ids=torch.cat([enc["input_ids"], ids], 1), attention_mask=attention,
                position_ids=(attention.cumsum(1) - 1).clamp(min=0), logits_to_keep=width + 1)
    return answer_logprobs(out.logits[:, :-1], ids, mask), mask


@torch.no_grad()
def generate(model, tok, texts: list[str], sample: bool = False, copies: int = 1, max_new: int = 40,
             batch_size: int = 32) -> tuple[list[str], list[list[int]]]:
    """Greedy or temperature-1 answers, `copies` per prompt. Returns texts and token ids, end token included.

    Each prompt is read once; its cache is then repeated for the copies.
    """
    out_text, out_ids = [], []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, padding_side="left")
        attention = enc["attention_mask"]
        out = model(**enc, position_ids=(attention.cumsum(1) - 1).clamp(min=0), use_cache=True, logits_to_keep=1)
        cache, logits = out.past_key_values, out.logits[:, -1].repeat_interleave(copies, 0)
        cache.batch_repeat_interleave(copies)
        attention = attention.repeat_interleave(copies, 0)
        done, tokens = torch.zeros(len(attention), dtype=torch.bool), []
        for _ in range(max_new):
            new = torch.multinomial(logits.softmax(-1), 1) if sample else logits.argmax(-1, keepdim=True)
            tokens.append(new)
            done |= new[:, 0] == tok.eos_token_id
            if done.all():
                break
            attention = torch.cat([attention, torch.ones_like(new)], 1)
            out = model(input_ids=new, attention_mask=attention, position_ids=attention.sum(1, keepdim=True) - 1,
                        past_key_values=cache, use_cache=True)
            logits = out.logits[:, -1]
        for row in torch.cat(tokens, 1).tolist():
            row = row[:row.index(tok.eos_token_id) + 1] if tok.eos_token_id in row else row
            out_ids.append(row)
            out_text.append(tok.decode(row, skip_special_tokens=True).strip())
    return out_text, out_ids
