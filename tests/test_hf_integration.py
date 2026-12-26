"""End-to-end HuggingFace integration tests for GeoKVHFCache on real pretrained LLM."""

from __future__ import annotations

import os
import pathlib
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

if not torch.cuda.is_available():
    pytest.skip("CUDA GPU required for HF GeoKV integration tests", allow_module_level=True)

from geokv.config import GeoKVConfig
from geokv.hf_cache import GeoKVHFCache, geokv_patched


def _find_cached_qwen15b() -> bool:
    hub = pathlib.Path.home() / ".cache" / "huggingface" / "hub"
    return (hub / "models--Qwen--Qwen2.5-1.5B-Instruct").exists()


@pytest.fixture(scope="module")
def qwen_model_and_tok():
    if not _find_cached_qwen15b():
        pytest.skip("Qwen/Qwen2.5-1.5B-Instruct not cached locally")
    os.environ["HF_HUB_OFFLINE"] = "1"
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
        use_kernels=False,
    ).eval()
    return model, tok


def test_hf_generate_single_and_chunked_prefill_uses_fused_triton_decode(qwen_model_and_tok) -> None:
    model, tok = qwen_model_and_tok
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers

    prompt = (
        "You are a concise assistant. Remember this secret passcode: 749281.\n"
        + ("The quick brown fox jumps over the lazy dog. " * 220)
        + "\nQuestion: What is the secret passcode? Answer with ONLY the 6 digits:"
    )
    inputs = tok(prompt, return_tensors="pt").to(device)
    prompt_len = inputs.input_ids.shape[1]
    assert prompt_len > 2000

    # BF16 reference greedy generation
    with torch.no_grad():
        ref_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    ref_text = tok.decode(ref_ids[0, prompt_len:], skip_special_tokens=True)

    # GeoKV-BM greedy generation via patched HF model!
    with geokv_patched(model), torch.no_grad():
        cache = GeoKVHFCache(GeoKVConfig(codec="bm", precond_mode="none"), num_layers=num_layers)
        gen_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False, past_key_values=cache)
        gen_text = tok.decode(gen_ids[0, prompt_len:], skip_special_tokens=True)

    assert "749281" in ref_text
    assert "749281" in gen_text, f"GeoKV failed needle recall: got {gen_text!r} vs ref {ref_text!r}"
    # Verify fused Triton decode kernel actually ran on EVERY decode step & layer!
    assert cache.decode_kernel_calls >= num_layers * 15, (
        f"Expected fused decode calls >= {num_layers * 15}, got {cache.decode_kernel_calls}"
    )

    # Chunked prefill (2 chunks) + decode must ALSO recall needle cleanly!
    with geokv_patched(model), torch.no_grad():
        cache_c = GeoKVHFCache(
            GeoKVConfig(codec="bm", precond_mode="none"),
            num_layers=num_layers,
            expected_total_len=prompt_len + 16,
        )
        half = prompt_len // 2
        model(inputs.input_ids[:, :half], past_key_values=cache_c, use_cache=True)
        out2 = model(inputs.input_ids[:, half:], past_key_values=cache_c, use_cache=True)
        next_tok = out2.logits[:, -1:, :].argmax(dim=-1)
        toks = [next_tok.item()]
        for _ in range(15):
            o = model(next_tok, past_key_values=cache_c, use_cache=True)
            next_tok = o.logits[:, -1:, :].argmax(dim=-1)
            toks.append(next_tok.item())
        chunk_text = tok.decode(toks, skip_special_tokens=True)
    assert "749281" in chunk_text, f"Chunked prefill GeoKV failed needle recall: got {chunk_text!r}"


def test_hf_batched_left_padded_generate_and_strict_sub_3bit_memory(qwen_model_and_tok) -> None:
    model, tok = qwen_model_and_tok
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers

    tok.padding_side = "left"
    p1 = (
        "Remember code A=314159.\n"
        + ("Alpha beta gamma delta epsilon. " * 220)
        + "\nWhat is code A? Reply with only the digits:"
    )
    p2 = (
        "Remember code B=271828.\n"
        + ("One two three four five six seven eight. " * 140)
        + "\nWhat is code B? Reply with only the digits:"
    )
    batch = tok([p1, p2], return_tensors="pt", padding=True).to(device)
    prompt_len = batch.input_ids.shape[1]

    with geokv_patched(model), torch.no_grad():
        cache = GeoKVHFCache(GeoKVConfig(codec="bm", precond_mode="none"), num_layers=num_layers)
        out_ids = model.generate(**batch, max_new_tokens=16, do_sample=False, past_key_values=cache)
        ans0 = tok.decode(out_ids[0, prompt_len:], skip_special_tokens=True)
        ans1 = tok.decode(out_ids[1, prompt_len:], skip_special_tokens=True)

    assert "314159" in ans0, f"Batched item 0 failed: {ans0!r}"
    assert "271828" in ans1, f"Batched item 1 failed: {ans1!r}"

    # Verify model-wide true allocated memory at 4K+ context is strictly < 3.0 bits/elem!
    long_ids = torch.randint(100, 10000, (1, 4096), device=device)
    with geokv_patched(model), torch.no_grad():
        cache4k = GeoKVHFCache(GeoKVConfig(codec="bm", precond_mode="none"), num_layers=num_layers)
        out_pre = model(long_ids, past_key_values=cache4k, use_cache=True)
        nxt = out_pre.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(32):
            out_s = model(nxt, past_key_values=cache4k, use_cache=True)
            nxt = out_s.logits[:, -1:, :].argmax(dim=-1)
        mb = cache4k.measure_allocated_memory()
    assert mb.true_bits_per_elem < 3.0, f"Real HF 4K+32 streaming rate {mb.true_bits_per_elem:.4f} >= 3.0"
    assert mb.compression_ratio_vs_bf16 > 5.3


def test_hf_prefilled_cache_generate_continuation_no_double_prefill(qwen_model_and_tok) -> None:
    """Regression test for transformers 5.24+ (`not all(cache.is_linear)`):
    continuing `model.generate(inp, attention_mask=..., past_key_values=cache)` after manual
    chunked prefill must NEVER re-prefill the full prompt a second time.
    """
    from geokv.hf_baselines import BaselineConfig, BaselineHFCache, baseline_patched

    model, tok = qwen_model_and_tok
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    inp = torch.randint(100, 5000, (1, 128), device=device, dtype=torch.long)
    attn_m = torch.ones_like(inp)

    with geokv_patched(model), torch.no_grad():
        c = GeoKVHFCache(GeoKVConfig(codec="bm", precond_mode="none"), num_layers=num_layers)
        assert not all(c.is_linear), "is_linear must be non-empty [False, ...] so transformers 5.24+ slices cached inputs"
        assert not c.is_croppable
        assert c.batch_size == -1
        _ = model(inp[:, :-1], past_key_values=c, use_cache=True)
        assert c.batch_size == 1
        assert c.get_seq_length() == 127
        _ = model.generate(
            inp, attention_mask=attn_m, max_new_tokens=6, min_new_tokens=6,
            do_sample=False, past_key_values=c, pad_token_id=tok.eos_token_id,
        )
        # Must be 128 + 5 (or 128 + 6), NEVER 127 + 128 + 5 = 260!
        assert 132 <= c.get_seq_length() <= 135, f"Double-prefill bug detected! seq_len={c.get_seq_length()}"

    with baseline_patched(model), torch.no_grad():
        bc = BaselineHFCache(BaselineConfig(method="kivi_4bit", group_size=64, residual_len=128), num_layers=num_layers)
        assert not all(bc.is_linear)
        _ = model(inp[:, :-1], past_key_values=bc, use_cache=True)
        _ = model.generate(
            inp, attention_mask=attn_m, max_new_tokens=6, min_new_tokens=6,
            do_sample=False, past_key_values=bc, pad_token_id=tok.eos_token_id,
        )
        assert 132 <= bc.get_seq_length() <= 135, f"Baseline double-prefill bug! seq_len={bc.get_seq_length()}"
