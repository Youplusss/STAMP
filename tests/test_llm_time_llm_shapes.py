import torch

from model.llm_time_llm import TimeLLMForecast, TimeLLMTSADConfig


class _DummyLLM(torch.nn.Module):
    def __init__(self, d_llm: int = 16, vocab: int = 64, max_positions: int = 64):
        super().__init__()
        self.config = type("Cfg", (), {"vocab_size": vocab, "n_positions": max_positions, "n_embd": d_llm, "hidden_size": d_llm})()
        self.emb = torch.nn.Embedding(vocab, d_llm)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds=None, use_cache=False, **kwargs):
        # behave like transformers model output
        return type("Out", (), {"last_hidden_state": inputs_embeds})()


class _DummyTok:
    def __call__(self, prompts, return_tensors=None, padding=None, truncation=None, max_length=None, **kwargs):
        b = len(prompts)
        L = min(8, int(max_length or 8))
        return {"input_ids": torch.zeros((b, L), dtype=torch.long)}


def _make_model(seq_len: int, pred_len: int, enc_in: int, patch_len: int, stride: int, patch_mode: str):
    cfg = TimeLLMTSADConfig(
        seq_len=seq_len,
        pred_len=pred_len,
        enc_in=enc_in,
        patch_len=patch_len,
        stride=stride,
        patch_mode=patch_mode,
        d_model=8,
        d_ff=8,
        n_heads=2,
        dropout=0.0,
        llm_model="dummy",
        llm_backend="gpt2",
        llm_layers=1,
        llm_pretrained=False,
        llm_dtype="float32",
        prompt_mode="none",
        prompt_max_length=16,
    )
    m = TimeLLMForecast(cfg)
    # monkeypatch HF components so tests don't need transformers weights
    m.tokenizer = _DummyTok()
    m.llm_model = _DummyLLM(d_llm=16, vocab=64, max_positions=64)
    for p in m.llm_model.parameters():
        p.requires_grad = False
    m.llm_hidden_size = 16
    m.llm_max_positions = 64
    # rebuild layers that depend on llm_hidden_size
    m.reprogramming_layer = type(m.reprogramming_layer)(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_keys=cfg.d_model // cfg.n_heads,
        d_llm=m.llm_hidden_size,
        attn_dropout=cfg.dropout,
    )
    m.vocab_size = 64
    m.mapping_layer = torch.nn.Linear(m.vocab_size, m.num_tokens)
    return m


def test_forward_channel_mode_shape():
    torch.manual_seed(0)
    m = _make_model(seq_len=12, pred_len=3, enc_in=5, patch_len=4, stride=2, patch_mode="channel")
    x = torch.randn(2, 12, 5)
    y = m(x)
    assert tuple(y.shape) == (2, 3, 5)


def test_forward_multivar_mode_shape():
    torch.manual_seed(0)
    m = _make_model(seq_len=12, pred_len=3, enc_in=5, patch_len=4, stride=2, patch_mode="multivar")
    x = torch.randn(2, 12, 5)
    y = m(x)
    assert tuple(y.shape) == (2, 3, 5)
