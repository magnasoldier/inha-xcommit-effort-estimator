import pytest
import torch

from ml.models.nn_v1 import NNv1, count_parameters
from ml.models.nn_v2 import NNv2BiLSTM, NNv2CNN
from ml.models.registry import build_model
from xcommit_core.vocab import PAD_ID

VOCAB = 50
META = 5


def make_inputs(batch: int = 4, title_len: int = 6, desc_len: int = 12) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "title": torch.randint(2, VOCAB, (batch, title_len), generator=generator),
        "title_mask": torch.ones(batch, title_len, dtype=torch.bool),
        "desc": torch.randint(2, VOCAB, (batch, desc_len), generator=generator),
        "desc_mask": torch.ones(batch, desc_len, dtype=torch.bool),
        "meta": torch.randn(batch, META, generator=generator),
    }


def small_model() -> NNv2CNN:
    return NNv2CNN(VOCAB, META, embed_dim=8, filters=4)


def test_forward_shape():
    model = small_model().eval()
    assert model(**make_inputs()).shape == (4,)


def test_one_token_title_and_description():
    model = small_model().eval()
    inputs = make_inputs(title_len=1, desc_len=1)
    output = model(**inputs)
    assert output.shape == (4,)
    assert torch.isfinite(output).all()


def test_padding_beyond_mask_does_not_change_output():
    model = small_model().eval()
    inputs = make_inputs(title_len=6, desc_len=12)
    baseline = model(**inputs)
    padded = dict(inputs)
    for key in ("title", "desc"):
        extra = torch.full((4, 5), PAD_ID, dtype=torch.long)
        padded[key] = torch.cat([inputs[key], extra], dim=1)
        padded[f"{key}_mask"] = torch.cat([inputs[f"{key}_mask"], torch.zeros(4, 5, dtype=torch.bool)], dim=1)
    assert torch.allclose(model(**padded), baseline, atol=1e-6)


def test_parameter_count_with_default_sizes():
    model = NNv2CNN(30000, 10)
    count = count_parameters(model)
    print(f"nn_v2_cnn parameters (vocab 30000, meta 10): {count}")
    assert count > 0


def test_registry_builds_both_models():
    first = build_model("nn_v1", {"vocab_size": VOCAB, "meta_dim": META, "embed_dim": 8})
    second = build_model(
        "nn_v2_cnn",
        {
            "vocab_size": VOCAB,
            "meta_dim": META,
            "embed_dim": 8,
            "filters": 4,
            "title_kernels": [2, 3],
            "desc_kernels": [3, 5],
        },
    )
    assert isinstance(first, NNv1)
    assert isinstance(second, NNv2CNN)
    assert second.title_branch.kernels == (2, 3)


def test_registry_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_model("transformer", {})


def test_one_token_text_activates_every_kernel_size():
    torch.manual_seed(0)
    model = NNv2CNN(VOCAB, META, embed_dim=8, filters=16, title_kernels=(2, 3, 4)).eval()
    ids = torch.tensor([[7]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    pooled = model.title_branch(ids, mask, model.embedding).view(3, 16)
    assert (pooled.abs().sum(dim=1) > 0).all()


def test_all_padding_text_pools_to_zero():
    model = small_model().eval()
    ids = torch.zeros(1, 4, dtype=torch.long)
    mask = torch.zeros(1, 4, dtype=torch.bool)
    assert torch.equal(model.desc_branch(ids, mask, model.embedding), torch.zeros(1, 12))


def small_bilstm() -> NNv2BiLSTM:
    return NNv2BiLSTM(VOCAB, META, embed_dim=8, lstm_hidden=6, attention_dim=5)


def test_bilstm_forward_shape():
    model = small_bilstm().eval()
    assert model(**make_inputs()).shape == (4,)


def test_bilstm_one_token_and_all_pad_texts_are_finite():
    model = small_bilstm().eval()
    one_token = model(**make_inputs(title_len=1, desc_len=1))
    assert torch.isfinite(one_token).all()
    inputs = make_inputs()
    inputs["title"] = torch.zeros_like(inputs["title"])
    inputs["title_mask"] = torch.zeros_like(inputs["title_mask"])
    assert torch.isfinite(model(**inputs)).all()


def test_bilstm_padding_beyond_mask_does_not_change_output():
    model = small_bilstm().eval()
    inputs = make_inputs(title_len=6, desc_len=12)
    inputs["title_mask"][1, 4:] = False
    inputs["title"][1, 4:] = PAD_ID
    baseline = model(**inputs)
    padded = dict(inputs)
    for key in ("title", "desc"):
        extra = torch.full((4, 5), PAD_ID, dtype=torch.long)
        padded[key] = torch.cat([inputs[key], extra], dim=1)
        padded[f"{key}_mask"] = torch.cat([inputs[f"{key}_mask"], torch.zeros(4, 5, dtype=torch.bool)], dim=1)
    assert torch.allclose(model(**padded), baseline, atol=1e-6)


def test_bilstm_attention_is_zero_on_masked_positions():
    model = small_bilstm().eval()
    ids = torch.randint(2, VOCAB, (3, 8))
    mask = torch.ones(3, 8, dtype=torch.bool)
    mask[0, 3:] = False
    mask[1, 5:] = False
    ids[~mask] = PAD_ID
    _, weights = model.title_branch.attend(ids, mask, model.embedding)
    assert (weights[~mask] == 0).all()
    assert torch.allclose(weights.sum(dim=1), torch.ones(3))


def test_bilstm_all_pad_attention_uses_first_position_only():
    model = small_bilstm().eval()
    ids = torch.zeros(1, 4, dtype=torch.long)
    mask = torch.zeros(1, 4, dtype=torch.bool)
    _, weights = model.title_branch.attend(ids, mask, model.embedding)
    assert torch.equal(weights, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))


def test_registry_builds_bilstm():
    model = build_model(
        "nn_v2_bilstm",
        {"vocab_size": VOCAB, "meta_dim": META, "embed_dim": 8, "lstm_hidden": 6, "attention_dim": 5},
    )
    assert isinstance(model, NNv2BiLSTM)


def test_cnn_state_dict_keys_are_stable():
    keys = set(small_model().state_dict())
    assert "meta_branch.0.weight" in keys
    assert "head.6.bias" in keys
    assert "title_branch.convs.0.weight" in keys


def dropout_rates(model: torch.nn.Module) -> tuple[float, ...]:
    return tuple(module.p for module in model.modules() if isinstance(module, torch.nn.Dropout))


def test_default_dropout_keeps_legacy_rates():
    assert dropout_rates(small_model()) == (0.2, 0.3, 0.2)
    assert dropout_rates(NNv2BiLSTM(VOCAB, META, embed_dim=8, lstm_hidden=4, attention_dim=4)) == (
        0.2,
        0.3,
        0.2,
    )


def test_configured_dropout_applies_to_every_layer():
    cnn = NNv2CNN(VOCAB, META, embed_dim=8, filters=4, dropout=0.45)
    bilstm = NNv2BiLSTM(VOCAB, META, embed_dim=8, lstm_hidden=4, attention_dim=4, dropout=0.45)
    assert dropout_rates(cnn) == (0.45, 0.45, 0.45)
    assert dropout_rates(bilstm) == (0.45, 0.45, 0.45)


def test_arch_without_dropout_builds_legacy_model():
    arch = {"vocab_size": VOCAB, "meta_dim": META, "embed_dim": 8, "filters": 4}
    assert dropout_rates(build_model("nn_v2_cnn", arch)) == (0.2, 0.3, 0.2)
    assert dropout_rates(build_model("nn_v2_cnn", {**arch, "dropout": 0.1})) == (0.1, 0.1, 0.1)


def test_arch_for_adds_dropout_only_when_configured():
    from ml.config import TrainConfig
    from ml.train import arch_for

    assert "dropout" not in arch_for(TrainConfig(name="x", model="nn_v2_cnn"), 10)
    assert arch_for(TrainConfig(name="x", model="nn_v2_bilstm", v2_dropout=0.3), 10)["dropout"] == 0.3
