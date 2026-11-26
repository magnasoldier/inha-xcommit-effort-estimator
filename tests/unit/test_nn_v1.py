import torch

from ml.models.nn_v1 import NNv1, count_parameters
from ml.seed import set_seed

VOCAB = 50
META = 5


def make_inputs(batch: int = 4, title_len: int = 6, desc_len: int = 10) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "title": torch.randint(2, VOCAB, (batch, title_len), generator=generator),
        "title_mask": torch.ones(batch, title_len, dtype=torch.bool),
        "desc": torch.randint(2, VOCAB, (batch, desc_len), generator=generator),
        "desc_mask": torch.ones(batch, desc_len, dtype=torch.bool),
        "meta": torch.randn(batch, META, generator=generator),
    }


def test_forward_shape():
    model = NNv1(VOCAB, META, embed_dim=8, hidden_dim=16)
    assert model(**make_inputs()).shape == (4,)


def test_all_padding_row_is_finite():
    model = NNv1(VOCAB, META, embed_dim=8, hidden_dim=16)
    inputs = make_inputs()
    inputs["desc"][1] = 0
    inputs["desc_mask"][1] = False
    inputs["title"][2] = 0
    inputs["title_mask"][2] = False
    assert torch.isfinite(model(**inputs)).all()


def test_masked_mean_all_padding_is_zero():
    embedded = torch.randn(2, 3, 4)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    assert torch.equal(NNv1.masked_mean(embedded, mask), torch.zeros(2, 4))


def test_padding_embedding_gets_zero_gradient():
    model = NNv1(VOCAB, META, embed_dim=8, hidden_dim=16)
    inputs = make_inputs()
    inputs["desc"][:, -3:] = 0
    inputs["desc_mask"][:, -3:] = False
    model(**inputs).sum().backward()
    assert torch.count_nonzero(model.embedding.weight.grad[0]) == 0
    assert torch.count_nonzero(model.embedding.weight.grad[1:]) > 0


def test_count_parameters_positive():
    assert count_parameters(NNv1(VOCAB, META, embed_dim=8, hidden_dim=16)) > 0


def test_same_seed_same_outputs():
    inputs = make_inputs()
    set_seed(1)
    first = NNv1(VOCAB, META, embed_dim=8, hidden_dim=16).eval()
    set_seed(1)
    second = NNv1(VOCAB, META, embed_dim=8, hidden_dim=16).eval()
    assert torch.equal(first(**inputs), second(**inputs))


def test_overfits_tiny_batch():
    set_seed(0)
    model = NNv1(VOCAB, META, embed_dim=16, hidden_dim=32, dropout=0.0)
    inputs = make_inputs(batch=16)
    targets = torch.arange(1, 17, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.MSELoss()
    initial = loss_fn(model(**inputs), targets).item()
    for _ in range(300):
        optimizer.zero_grad()
        loss = loss_fn(model(**inputs), targets)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1 * initial
