import torch

from model.mim_net import MIMNet


def test_mimnet_accepts_aux_disabled():
    model = MIMNet(
        engineered_dim=12,
        aux_dim=4,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        embedding_dim=16,
        use_aux=False,
    )

    raw = torch.randn(2, 32, 7)
    engineered = torch.randn(2, 32, 12)
    dt_cum = torch.randn(2, 32)
    padding_mask = torch.zeros(2, 32, dtype=torch.bool)
    aux = torch.randn(2, 4)

    out = model(raw, engineered, dt_cum, padding_mask, aux)

    assert "logits" in out
    assert model.use_aux is False
    assert out["embedding"].shape == (2, 16)
    assert out["logits"].shape == (2,)
