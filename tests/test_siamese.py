import numpy as np
import pytest

torch = pytest.importorskip("torch")

from train_siamese import SiameseEncoder, contrastive_loss, sample_pairs


def test_siamese_encoder_returns_normalized_embeddings():
    model = SiameseEncoder(in_channels=1, embedding_size=8, width=4)
    embeddings = model(torch.randn(3, 1, 400))

    assert embeddings.shape == (3, 8)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(3), atol=1e-5)


def test_contrastive_loss_rewards_close_genuine_and_distant_impostor_pairs():
    anchor = torch.tensor([[1.0, 0.0]])
    close = torch.tensor([[0.99, 0.01]])
    distant = torch.tensor([[0.0, 1.0]])

    genuine_close_loss = contrastive_loss(anchor, close, torch.tensor([1.0]))
    genuine_distant_loss = contrastive_loss(anchor, distant, torch.tensor([1.0]))
    impostor_close_loss = contrastive_loss(anchor, close, torch.tensor([0.0]))
    impostor_distant_loss = contrastive_loss(anchor, distant, torch.tensor([0.0]))

    assert genuine_close_loss < genuine_distant_loss
    assert impostor_distant_loss < impostor_close_loss


def test_pair_sampler_balances_labels_and_avoids_overlapping_positive_windows():
    pool = {
        10: np.arange(12, dtype=np.float32).reshape(6, 2, 1),
        20: (100 + np.arange(12, dtype=np.float32)).reshape(6, 2, 1),
    }

    first, second, same = sample_pairs(pool, pair_count=20, rng=np.random.default_rng(4))

    assert np.count_nonzero(same) == 10
    for index, is_genuine in enumerate(same):
        first_id = int(first[index, 0, 0] // 100)
        second_id = int(second[index, 0, 0] // 100)
        assert (first_id == second_id) == bool(is_genuine)
        if is_genuine:
            first_window = int(first[index, 0, 0] % 100 // 2)
            second_window = int(second[index, 0, 0] % 100 // 2)
            assert abs(first_window - second_window) > 1
