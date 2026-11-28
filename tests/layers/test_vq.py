import torch

from nnm.layers.vq import EmbeddingCodebook, EuclideanCodebook, ResidualVectorQuantization, VectorQuantizer, nearest_code


def test_embedding_codebook_round_trip():
    torch.manual_seed(0)
    codebook = EmbeddingCodebook(dim=8, codebook_size=6)
    weight = torch.randn(6, 8)
    codebook.weight.data.copy_(weight)
    latent = weight[torch.tensor([[1, 4], [5, 0]])]
    codes = codebook.encode(latent)
    assert codes.tolist() == [[1, 4], [5, 0]]
    assert torch.equal(codebook.decode(codes), latent)


def test_normalized_lookup_matches_cosine_similarity():
    torch.manual_seed(1)
    weight = torch.randn(5, 8)
    latent = torch.randn(2, 3, 8) * 4.0
    unit_latent = torch.nn.functional.normalize(latent, dim=-1)
    expected = (unit_latent @ torch.nn.functional.normalize(weight, dim=-1).t()).argmax(-1)
    assert torch.equal(nearest_code(latent, weight, normalize=True), expected)


def test_ema_codebook_decode_uses_averaged_weights():
    codebook = EuclideanCodebook(dim=4, codebook_size=3)
    codebook.embedding_sum.data.copy_(torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 8.0]]))
    codebook.cluster_usage.data.copy_(torch.tensor([2.0, 4.0, 8.0]))
    expected = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    assert torch.allclose(codebook.decode(torch.tensor([0, 1, 2])), expected)


def test_residual_container_sums_layers_and_matches_its_codes():
    torch.manual_seed(5)
    layers = [VectorQuantizer(dim=8, codebook_size=6) for _ in range(3)]
    for layer in layers:
        layer._codebook.embedding_sum.data.copy_(torch.randn(6, 8))
    container = ResidualVectorQuantization(layers).eval()
    hidden = torch.randn(2, 8, 5)
    with torch.no_grad():
        quantized, codes = container.encode(hidden)
        restored = container.decode(codes)
    assert codes.shape == (2, 3, 5)
    assert torch.allclose(quantized, restored, atol=1e-6)
    assert container.codebook_size == 6


def test_residual_container_takes_codes_batch_first():
    torch.manual_seed(6)
    layers = [VectorQuantizer(dim=4, codebook_size=5) for _ in range(2)]
    for layer in layers:
        layer._codebook.embedding_sum.data.copy_(torch.randn(5, 4))
    container = ResidualVectorQuantization(layers).eval()
    codes = torch.tensor([[[0, 1, 2], [3, 4, 0]]])
    with torch.no_grad():
        merged = container.decode(codes)
    expected = layers[0].decode(codes[:, 0]) + layers[1].decode(codes[:, 1])
    assert torch.allclose(merged, expected, atol=1e-6)
