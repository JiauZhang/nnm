import torch
from torch import nn
from torch.nn import functional as F


def nearest_code(latent, weight, normalize=False):
    """Index of the closest codebook entry; ``normalize`` matches on the unit sphere."""
    flat = latent.reshape(-1, latent.shape[-1])
    if normalize:
        flat = F.normalize(flat)
        weight = F.normalize(weight)
    distances = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ weight.t() + weight.pow(2).sum(1)
    return distances.argmin(1).reshape(latent.shape[:-1])


class EmbeddingCodebook(nn.Module):
    """Codebook stored directly as ``weight`` instead of the EMA pair."""

    def __init__(self, dim, codebook_size, normalize=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(codebook_size, dim))
        self.normalize = normalize

    def decode(self, codes):
        return F.embedding(codes, self.weight)

    def encode(self, latent):
        return nearest_code(latent, self.weight, self.normalize)


class EuclideanCodebook(nn.Module):
    def __init__(self, dim, codebook_size, epsilon=1e-5):
        super().__init__()
        self.epsilon = epsilon
        self.cluster_usage = nn.Parameter(torch.ones(codebook_size))
        self.embedding_sum = nn.Parameter(torch.zeros(codebook_size, dim))

    @property
    def weights(self):
        return self.embedding_sum / self.cluster_usage.clamp(min=self.epsilon)[:, None]

    def decode(self, codes):
        return F.embedding(codes, self.weights)

    def encode(self, latent):
        return nearest_code(latent, self.weights)


class VectorQuantizer(nn.Module):
    def __init__(self, dim, codebook_size, codebook_dim=None, epsilon=1e-5):
        super().__init__()
        codebook_dim = dim if codebook_dim is None else codebook_dim
        self.codebook_size = codebook_size
        self.project_in = nn.Linear(dim, codebook_dim) if codebook_dim != dim else nn.Identity()
        self.project_out = nn.Linear(codebook_dim, dim) if codebook_dim != dim else nn.Identity()
        self._codebook = EuclideanCodebook(codebook_dim, codebook_size, epsilon)

    def decode(self, codes):
        return self.project_out(self._codebook.decode(codes)).transpose(1, 2)

    def encode(self, latent):
        return self._codebook.encode(self.project_in(latent.transpose(1, 2)))

    def quantize(self, hidden):
        codes = self.encode(hidden)
        return self.decode(codes), codes


class ResidualVectorQuantization(nn.Module):
    """Stacked quantizers that keep subtracting the residual, one codebook per layer.

    Codes are laid out as ``[batch, num_quantizers, time]``; each layer projects into
    the same output space so the residuals can be summed.
    """

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    @property
    def codebook_size(self):
        return self.layers[0].codebook_size

    def encode(self, hidden):
        residual = hidden
        total = 0.0
        codes = []
        for layer in self.layers:
            quantized, indices = layer.quantize(residual)
            total = total + quantized
            residual = residual - quantized
            codes.append(indices)
        return total, torch.stack(codes, dim=1)

    def decode(self, codes):
        quantized = 0.0
        for index, layer_codes in enumerate(codes.transpose(0, 1)):
            quantized = quantized + self.layers[index].decode(layer_codes)
        return quantized


class BitwiseResidualVQ(nn.Module):
    def __init__(self, dim, num_quantizers, codebook_dim=None):
        super().__init__()
        codebook_dim = dim if codebook_dim is None else codebook_dim
        self.num_quantizers = num_quantizers
        self.codebook_dim = codebook_dim
        self.project_in = nn.Linear(dim, codebook_dim, bias=False) if codebook_dim != dim else nn.Identity()
        self.project_out = nn.Linear(codebook_dim, dim, bias=False) if codebook_dim != dim else nn.Identity()
        self.codebook = nn.Parameter(torch.zeros(num_quantizers, 2, codebook_dim))

    def decode(self, codes):
        quantizers = torch.arange(self.num_quantizers, device=codes.device)
        embedding = self.codebook[quantizers[None, :], codes].sum(dim=1)
        return self.project_out(embedding)
