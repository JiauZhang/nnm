import io
import pickle
import struct
import urllib.request

import pytest
import torch

from conippets.config import Config
from nnm.models.umt5 import UmT5Block, UmT5Encoder

REPO = "Wan-AI/Wan2.2-TI2V-5B"
PTH = "models_t5_umt5-xxl-enc-bf16.pth"
URL = f"https://modelscope.cn/models/{REPO}/resolve/master/{PTH}"


def repo_config():
    return Config(
        **{
            "vocab_size": 256384,
            "dim": 4096,
            "dim_attn": 4096,
            "dim_ffn": 10240,
            "num_heads": 64,
            "num_layers": 24,
            "num_buckets": 32,
            "max_distance": 128,
            "shared_pos": False,
        }
    )


class RemoteZip:
    def __init__(self, url):
        self.url = url
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            self.total = int(response.headers["Content-Range"].split("/")[1])
        tail = self.read_range(self.total - 65536, self.total - 1)
        locator = tail.rfind(b"PK\x06\x07")
        if locator >= 0:
            offset = struct.unpack("<Q", tail[locator + 8 : locator + 16])[0]
            record = self.read_range(offset, offset + 55)
            fields = struct.unpack("<IQHHIIQQQQ", record[:56])
            cd_size, cd_offset = fields[8], fields[9]
        else:
            eocd = tail.rfind(b"PK\x05\x06")
            fields = struct.unpack("<IHHHHIIH", tail[eocd : eocd + 22])
            cd_size, cd_offset = fields[5], fields[6]
        directory = self.read_range(cd_offset, cd_offset + cd_size - 1)
        self.entries = {}
        position = 0
        while position < len(directory) - 4:
            if directory[position : position + 4] != b"PK\x01\x02":
                break
            fields = struct.unpack("<IHHHHHHIIIHHHHHII", directory[position : position + 46])
            compressed, uncompressed = fields[8], fields[9]
            name_len, extra_len, comment_len, local = fields[10], fields[11], fields[12], fields[16]
            name = directory[position + 46 : position + 46 + name_len].decode()
            extra = directory[position + 46 + name_len : position + 46 + name_len + extra_len]
            cursor = 0
            while cursor + 4 <= len(extra):
                header_id, header_len = struct.unpack("<HH", extra[cursor : cursor + 4])
                if header_id == 1:
                    data = extra[cursor + 4 : cursor + 4 + header_len]
                    index = 0
                    if uncompressed == 0xFFFFFFFF:
                        uncompressed = struct.unpack("<Q", data[index : index + 8])[0]
                        index += 8
                    if compressed == 0xFFFFFFFF:
                        compressed = struct.unpack("<Q", data[index : index + 8])[0]
                        index += 8
                    if local == 0xFFFFFFFF:
                        local = struct.unpack("<Q", data[index : index + 8])[0]
                cursor += 4 + header_len
            self.entries[name] = (local, compressed, uncompressed)
            position += 46 + name_len + extra_len + comment_len
        self.prefix = next(name.split("/data/")[0] for name in self.entries if "/data/" in name)
        self.starts = {}

    def read_range(self, start, end):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.read()

    def data_start(self, storage):
        name = f"{self.prefix}/data/{storage}"
        if name not in self.starts:
            local, size, _ = self.entries[name]
            header = self.read_range(local, local + 29)
            fields = struct.unpack("<IHHHHHIIIHH", header[:30])
            name_len, extra_len = fields[9], fields[10]
            self.starts[name] = (local + 30 + name_len + extra_len, size)
        return self.starts[name]

    def entry(self, name):
        local, size, _ = self.entries[name]
        header = self.read_range(local, local + 29)
        fields = struct.unpack("<IHHHHHIIIHH", header[:30])
        name_len, extra_len = fields[9], fields[10]
        start = local + 30 + name_len + extra_len
        return self.read_range(start, start + size - 1)

    def tensor(self, storage, offset, numel, shape):
        start, size = self.data_start(storage)
        byte_start = start + offset * 2
        byte_end = min(byte_start + numel * 2 - 1, start + size - 1)
        raw = self.read_range(byte_start, byte_end)
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).clone()


def parse_pickle(archive):
    payload = archive.entry(f"{archive.prefix}/data.pkl")

    def rebuild(storage, offset, size, stride, *rest):
        return {"storage": storage, "offset": offset, "size": tuple(size), "stride": tuple(stride)}

    class Unpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            return {"pid": pid}

        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if module == "torch" and name == "Size":
                return torch.Size
            return super().find_class(module, name)

    return Unpickler(io.BytesIO(payload)).load()


@pytest.fixture(scope="module")
def archive():
    return RemoteZip(URL)


@pytest.fixture(scope="module")
def tensors(archive):
    return parse_pickle(archive)


@pytest.mark.pretrained
def test_umt5_tensors_match_name_and_shape(tensors):
    with torch.device("meta"):
        model = UmT5Encoder(repo_config())
    ours = {key: list(value.shape) for key, value in model.state_dict().items()}
    shapes = {key: list(value["size"]) for key, value in tensors.items()}
    missing = sorted(set(shapes) - set(ours))
    extra = sorted(set(ours) - set(shapes))
    wrong = [(key, ours[key], shapes[key]) for key in ours if key in shapes and ours[key] != shapes[key]]
    print(f"TENSORS checkpoint={len(shapes)} model={len(ours)} missing={len(missing)} extra={len(extra)} wrong={len(wrong)}")
    for name in missing[:8]:
        print("MISSING", name)
    for name in extra[:8]:
        print("EXTRA", name)
    for item in wrong[:6]:
        print("SHAPE", item)
    assert not missing and not extra and not wrong


@pytest.mark.pretrained
def test_first_umt5_block_matches_transformers_on_real_weights(archive, tensors):
    from transformers import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5Block as ReferenceBlock

    config = repo_config()
    prefix = "blocks.0."
    keys = [key for key in tensors if key.startswith(prefix)]
    raw = {}
    for key in keys:
        info = tensors[key]
        storage = info["storage"]["pid"][2]
        raw[key] = archive.tensor(storage, info["offset"], int(torch.tensor(info["size"]).prod()), info["size"])
    state = {key[len(prefix) :]: value.float() for key, value in raw.items()}
    block = (
        UmT5Block(
            config.dim,
            config.dim_attn,
            config.dim_ffn,
            config.num_heads,
            config.num_buckets,
            max_distance=config.max_distance,
        )
        .eval()
        .float()
    )
    missing, unexpected = block.load_state_dict(state, strict=False)
    assert not missing and not unexpected

    reference_config = UMT5Config(
        vocab_size=config.vocab_size,
        d_model=config.dim,
        d_kv=config.dim_attn // config.num_heads,
        d_ff=config.dim_ffn,
        num_layers=1,
        num_heads=config.num_heads,
        relative_attention_num_buckets=config.num_buckets,
        relative_attention_max_distance=config.max_distance,
        feed_forward_proj="gated-gelu",
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        tie_word_embeddings=False,
    )
    reference_config._attn_implementation = "eager"
    reference = ReferenceBlock(reference_config).eval().float()
    reference.load_state_dict(
        {
            "layer.0.layer_norm.weight": state["norm1.weight"],
            "layer.0.SelfAttention.q.weight": state["attn.q.weight"],
            "layer.0.SelfAttention.k.weight": state["attn.k.weight"],
            "layer.0.SelfAttention.v.weight": state["attn.v.weight"],
            "layer.0.SelfAttention.o.weight": state["attn.o.weight"],
            "layer.0.SelfAttention.relative_attention_bias.weight": state["pos_embedding.embedding.weight"],
            "layer.1.layer_norm.weight": state["norm2.weight"],
            "layer.1.DenseReluDense.wi_0.weight": state["ffn.gate.0.weight"],
            "layer.1.DenseReluDense.wi_1.weight": state["ffn.fc1.weight"],
            "layer.1.DenseReluDense.wo.weight": state["ffn.fc2.weight"],
        },
        strict=True,
    )

    hidden = torch.randn(1, 10, config.dim)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
    additive = torch.where(mask.bool()[:, None, None, :], 0.0, torch.finfo(torch.float32).min)
    with torch.no_grad():
        ours = block(hidden, mask=mask)
        theirs = reference(hidden, attention_mask=additive)
    if isinstance(theirs, tuple):
        theirs = theirs[0]
    delta = float((ours - theirs).abs().max())
    print(f"BLOCK0 delta={delta:.3e} std={float(ours.std()):.4f} finite={bool(torch.isfinite(ours).all())}")
    assert torch.isfinite(ours).all()
    assert torch.allclose(ours, theirs, atol=2e-2, rtol=2e-2)
