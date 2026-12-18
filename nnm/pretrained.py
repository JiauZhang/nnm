import glob
import json
import os
from pathlib import Path

import torch
from conippets import json as conippets_json
from conippets.config import Config
from torch import nn

PROVIDERS = ("huggingface", "modelscope")
PROVIDER_ALIASES = {"hf": "huggingface", "ms": "modelscope"}
DEFAULT_PATTERNS = ("model.safetensors", "*.safetensors", "*.pth", "*.pt", "*.bin")


def resolve_device(preferred):
    if preferred is None:
        preferred = "auto"
    if isinstance(preferred, torch.device):
        return preferred
    value = str(preferred).lower()
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


FP8_DTYPES = {torch.float8_e4m3fn, torch.float8_e5m2}
FP8_BLOCK = 128


def dequant_block_fp8(weight, scale):
    out_features, in_features = weight.shape
    scale = scale.to(torch.float32)
    if scale.shape == weight.shape:
        return weight.to(torch.float32) * scale
    if out_features % FP8_BLOCK or in_features % FP8_BLOCK:
        raise ValueError(f"FP8 block scale needs 128x128 tiles, got {weight.shape} with scale {scale.shape}")
    tiled = weight.to(torch.float32).reshape(out_features // FP8_BLOCK, FP8_BLOCK, in_features // FP8_BLOCK, FP8_BLOCK)
    return (tiled * scale[:, None, :, None]).reshape(out_features, in_features)


def _split_repo(repo_id, source):
    value = str(repo_id)
    provider = source.get("provider", "huggingface")
    if ":" in value:
        prefix, value = value.split(":", 1)
        provider = PROVIDER_ALIASES.get(prefix, prefix)
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported provider {provider!r}; expected one of {PROVIDERS}")
    parts = value.split("/")
    if len(parts) < 2:
        raise ValueError(f"Invalid repo id {repo_id!r}; expected owner/name")
    repo = "/".join(parts[:2])
    subdirectory = os.path.join(*parts[2:]) if len(parts) > 2 else None
    return provider, repo, subdirectory


def _download(repo, provider, source, files=None):
    kwargs = {}
    if provider == "huggingface":
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        kwargs["repo_id"] = repo
        for name in ("cache_dir", "revision", "local_files_only", "token", "force_download", "endpoint", "proxies"):
            value = source.get(name)
            if value is not None:
                kwargs[name] = value
        if files:
            kwargs["allow_patterns"] = [*files, "config.json"]
    else:
        from modelscope import snapshot_download  # noqa: PLC0415

        kwargs["model_id"] = repo
        for name in ("cache_dir", "revision"):
            value = source.get(name)
            if value is not None:
                kwargs[name] = value
        if files:
            kwargs["allow_patterns"] = [*files, "config.json"]
    return snapshot_download(**kwargs)


def _resolve_directory(pretrained_path, source, files):
    path = os.path.expanduser(str(pretrained_path))
    if os.path.isdir(path):
        return Path(path)
    if os.path.isabs(path):
        raise FileNotFoundError(f"Model directory not found: {path}")
    provider, repo, subdirectory = _split_repo(pretrained_path, source)
    snapshot = _download(repo, provider, source, files=files)
    directory = os.path.join(snapshot, subdirectory) if subdirectory else snapshot
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Model directory not found: {directory}")
    return Path(directory)


def _index_paths(directory):
    names = (
        "model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    for index_name in names:
        path = directory / index_name
        if path.exists():
            index = json.loads(path.read_text())
            return sorted({os.path.join(directory, shard) for shard in index.get("weight_map", {}).values()})
    return []


def _resolve_weight_paths(directory, files=None):
    if files:
        patterns = [files] if isinstance(files, str) else list(files)
        paths = sorted({match for pattern in patterns for match in glob.glob(os.path.join(directory, pattern))})
        if not paths:
            raise FileNotFoundError(f"No weight files match {patterns!r} in {directory}")
        return paths
    indexed = _index_paths(directory)
    if indexed:
        return indexed
    for pattern in DEFAULT_PATTERNS:
        paths = sorted(glob.glob(os.path.join(directory, pattern)))
        if paths:
            return paths
    raise FileNotFoundError(f"No weight files found in {directory}")


class ShardReader:
    def __init__(self, paths, directory=None):
        self.paths = [str(path) for path in paths]
        self.directory = Path(directory) if directory is not None else None
        self._key_paths = None
        self._pth_states = {}

    def _build_index(self):
        if self._key_paths is not None:
            return
        self._key_paths = {}
        for path in self.paths:
            if path.endswith(".safetensors"):
                from safetensors.torch import safe_open  # noqa: PLC0415

                with safe_open(path, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        if key in self._key_paths:
                            raise ValueError(f"Duplicate weight key: {key}")
                        self._key_paths[key] = path
            else:
                state = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(state, dict):
                    raise ValueError(f"Unsupported checkpoint object in {path}")
                state = state.get("state_dict", state)
                self._pth_states[path] = state
                for key in state:
                    if key in self._key_paths:
                        raise ValueError(f"Duplicate weight key: {key}")
                    self._key_paths[key] = path

    def keys(self):
        self._build_index()
        return list(self._key_paths)

    def shapes(self):
        self._build_index()
        shapes = {}
        for key, path in self._key_paths.items():
            if path.endswith(".safetensors"):
                from safetensors.torch import safe_open  # noqa: PLC0415

                with safe_open(path, framework="pt", device="cpu") as handle:
                    shapes[key] = tuple(handle.get_slice(key).get_shape())
            else:
                shapes[key] = tuple(self._pth_states[path][key].shape)
        return shapes

    def get(self, key):
        self._build_index()
        path = self._key_paths[key]
        if path.endswith(".safetensors"):
            from safetensors.torch import safe_open  # noqa: PLC0415

            with safe_open(path, framework="pt", device="cpu") as handle:
                return handle.get_tensor(key)
        return self._pth_states[path][key]

    def tensors(self, prefix=None):
        for path in self.paths:
            if path.endswith(".safetensors"):
                from safetensors.torch import safe_open  # noqa: PLC0415

                with safe_open(path, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        if prefix is None or key.startswith(prefix):
                            yield key, handle.get_tensor(key)
            else:
                state = self._pth_states.get(path)
                if state is None:
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    if not isinstance(state, dict):
                        continue
                    state = state.get("state_dict", state)
                for key, value in state.items():
                    if prefix is None or key.startswith(prefix):
                        yield key, value


class PretrainedModel(nn.Module):
    @classmethod
    def from_pretrained(cls, pretrained_path, *, source=None, files=None, weights=None, config=None):
        source = Config.from_dict(source or {})
        weights = Config.from_dict(weights or {})
        overrides = Config.from_dict(config or {}) if config is not None else None

        device = resolve_device(weights.get("device", "auto"))
        dtype = weights.get("dtype")
        strict = weights.get("strict", True)
        low_cpu_mem_usage = weights.get("low_cpu_mem_usage", False)

        directory = _resolve_directory(pretrained_path, source, files)
        config_path = directory / "config.json"
        if config_path.exists():
            model_config = Config.from_json(str(config_path))
            if overrides:
                model_config.update(overrides)
        elif overrides is not None:
            model_config = overrides
        else:
            raise FileNotFoundError(f"Config file not found: {config_path}")

        paths = _resolve_weight_paths(directory, files)
        reader = ShardReader(paths, directory=directory)

        if low_cpu_mem_usage:
            with torch.device("meta"):
                model = cls(model_config)
        else:
            model = cls(model_config)
            if dtype is not None:
                model.to(dtype=dtype)
            model.to(device)

        model._load_device = device
        model._load_dtype = dtype
        model._strict = strict
        model._loaded_keys = set()
        model._unexpected_keys = set()
        model.load_weights(reader, model_config)
        model._check_loaded(strict)
        model.config = model_config
        return model

    def _resolve_tensor(self, name):
        parts = name.split(".")
        module = self
        for part in parts[:-1]:
            module = getattr(module, part)
        attribute = parts[-1]
        if attribute in module._parameters:
            return module, attribute, True
        if attribute in module._buffers:
            return module, attribute, False
        raise KeyError(name)

    def has_weight(self, name):
        try:
            self._resolve_tensor(name)
            return True
        except (AttributeError, KeyError):
            return False

    def set_weight(self, name, tensor):
        module, attribute, is_parameter = self._resolve_tensor(name)
        target = module._parameters[attribute] if is_parameter else module._buffers[attribute]
        device = getattr(self, "_load_device", target.device)
        dtype = getattr(self, "_load_dtype", None)
        if target.is_meta:
            new = tensor.detach().to(device=device)
            if dtype is not None and new.is_floating_point():
                new = new.to(dtype=dtype)
            if is_parameter:
                setattr(module, attribute, nn.Parameter(new, requires_grad=target.requires_grad))
            else:
                module._buffers[attribute] = new
        else:
            with torch.no_grad():
                target.copy_(tensor.to(device=target.device, dtype=target.dtype))
        self._loaded_keys.add(name)

    def load_weights(self, reader, config):
        expected = set(self.state_dict())
        for key, tensor in reader.tensors():
            if key in expected:
                self.set_weight(key, tensor)
            else:
                self._unexpected_keys.add(key)

    def _check_loaded(self, strict):
        for key in set(self.state_dict()) - self._loaded_keys:
            if key.endswith(".num_batches_tracked"):
                module, attribute, _ = self._resolve_tensor(key)
                reference = module._buffers[attribute]
                device = getattr(self, "_load_device", reference.device)
                module._buffers[attribute] = torch.zeros((), dtype=reference.dtype, device=device)
                self._loaded_keys.add(key)
        missing = sorted(set(self.state_dict()) - self._loaded_keys)
        unexpected = sorted(self._unexpected_keys)
        if strict and (missing or unexpected):
            details = []
            if missing:
                details.append(f"missing keys: {missing[:8]}")
            if unexpected:
                details.append(f"unexpected keys: {unexpected[:8]}")
            raise RuntimeError(
                f"Error loading state dict: {len(missing)} missing, {len(unexpected)} unexpected; " + "; ".join(details)
            )

    def save_pretrained(self, directory, config=None):
        config = config if config is not None else getattr(self, "config", None)
        if config is None:
            raise ValueError("save_pretrained requires a config")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        conippets_json.write(str(directory / "config.json"), dict(config))

        from safetensors.torch import save_file  # noqa: PLC0415

        state = {}
        seen = {}
        for key, value in self.state_dict().items():
            tensor = value.detach().cpu().contiguous()
            pointer = tensor.untyped_storage().data_ptr()
            if pointer in seen:
                tensor = tensor.clone()
            else:
                seen[pointer] = key
            state[key] = tensor
        save_file(state, str(directory / "model.safetensors"))
