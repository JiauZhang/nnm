import numpy as np
import torch


def dump_reference_layers(reference_layers, embed_hook_target, forward, path):
    captures = {}

    def make_hook(name):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captures[name] = hidden.detach().float().clone()

        return hook

    handles = [embed_hook_target.register_forward_hook(make_hook("embeds"))]
    handles += [layer.register_forward_hook(make_hook(f"layer_{i}")) for i, layer in enumerate(reference_layers)]
    try:
        forward()
    finally:
        for handle in handles:
            handle.remove()

    np.savez(path, **captures)
    return sorted(captures)


def load_layer_weights(layer, mapped_tensors):
    target = dict(layer.state_dict())
    count = 0
    for name, tensor in mapped_tensors:
        if name in target:
            target[name].copy_(tensor)
            count += 1
    return count


def verify_layers(layer_names, make_layer, run_layer, reference_path, atol=1e-4):
    dump = np.load(reference_path)
    report = []
    for i, name in enumerate(layer_names):
        layer = make_layer(i)
        reference_out = torch.from_numpy(dump[f"layer_{i}"])
        reference_in = torch.from_numpy(dump["embeds"] if i == 0 else dump[f"layer_{i - 1}"])
        with torch.no_grad():
            actual = run_layer(i, layer, reference_in)
        if isinstance(actual, tuple):
            actual = actual[0]
        diff = (actual.float() - reference_out).abs().max().item()
        report.append((name, diff))
        print(f"{name:24s} maxdiff {diff:.3e}  {'OK' if diff < atol else 'MISMATCH'}", flush=True)
        del layer
    return report
