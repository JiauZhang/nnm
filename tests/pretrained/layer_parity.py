"""Layer-by-layer parity verification against an upstream reference.

The reference side runs once and records every layer's output (plus the
embedding output feeding layer 0) into an npz. The verified side then checks
each layer in isolation: it loads only that layer's weights, feeds it the
*reference's* input (the previous layer's recorded output), and compares
against the reference's output for that layer. Errors are therefore localised
to the first diverging layer and never cascade.

Peak memory is one layer's weights plus the hidden-state cache, so full-model
verification no longer needs to fit the model in RAM.
"""

import numpy as np
import torch


def dump_reference_layers(reference_layers, embed_hook_target, forward, path):
    """Record per-layer outputs of the reference model.

    ``forward()`` must run the full reference forward once. ``embed_hook_target``
    is the module whose output feeds layer 0 (the embedding). Results are stored
    in float32 as ``embeds`` and ``layer_{i}``.
    """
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
    """Copy one layer's weights into place. ``mapped_tensors`` is an iterable of
    already-mapped ``(name, tensor)`` pairs, produced by streaming the
    checkpoint one tensor at a time so the full state dict is never resident."""
    target = dict(layer.state_dict())
    count = 0
    for name, tensor in mapped_tensors:
        if name in target:
            target[name].copy_(tensor)
            count += 1
    return count


def verify_layers(layer_names, make_layer, run_layer, reference_path, atol=1e-4):
    """Verify each layer of the local model against the recorded reference.

    ``make_layer(i)`` builds layer ``i`` (weights may be empty at this point).
    ``load(i, layer)`` streams that layer's weights in.
    ``run_layer(i, layer, hidden)`` runs the layer on the reference input.
    Returns a list of ``(name, maxdiff)`` report tuples.
    """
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
