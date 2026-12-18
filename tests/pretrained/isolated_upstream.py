import subprocess
import sys

import torch


def run_isolated_upstream(worker_source, variables, output_path):
    for placeholder, value in variables.items():
        worker_source = worker_source.replace(placeholder, repr(str(value)))
    script = output_path.with_suffix(".py")
    script.write_text(worker_source)
    command = [sys.executable, "-I", str(script), str(output_path)]
    subprocess.run(command, check=True)
    return torch.load(output_path, weights_only=True)
