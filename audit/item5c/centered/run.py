"""Run in a dedicated directory alongside the Item 5C evaluation modules and base model."""
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    import numpy as np
    from evaluate_400 import evaluate
    from validate import BASE
    import wsp_colab as wsp

    root = Path(BASE)
    weights, = root.glob("*.safetensors")
    with weights.open("rb") as f, np.load(HERE / "centered.npz") as calibration:
        if hashlib.file_digest(f, "sha256").hexdigest() != calibration["base_sha256"].item():
            raise RuntimeError(f"Base weights differ from calibration at {root}")
    plugin = HERE / "wsp5c-1.0.dist-info"
    plugin.mkdir(exist_ok=True)
    (plugin / "METADATA").write_text("Metadata-Version: 2.1\nName: wsp5c\nVersion: 1.0\n")
    (plugin / "entry_points.txt").write_text("[vllm.general_plugins]\nwsp5c = steering_plugin:register\n")
    os.environ["PYTHONPATH"] = str(HERE) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["VLLM_PLUGINS"] = "wsp5c"
    nodes = HERE / "nodes_eval.txt"
    nodes.write_text("")
    os.environ.update(WSP5C_CENTERED=str(HERE / "centered.npz"), WSP5C_NODES=str(nodes))
    env = {k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers")}
    env["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True).strip()
    env["model_revision"] = wsp.BASE_REV
    env["inputs_sha256"] = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                            for name in ("centered.npz", "steering_plugin.py", "problems_test.jsonl")}
    manifest = HERE / "environment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != env:
        raise RuntimeError("Resume directory belongs to a different configuration")
    manifest.write_text(json.dumps(env, indent=2) + "\n")
    print(env, flush=True)
    evaluate(HERE, "centered_hand_a6")


if __name__ == "__main__":
    main()
