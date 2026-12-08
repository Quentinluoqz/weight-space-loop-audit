"""Run the fixed-config gate, then evaluate on a supported single GPU."""
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTHONPATH"] = str(HERE) + os.pathsep + os.environ.get("PYTHONPATH","")


def run(*args, **kw):
    subprocess.run(args, check=True, **kw)


def detect_gpu():
    smi = shutil.which("nvidia-smi")
    if smi:
        result = subprocess.run([smi, "-i", "0", "--query-gpu=name,memory.total",
                                 "--format=csv,noheader"], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    # Probe in a child so the launcher can install the pinned PyTorch afterwards.
    probe = subprocess.run([sys.executable, "-c",
        "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"],
        capture_output=True, text=True)
    if probe.returncode == 0 and probe.stdout.strip():
        return probe.stdout.strip()
    detail = probe.stderr.strip().splitlines()[-1:] if probe.returncode else ["torch.cuda.is_available() = False"]
    raise SystemExit("Could not confirm a usable NVIDIA GPU in this runtime (" + " ".join(detail) + "). "
                     "In Colab, choose A100 or L4 under Runtime > Change runtime type, save, reconnect and rerun the first cell.")


def main():
    gpu = detect_gpu()
    if not re.search(r"\b(A100|A800|L4|RTX 4090)\b", gpu):
        print(f"Current GPU: {gpu}. Please choose an A100, A800, L4 or RTX 4090.", flush=True)
        if "T4" in gpu:
            print("The T4 has compute capability 7.5; vLLM bfloat16 inference here needs at least 8.0. Multiple T4s have the same limit.", flush=True)
        raise SystemExit(78)
    print(gpu,flush=True)
    run(sys.executable,"-m","pip","install","vllm==0.34.0","transformers==5.22.1","torch==2.14.0","math-verify[antlr4_13_2]")
    import wsp_colab as wsp
    from validate import BASE
    import torch
    versions={k:importlib.metadata.version(k) for k in ("vllm","transformers","torch")}
    versions.update(gpu=gpu, cuda=torch.version.cuda, model_revision=wsp.BASE_REV)
    (HERE/"environment.json").write_text(json.dumps(versions))
    if torch.version.cuda != "13.0":
        raise RuntimeError(f"CUDA build differs from Item 4: {versions}")
    # Installed metadata enables plugin discovery in spawned vLLM workers.
    metadata=HERE/"wsp5c-1.0.dist-info"
    metadata.mkdir(exist_ok=True)
    (metadata/"METADATA").write_text("Metadata-Version: 2.1\nName: wsp5c\nVersion: 1.0\n")
    (metadata/"entry_points.txt").write_text("[vllm.general_plugins]\nwsp5c = steering_plugin:register\n")
    marker = Path(BASE) / ".verified-revision"
    if not marker.is_file() or marker.read_text().strip() != wsp.BASE_REV:
        wsp.get_base(BASE)
    for scale in (0, 1, -0.1, 0.1):
        run(sys.executable, "validate.py", "vllm", str(scale))
    run(sys.executable, "validate.py", "unhooked")
    run(sys.executable,"validate.py","dose")
    run(sys.executable,"revised_gate.py")
    node_log=HERE/"nodes_eval.txt"
    node_log.write_text("")
    env=dict(os.environ,WSP5C_SCALE="1",WSP5C_DIR=str(HERE),WSP5C_NODES=str(node_log))
    run(sys.executable,"evaluate_400.py",env=env)

if __name__ == "__main__":
    main()
