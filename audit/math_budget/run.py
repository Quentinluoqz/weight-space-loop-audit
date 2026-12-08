"""Generate and score the two new token-budget controls on the Item 5 GPU workspace."""
import gzip
import hashlib
import json
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

import wsp_colab as wsp


def main():
    out = Path(__file__).resolve().parent
    workspace = out.parent
    original = workspace / "item5a"
    problems = original / "problems_test.jsonl"
    assert hashlib.sha256(problems.read_bytes()).hexdigest() == "be20cb2fa452727d3ce620237688ac6f93acf1157458f47d8c8a994ff26a34b9"
    assert wsp.PROTOCOLS["nothink35_32k"] == {**wsp.PROTOCOLS["nothink35"], "max_tokens": 32768}
    fixed = wsp.read_jsonl(problems)
    paths = {"base": original / "models/Qwen3.5-0.8B", "p50c": workspace / "ifeval_p50c/p50c"}
    for model, protocol in [("base", "nothink35_32k"), ("p50c", "think35_8k")]:
        target = out / f"{model}__{protocol}.jsonl"
        wsp.generate(str(paths[model]), str(problems), protocol, str(target), n=1, gpu_mem=.85, chunk=50)
        rows = wsp.read_jsonl(target)
        assert [(r["id"], r["source"], r["answer"], r["sample"]) for r in rows] == [
            (r["id"], r["source"], r["answer"], 0) for r in fixed]
        assert all(r["finish"] in ("stop", "length") and
                   0 < r["n_tokens"] <= wsp.PROTOCOLS[protocol]["max_tokens"] and
                   (r["finish"] != "length" or r["n_tokens"] == wsp.PROTOCOLS[protocol]["max_tokens"]) for r in rows)
        scored = wsp.score_file(str(target), str(original / "exp8_math"))
        with target.open("rb") as src, gzip.open(str(target) + ".gz.partial", "wb", compresslevel=3) as dst:
            shutil.copyfileobj(src, dst)
        Path(str(target) + ".gz.partial").replace(str(target) + ".gz")
        print(f"{model} {protocol}: {scored.correct.sum()}/{len(scored)} correct, {scored.cut.sum()} cut", flush=True)
    files = [problems, original / "exp8_math/code/mathqa.py", Path(wsp.__file__),
             *out.glob("*.jsonl.gz"), *out.glob("*.scored.csv")]
    data = dict(gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                            text=True).strip(),
                versions={p: version(p) for p in ("vllm", "transformers", "torch", "math-verify")},
                protocols={p: wsp.PROTOCOLS[p] for p in ("nothink35_32k", "think35_8k")}, chunk=50, seed=0,
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / "setup.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
