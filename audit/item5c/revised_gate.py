"""Item 5C implementation checks, revision 2. Positive plugin scale injects *negative* u."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = 2
RMSE_MAX_RATIO = 1.0 / 3.0
STEPS = 32


def load(root, name):
    return json.loads((root / name).read_text())


def trajectories(root, file, keys):
    records = load(root, file)
    indexed = {(x["gid"], x["kind"]): x for x in records}
    if set(indexed) != keys or len(records) != len(keys):
        raise ValueError(f"{file} has different prefixes")
    for x in records:
        if len(x["top"]) != STEPS or len(x["tokens"]) != STEPS or not math.isfinite(x["continuation_lp"]):
            raise ValueError(f"Incomplete prefix in {file}")
    return indexed


def float_bits(x):
    if not math.isfinite(x):
        raise ValueError("Non-finite log probability")
    return struct.pack("!d", x)


def assess(root):
    prefixes = load(root, "prefixes.json")
    keys = {(p["gid"], p["kind"]) for p in prefixes}
    rep = sorted(k for k in keys if k[1] == "rep")
    if len(keys) != 12 or len(rep) != 6 or any((gid, "prod") not in keys for gid, _ in rep):
        raise ValueError("Expected the original six held-out rep/prod pairs")
    zero = trajectories(root, "vllm_0.json", keys)
    bare = trajectories(root, "vllm_unhooked.json", keys)
    compared = 0
    exact = []
    for key in sorted(keys):
        a, b = zero[key], bare[key]
        same = a["tokens"] == b["tokens"]
        for x, y in zip(a["top"], b["top"], strict=True):
            if len(x) < 12:
                raise ValueError("Missing returned log probabilities")
            paired_bits = x.keys() == y.keys() and all(float_bits(x[k]) == float_bits(y[k]) for k in x)
            same = same and paired_bits
            compared += len(x)
        exact.append(dict(gid=key[0], kind=key[1], identical=same,
                          continuation_mean_identical=float_bits(a["continuation_lp"]) == float_bits(b["continuation_lp"])))
    rmse = load(root, "dose_check.json")["rmse"]
    ratios = {}
    for phase in ("prefill", "decode"):
        zero_rmse, single, double = [rmse[str(i)][phase] for i in (0, 1, 2)]
        if not (all(math.isfinite(x) for x in (zero_rmse, single, double)) and min(zero_rmse, double) > 0 and single >= 0):
            raise ValueError("Invalid dose error")
        ratios[phase] = single / min(zero_rmse, double)
    negative = trajectories(root, "vllm_0.1.json", keys)
    positive = trajectories(root, "vllm_-0.1.json", keys)
    rows = [dict(gid=k[0], negative_u=negative[k]["continuation_lp"], zero=zero[k]["continuation_lp"],
                 positive_u=positive[k]["continuation_lp"]) for k in rep]
    means = {label: math.fsum(r[label] for r in rows) / len(rows) for label in ("negative_u", "zero", "positive_u")}
    checks = dict(bitwise=all(r["identical"] and r["continuation_mean_identical"] for r in exact),
                  dose=all(x <= RMSE_MAX_RATIO for x in ratios.values()),
                  monotone=means["negative_u"] < means["zero"] < means["positive_u"])
    return dict(version=VERSION, passed=all(checks.values()), checks=checks, exact=exact,
                returned_logprobs_compared=compared, generated_tokens_compared=len(keys)*STEPS,
                rmse=rmse, max_ratio=RMSE_MAX_RATIO, observed_ratios=ratios, rep_prefill_means=means,
                rep_continuation_by_prefix=rows,
                input_sha256={f:hashlib.sha256((root/f).read_bytes()).hexdigest()
                              for f in ("bias.npz", "prefixes.json", "problems_test.jsonl", "steering_plugin.py")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    root = p.parse_args().root
    gate = assess(root)
    (root / "gate_v2.json").write_text(json.dumps(gate, indent=2, allow_nan=False) + "\n")
    print("GATE v2", gate["passed"], gate["checks"], gate["rep_prefill_means"], flush=True)
    raise SystemExit(0 if gate["passed"] else 2)
