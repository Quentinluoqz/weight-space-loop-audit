"""Summarize the preregistered HF/vLLM gate without changing its decision."""
import argparse
import json
from pathlib import Path



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    gate = json.loads((folder / "gate.json").read_text())
    lines = ["# 5C constant activation intervention: short-prefix numerical gate", "",
             "Hugging Face eager bf16 is compared with vLLM V1 in the production evaluation configuration on the same RTX 4090. "
             "The 12 held-out prefixes come from 6 different practice problems, one prod and one rep prefix each. "
             "A fixed bias is added to the outputs of the layer-15 and layer-19 MLP down_proj, with coefficients "
             "−0.741830 and −1.161915 along the respective hand-derived repetition directions.",
             "", "First-version gate: **passed**." if gate["passed"] else "First-version gate: **failed**. Under the criteria fixed at the time, the first run stopped at the gate.", "",
             "| Injection | First token agrees | Prefill top-5 OK | All 32 tokens agree | All numerical checks pass | Max prefill log-prob error |",
             "|---|---:|---:|---:|---:|---:|"]
    for scale, label in [(0, "zero dose"), (-1, "positive +u"), (1, "production negative −u")]:
        sets = [json.loads((folder / f"{backend}_{scale}.json").read_text()) for backend in ("hf", "vllm")]
        prefills = []
        for hf, vl in zip(*sets, strict=True):
            assert (hf["gid"], hf["kind"]) == (vl["gid"], vl["kind"])
            a, b = hf["top"][0], vl["top"][0]
            a5 = set(sorted(a, key=a.get, reverse=True)[:5])
            b5 = set(sorted(b, key=b.get, reverse=True)[:5])
            err = max((abs(a[k] - b[k]) for k in a5 & b.keys()), default=float("inf"))
            prefills.append(len(a5 & b5) >= 4 and err <= 0.25)
        d = [r for r in gate["details"] if r["scale"] == scale]
        n = len(d)
        counts = [sum(r["first_mismatch"] >= 1 for r in d), sum(prefills),
                  sum(r["first_mismatch"] == 32 for r in d), sum(r["passed"] for r in d)]
        lines.append("| " + label + " | " + " | ".join(f"{k}/{n}" for k in counts) +
                     f" | {max(r['prefill_abs'] for r in d):.3f} |")
    lines += ["", "Every step is compared on the same history. Preregistered criteria: the top-5 sets share at least four tokens; for HF top-5 tokens that appear in vLLM's returned top-12, the maximum absolute log-prob error is at most 0.25 nat; and all 32 greedy tokens agree.", "",
              "## Direction and dose", "", "Mean log-prob (nat/token) of the true continuation tokens of the 6 rep prefixes; expected order: negative < zero < positive.", "",
              "| Backend | Negative −u | Zero dose | Positive +u | Order holds |", "|---|---:|---:|---:|---|"]
    for label, r in gate["rep_continuation"].items():
        lines.append(f"| {label} | {r['negative_u']:.5f} | {r['zero']:.5f} | {r['positive_u']:.5f} | {'yes' if r['passed'] else 'no'} |")
    lines += ["", "On the same token histories as the vLLM negative injection, RMSE (nat) between vLLM's top-5 log-probs and HF at 0×, 1× and 2× dose.", "",
              "| HF negative dose | Prefill RMSE | Decode RMSE |", "|---|---:|---:|"]
    for dose in ("0", "1", "2"):
        r = gate["dose"]["rmse"][dose]
        lines.append(f"| {dose} | {r['prefill']:.5f} | {r['decode']:.5f} |")
    lines += ["", "Dose check " + ("passed" if gate["dose"]["passed"] else "failed") + ".", ""]
    control = folder / "unhooked.json"
    if control.exists():
        rows = json.loads(control.read_text())
        same = sum(r["exact_logprobs_vs_zero"] and r["exact_tokens_vs_zero"] for r in rows)
        same_hf = sum(r["exact_tokens_vs_hf"] for r in rows)
        lines += [f"Plain vLLM was also rerun with the hook removed. For {same}/{len(rows)} prefixes all generated tokens and returned "
                  f"log-probs are identical to the zero-dose hook; {same_hf}/{len(rows)} match the HF 32-token sequence exactly.", ""]
    lines += [
              "Per-prefix first divergence position (0-based; 32 means full agreement), errors and every check: [gate.json](gate.json).", ""]
    if (folder / "revised/gate_report.md").is_file():
        lines[2:2] = ["This page keeps the criteria and results of the first run. [Revised gate](revised/gate_report.md)", ""]
    (folder / "gate_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
