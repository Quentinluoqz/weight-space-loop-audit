"""Diagnose zero-dose parity by running the original model without steering hooks."""
import json
import os

from validate import HERE, STEPS, engine, inputs


def main():
    from vllm import SamplingParams

    if "WSP5C_SCALE" in os.environ:
        raise RuntimeError("The diagnostic must run without the steering plugin active")
    if json.loads((HERE / "gate.json").read_text())["passed"]:
        raise RuntimeError("The formal gate passed; no failure diagnostic is needed")
    rows = list(inputs())
    llm = engine()
    sp = SamplingParams(temperature=0, max_tokens=STEPS, ignore_eos=True, logprobs=12, detokenize=False)
    outs = llm.generate([{"prompt_token_ids": r["ids"]} for r in rows], sp, use_tqdm=False)
    baseline = json.loads((HERE / "vllm_0.json").read_text())
    hf = json.loads((HERE / "hf_0.json").read_text())
    records = []
    for r, o, b, h in zip(rows, outs, baseline, hf, strict=True):
        assert (r["gid"], r["kind"]) == (b["gid"], b["kind"]) == (h["gid"], h["kind"])
        x = o.outputs[0]
        top = [{str(k): v.logprob for k, v in d.items()} for d in x.logprobs]
        tokens = list(x.token_ids)
        same_top = all(one == two for one, two in zip(top, b["top"], strict=True))
        records.append(dict(gid=r["gid"], kind=r["kind"], tokens=tokens,
                            exact_tokens_vs_zero=tokens == b["tokens"], exact_logprobs_vs_zero=same_top,
                            exact_tokens_vs_hf=tokens == h["tokens"]))
    (HERE / "unhooked.json").write_text(json.dumps(records))
    print("Unhooked vs zero", sum(r["exact_tokens_vs_zero"] for r in records),
          "of", len(records), "identical 32-token trajectories", flush=True)


if __name__ == "__main__":
    main()
