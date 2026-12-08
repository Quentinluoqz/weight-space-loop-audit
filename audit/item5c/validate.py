"""Run individual validation stages as separate processes on the A100."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = str(HERE / "models" / "Qwen3.5-0.8B")
STEPS = 32
K = 5
# Fixed before inspecting outputs. log-prob tolerances are absolute, in nats.
TOPK_TOL = 0.25
MIN_COMMON = 4


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def inputs():
    from transformers import AutoTokenizer
    from wsp_colab import prompt_text
    tok = AutoTokenizer.from_pretrained(BASE)
    for r in json.loads((HERE / "prefixes.json").read_text()):
        text = prompt_text(tok, r["problem"], True) + r["prefix"]
        ids = tok.encode(text, add_special_tokens=False)
        # Tokenize the joined text, excluding any token straddling the cut.
        joined = tok.encode(text + r["continuation"], add_special_tokens=False)
        common = next((i for i,(a,b) in enumerate(zip(ids,joined)) if a!=b),len(ids))
        yield dict(gid=r["gid"], kind=r["kind"], ids=joined[:common], cont=joined[common:common+32])


def hf_model(scale):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
    with np.load(HERE / "bias.npz") as dirs:
        for layer in (15,19):
            bias = torch.as_tensor(dirs[str(layer)], device="cuda", dtype=torch.bfloat16) * scale
            m.get_submodule(f"model.layers.{layer}.mlp.down_proj").register_forward_hook(
                lambda mod, inp, out, b=bias: out+b)
    return m


def hf(scale):
    import torch
    m = hf_model(scale)
    records = []
    with torch.inference_mode():
        for r in inputs():
            ids = torch.tensor([r["ids"]],device="cuda")
            cont = torch.tensor([r["cont"]],device="cuda")
            tail = m(torch.cat([ids,cont],1), use_cache=False, logits_to_keep=cont.shape[1]+1).logits[0,:-1].float()
            lp = tail.log_softmax(-1).gather(1,cont.T).mean().item()
            # Capture prefill and each cached one-token decode step at the actual greedy trajectory.
            state = None
            tokens, tops = [], []
            for _ in range(STEPS):
                out = m(ids, past_key_values=state, use_cache=True, logits_to_keep=1)
                state = out.past_key_values
                logp = out.logits[0,-1].float().log_softmax(-1)
                vals, idx = logp.topk(12)
                tops.append(dict(zip(idx.tolist(), vals.tolist())))
                # HF greedy decoding takes argmax, including its tie-breaking rule.
                ids = logp.argmax().view(1, 1)
                tokens.append(ids.item())
            records.append(dict(gid=r["gid"],kind=r["kind"],tokens=tokens,top=tops,continuation_lp=lp))
    return records


def engine():
    from vllm import LLM
    llm = LLM(model=BASE, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=34816,
              seed=0, language_model_only=True)
    config = llm.llm_engine.vllm_config
    cache, graph = config.cache_config, config.compilation_config
    observed = dict(dtype=str(config.model_config.dtype), max_length=config.model_config.max_model_len,
                    eager=config.model_config.enforce_eager, kv_dtype=cache.cache_dtype,
                    prefix_cache=cache.enable_prefix_caching, gdn_cache=cache.mamba_cache_mode,
                    chunked_prefill=config.scheduler_config.enable_chunked_prefill,
                    graph_mode=graph.cudagraph_mode.name, breakable=graph.use_breakable_cudagraph)
    expected = dict(dtype="torch.bfloat16", max_length=34816, eager=False, kv_dtype="auto",
                    prefix_cache=True, gdn_cache="align", chunked_prefill=True,
                    graph_mode="FULL_AND_PIECEWISE", breakable=True)
    print("Effective vLLM configuration", observed, flush=True)
    if observed != expected:
        raise RuntimeError(f"Engine configuration differs from Item 4: {observed}")
    return llm


def check_nodes():
    names = Path(os.environ["WSP5C_NODES"]).read_text().splitlines()
    assert len(names)==2 and all(sum(n.endswith(f".layers.{l}.mlp.down_proj") for n in names)==1 for l in (15,19)), names


def vengine(scale):
    from vllm import SamplingParams
    rows = list(inputs())
    llm = engine()
    if scale is None:
        if "WSP5C_SCALE" in os.environ:
            raise RuntimeError("The no-hook run must have WSP5C_SCALE unset")
    else:
        check_nodes()
    import time
    started = time.monotonic()
    sp = SamplingParams(temperature=0, max_tokens=STEPS, ignore_eos=True, logprobs=12, detokenize=False)
    outs = llm.generate([{"prompt_token_ids":r["ids"]} for r in rows], sp,use_tqdm=False)
    records = []
    for r, o in zip(rows,outs):
        x = o.outputs[0]
        records.append(dict(gid=r["gid"],kind=r["kind"],tokens=list(x.token_ids),
                            top=[{k:v.logprob for k,v in d.items()} for d in x.logprobs]))
    forced = llm.generate([{"prompt_token_ids":r["ids"]+r["cont"]} for r in rows],
                          SamplingParams(temperature=0, max_tokens=1,prompt_logprobs=1), use_tqdm=False)
    for r,o,d in zip(rows,forced,records):
        probs = o.prompt_logprobs[len(r["ids"]):]
        assert len(probs)==len(r["cont"])
        d["continuation_lp"]=float(np.mean([p[k].logprob for p,k in zip(probs,r["cont"])]))
    print(f"Prefix measurements after engine setup: {time.monotonic()-started:.2f} s", flush=True)
    return records


def dose_check():
    """Compare vLLM against zero, single and double HF injection on identical histories."""
    import torch
    observed = json.loads((HERE / "vllm_1.json").read_text())
    rows = list(inputs())
    errors = {}
    for dose in (0, 1, 2):
        model = hf_model(dose)
        squared = {"prefill": [], "decode": []}
        with torch.inference_mode():
            for r, obs in zip(rows, observed, strict=True):
                assert (r["gid"], r["kind"]) == (obs["gid"], obs["kind"])
                state = None
                ids = torch.tensor([r["ids"]], device="cuda")
                for t, top in enumerate(obs["top"]):
                    out = model(ids, past_key_values=state, use_cache=True, logits_to_keep=1)
                    state = out.past_key_values
                    keys = sorted(top, key=top.get, reverse=True)[:K]
                    ref = out.logits[0, -1].float().log_softmax(-1)[[int(k) for k in keys]].cpu().numpy()
                    residual = ref - np.array([top[k] for k in keys])
                    squared["prefill" if t == 0 else "decode"].extend(residual ** 2)
                    ids = torch.tensor([[obs["tokens"][t]]], device="cuda")
                del state, out
        errors[dose] = {phase: float(np.sqrt(np.mean(vals))) for phase, vals in squared.items()}
        del model
        torch.cuda.empty_cache()
    passed = all(errors[1][k] < min(errors[0][k], errors[2][k]) for k in squared)
    dump(HERE / "dose_check.json", dict(rmse=errors, passed=passed))
    print("Signed dose fingerprint", errors, passed, flush=True)


def compare():
    checks, details, effects = [], [], {}
    for scale in (0,-1,1):
        a,b = [json.loads((HERE/f"{backend}_{scale}.json").read_text()) for backend in ("hf","vllm")]
        assert len(a)==len(b)==12
        for backend,data in [("hf",a),("vllm",b)]:
            effects[backend,scale]=np.mean([r["continuation_lp"] for r in data if r["kind"]=="rep"])
        for x,y in zip(a,b):
            assert (x["gid"],x["kind"])==(y["gid"],y["kind"])
            equal=[i==j for i,j in zip(x["tokens"],y["tokens"])]
            assert len(equal)==STEPS
            first=next((i for i,e in enumerate(equal) if not e),STEPS)
            # Compare log-probs only while the preceding histories still coincide.
            metrics=[]
            for xt,yt in zip(x["top"][:first+1],y["top"][:first+1]):
                keys=sorted(xt,key=xt.get,reverse=True)[:K]
                shared_top = set(keys) & set(sorted(yt, key=yt.get, reverse=True)[:K])
                common=[k for k in keys if k in yt]
                metrics.append((len(shared_top), max((abs(xt[k]-yt[k]) for k in common),default=100.)))
            ok = first==STEPS and all(n>=MIN_COMMON and e<=TOPK_TOL for n,e in metrics)
            details.append(dict(scale=scale,gid=x["gid"],kind=x["kind"],first_mismatch=first,
                                prefill_abs=metrics[0][1],max_abs=max(e for n,e in metrics),
                                min_common=min(n for n,e in metrics),passed=ok))
            checks.append(ok)
    sign={}
    for backend in ("hf","vllm"):
        neg,zero,pos=[float(effects[backend,i]) for i in (1,0,-1)]
        sign[backend]=dict(negative_u=neg,zero=zero,positive_u=pos,passed=neg<zero<pos)
        checks.append(neg<zero<pos)
    dose=json.loads((HERE/"dose_check.json").read_text())
    result=dict(passed=bool(all(checks) and dose["passed"]),details=details,rep_continuation=sign,dose=dose)
    dump(HERE/"gate.json",result)
    print("GATE", result["passed"],sign, flush=True)
    return result["passed"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["hf","vllm","unhooked","compare","dose"])
    p.add_argument("scale",type=float,nargs="?",default=1)
    args=p.parse_args()
    if args.stage=="dose":
        dose_check()
        raise SystemExit(0)
    if args.stage=="compare":
        raise SystemExit(0 if compare() else 2)
    if args.stage=="unhooked":
        if "WSP5C_SCALE" in os.environ:
            raise RuntimeError("Unset WSP5C_SCALE for the no-hook control")
        dump(HERE/"vllm_unhooked.json", vengine(None))
        raise SystemExit(0)
    label = f"{args.scale:g}"
    if args.stage=="vllm":
        node_log=HERE/f"nodes_{label}.txt"
        node_log.write_text("")
        os.environ.update(WSP5C_SCALE=str(args.scale),WSP5C_NODES=str(node_log),WSP5C_DIR=str(HERE))
    fn=hf if args.stage=="hf" else vengine
    dump(HERE/f"{args.stage}_{label}.json",fn(args.scale))
