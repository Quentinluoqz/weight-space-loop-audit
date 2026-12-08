"""Install via vllm.general_plugins; register hooks at construction, before graph capture."""
import os
from pathlib import Path


def centered_hook(module, args, output):
    import torch
    a = args[0].index_select(-1, module.centered_cols).float()
    s = module.centered_mean - (a * module.centered_q).sum(dim=-1, keepdim=True)
    y = output[0] if isinstance(output, tuple) else output
    y = (y.float() + s * module.centered_u).to(y.dtype)
    return (y, *output[1:]) if isinstance(output, tuple) else y


def install_centered(module, data, layer, device):
    import torch
    for name, prefix in (("cols", "cols"), ("q", "q"), ("mean", "center"), ("u", "u")):
        tensor = torch.as_tensor(data[f"{prefix}{layer}"], device=device)
        module.register_buffer("centered_" + name, tensor, persistent=False)
    module.register_forward_hook(centered_hook)


def register():
    centered = os.environ.get("WSP5C_CENTERED")
    if centered and "WSP5C_SCALE" in os.environ:
        raise ValueError("Constant and centered steering cannot both be active")
    if not centered and "WSP5C_SCALE" not in os.environ:
        return
    import numpy as np
    import torch
    from vllm.model_executor.layers.linear import RowParallelLinear
    if getattr(RowParallelLinear, "_wsp5c_registered", False):
        return
    import inspect
    ctor = RowParallelLinear.__init__
    signature = inspect.signature(ctor)
    def initialize(self, *args, **kwargs):
        ctor(self, *args, **kwargs)
        name = signature.bind(self, *args, **kwargs).arguments.get("prefix", "")
        for layer in (15, 19):
            if not name.endswith(f".layers.{layer}.mlp.down_proj"):
                continue
            if centered:
                with np.load(centered) as data:
                    install_centered(self, data, layer, "cuda")
            else:
                with np.load(Path(os.environ["WSP5C_DIR"]) / "bias.npz") as data:
                    bias = torch.as_tensor(data[str(layer)], device="cuda", dtype=torch.bfloat16)
                self.register_buffer("_wsp5c_bias", bias * float(os.environ["WSP5C_SCALE"]), persistent=False)
                def inject(module, args, output):
                    if isinstance(output, tuple):
                        return (output[0] + module._wsp5c_bias, *output[1:])
                    return output + module._wsp5c_bias
                self.register_forward_hook(inject)
            with open(os.environ["WSP5C_NODES"], "a") as f:
                print(name, file=f)
    RowParallelLinear.__init__ = initialize
    RowParallelLinear._wsp5c_registered = True
