"""Smoke-test only: run the frozen front end on the CPU (run 117 was limited to the CPU while run 116 used the GPU).

The frozen code (023 extract.encoder, 044 encode and forecast, 031 restore) is hard-wired to CUDA. `apply` replaces those
four functions in memory, in this process only, with copies that do the same steps on the CPU (float32 instead of
float16 autocast). No file is changed. The scoring passes (--full) never call this module and run the frozen code as is.
"""

import numpy as np


def apply(ev):
    import torch
    prior = ev.prior
    g_enc = prior.encoder.__globals__  # 023_grid_swin/extract.py globals
    g_pilot = {"prepare": prior.prepare, "project": prior.project}  # names imported by 044_noise_robustness/run.py
    g_rest = ev.blur.restore.__globals__  # 031_capture_stress/stress.py globals

    def encoder_cpu():
        net = g_enc["swin_t"](weights=None)
        net.load_state_dict(torch.load(g_enc["WEIGHTS"], map_location="cpu", weights_only=True))
        net.head = torch.nn.Identity()
        return net.requires_grad_(False).eval()

    @torch.inference_mode()
    def encode_cpu(images, net, transform):
        batch = torch.stack([g_pilot["prepare"](image, transform) for image in images])
        grid = net(batch)
        sw = grid.float().mean((1, 2)).numpy().astype(np.float16)
        dims = np.log1p([im.size for im in images]).astype(np.float16)
        return np.column_stack((sw, dims)).astype(np.float32)

    def restore_cpu(path, width, outputs):
        state = torch.load(path, weights_only=False, map_location="cpu")  # project checkpoint listed in run 097 frozen.json
        net = torch.nn.Sequential(torch.nn.Linear(width, 256), torch.nn.GELU(), torch.nn.Linear(256, 128),
                                  torch.nn.GELU(), torch.nn.Linear(128, outputs))
        net.load_state_dict(state["network"])
        state["network"] = net.eval()
        return state

    def forecast_cpu(models, features, direct):
        project = g_pilot["project"]
        return np.column_stack((np.mean([project(m, features, "cpu") for m in models], axis=0), direct))

    prior.encoder, prior.encode, prior.forecast = encoder_cpu, encode_cpu, forecast_cpu
    ev.blur.restore = restore_cpu
    assert g_rest is not None
    return {"cpu_shim": ["encoder", "encode", "forecast", "restore"], "cuda_available": bool(torch.cuda.is_available())}
