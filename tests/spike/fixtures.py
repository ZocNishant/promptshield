"""Hand-built spike parts and reports for the pure-Python report and budget tests."""

import copy

NAMES = ("resnet50", "deit_s16", "mambavision_t", "resnet50_kan", "resnet50_mlp")
SPIKE_CONFIG = {"images_per_run": 9450, "updates": 9564, "warmup": 5, "timed": 20, "e2e_timed": 50}


def part(name: str, gpu_s: float = 0.5, loader_ips: float = 1000.0, e2e_s: float = 0.4, infer_ips: float = 20.0,
         gpu: str = "NVIDIA RTX PRO 6000 Blackwell Server Edition", status: str = "ok") -> dict:
    p = {"config": name, "status": status, "stage": "done" if status == "ok" else "build",
         "error": None if status == "ok" else "BackboneFailure: boom", "traceback_tail": [],
         "environment": {"gpu": gpu}, "spike_config": dict(SPIKE_CONFIG), "mamba_install": None,
         "started_at": "2026-12-05T10:00:00+00:00", "finished_at": "2026-12-05T10:05:00+00:00"}
    if status == "ok":
        p.update(micro_pairs=8, accumulation_steps=1, params_total=25_000_000, params_image_head=4097,
                 backbone_info={}, inference_images_per_s=infer_ips,
                 gpu_update={"mean_s": gpu_s, "max_s": gpu_s * 1.1, "peak_alloc_bytes": 20 << 30,
                             "peak_reserved_bytes": 22 << 30},
                 loader={"images_per_s": loader_ips, "num_workers": 8},
                 e2e_update={"mean_s": e2e_s, "max_s": e2e_s * 1.2})
    return p


def report(parts: dict | None = None, n: float = 301.0, r: float = 2.0, spike_hours: float = 1.0,
           gpu: str = "NVIDIA RTX PRO 6000 Blackwell Server Edition") -> dict:
    parts = parts if parts is not None else {name: part(name, gpu=gpu) for name in NAMES}
    return {"schema": "step4a-spike/1", "gpu": gpu, "l4": "unmeasured", "n_units": n, "r_gpu": r, "r_gpu_for": gpu,
            "colab_text": "Available: 301 compute units", "spike_hours": spike_hours,
            "spike_config": dict(SPIKE_CONFIG), "configs": copy.deepcopy(parts)}
