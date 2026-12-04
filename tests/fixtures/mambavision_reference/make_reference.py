"""Make ``reference.json``: MambaVision-T-1K logits from transformers 4.x's own loader, on CPU.

Run once, in a throwaway environment with transformers 4.x (never the project's), from the repo root:

    uv venv /tmp/tf4 --python 3.11 && VIRTUAL_ENV=/tmp/tf4 uv pip install "transformers<5" torch==2.15.0 \\
        timm einops safetensors huggingface_hub numpy
    /tmp/tf4/bin/python tests/fixtures/mambavision_reference/make_reference.py > tests/fixtures/mambavision_reference/reference.json

Plain words: load the pinned revision with ``AutoModelForImageClassification.from_pretrained(...,
trust_remote_code=True)``, with mamba-ssm's pure-torch reference scan (``tests/helpers/mamba_stub.py``)
in place of the CUDA kernel, and record the logits for seeded ``torch.rand`` inputs: one at 224x224
(no window padding) and one at 160x256 (the model pads its attention-stage windows). Our loader
(``promptshield.models.backbones.load_mambavision``) must reproduce them within ``tolerance_abs``.
"""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import torch

REPO_ID = "nvidia/MambaVision-T-1K"
REVISION = "b1de77e17599566d98efb701c0231b1095dc3a67"
CASES = [(0, [1, 3, 224, 224]), (1, [1, 3, 160, 256])]
TOLERANCE_ABS = 1e-4


class _Setter:
    @staticmethod
    def setitem(mapping, key, value):
        mapping[key] = value


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "helpers"))
    from mamba_stub import install
    from transformers import AutoModelForImageClassification

    install(_Setter())
    model, loading = AutoModelForImageClassification.from_pretrained(
        REPO_ID, revision=REVISION, trust_remote_code=True, output_loading_info=True)
    model.eval()
    cases = []
    for seed, shape in CASES:
        torch.manual_seed(seed)
        x = torch.rand(*shape)
        with torch.no_grad():
            logits = model(x)["logits"]
        cases.append({"seed": seed, "shape": shape, "input": "torch.manual_seed(seed); torch.rand(*shape)",
                      "input_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                      "logits": [[float(v) for v in row] for row in logits.tolist()]})
    out = {"what": "MambaVision-T-1K ImageNet logits from transformers 4.x's own remote-code loader, CPU, fp32, "
                   "eval mode, mamba-ssm reference scan (tests/helpers/mamba_stub.py)",
           "repo_id": REPO_ID, "revision": REVISION,
           "transformers": importlib.metadata.version("transformers"), "torch": torch.__version__,
           "timm": importlib.metadata.version("timm"),
           "loading_info": {k: sorted(map(str, v)) for k, v in loading.items() if k != "error_msgs"},
           "tolerance_abs": TOLERANCE_ABS, "made_by": "tests/fixtures/mambavision_reference/make_reference.py",
           "cases": cases}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
