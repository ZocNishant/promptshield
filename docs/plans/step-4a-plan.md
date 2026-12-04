# Step 4a Feasibility Spike Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, on whatever Colab GPU is available, whether all four Step 5 configurations train at native 1280×800. Then compute the spec's budget formulas and go/reopen decisions from one JSON report.

**Architecture:**
- **Small model wrappers** in `src/promptshield/models/`:
  - frozen-statistics BN;
  - three backbones, each returning a 25×40 stride-32 map;
  - the image, MLP, KAN and patch heads, run in fp32 outside autocast.
- **The spike** in `src/promptshield/spike/`:
  - one CLI run **per configuration**, in its own process, so an OOM or a CUDA fault can't affect another configuration;
  - each run writes `part-<config>.json`;
  - a merge step builds `spike.json` with the GPU, N and R_gpu;
  - a pure-Python budget module turns `spike.json` into `budget.json` and `spike.md`.
- **The Colab notebook** only runs these CLIs. No logic lives in the notebook.
- **This is not the training pipeline.** The loss, loader and augmentation here are cost proxies. They have the right shapes and normalisation, but 4e will build the real ones.

**Tech Stack:** Python 3.11, uv, pytest, numpy and Pillow (CI). In the `ml` group: torch, torchvision, transformers, and **timm (new)**. On Colab only, outside `uv.lock`: mamba-ssm and causal-conv1d.

**Spec:** [docs/specs/step-4-training.md](../specs/step-4-training.md): "PRs → 4a", "Model", "Labels and loss → Gradient accumulation", "Augmentation", "Training recipe", "Compute". Also read the DECISIONS entries dated 2026-12-04 and the human's 4a answers (Decisions 1–4 below).

## Global Constraints

- **Input:** 1280×800 (W×H), **never** resized, cropped, tiled or padded by our code. Tensor shape `(B, 3, 800, 1280)`.
- **Backbone output:** a `(B, C, 25, 40)` map at stride 32. A different shape is a configuration **failure**, reported with the exact shape. It is never adapted.
- **Effective update:** 8 pairs = 16 images, with both twins in the same micro-batch.
  - Micro-batch candidates are 8, 4, 2 and 1 pairs; the largest that fits is used.
  - The loss is a sum over the micro-batch, divided by the whole update's I = 16 and P = 8.
  - Gradients are clipped once (global norm 1.0) after the last micro-batch, then the AdamW step runs.
- **Optimizer:** AdamW.
  - Learning rate 1e-4 for the backbone and 1e-3 for the heads.
  - Weight decay 0.05, but 0 on biases, BN γ/β and head biases. *(Corrected by the human after the plan was approved: also 0 on LayerNorm weights and timm's `no_weight_decay()` names; see the spec and DECISIONS 2026-12-04.)*
- **Precision:** bf16 autocast for the backbone. The heads run in fp32 with autocast disabled.
- **BN:** every `BatchNorm2d` is replaced by `FrozenStatsBatchNorm2d` (pretrained running stats, buffers never updated, γ/β trainable). This applies to ResNet-50 and to any BN inside MambaVision.
- **Timing:** 5 warm-up updates (excluded), then 20 timed updates. Report the mean and max per update (`torch.cuda.synchronize` around each), and the peak memory from `max_memory_allocated` / `max_memory_reserved`, reset after warm-up so optimizer state is already allocated.
- **End-to-end timing:** 5 warm-up updates, then 50 timed updates, using the real loader and the GPU together.
- **U** = 9,564 (canonical). It can be overridden on the budget CLI after a cut. U for E epochs = 797·E.
- **Step 4 cap** = ⌊N/2⌋. **Step 5 budget** = N − ⌊N/2⌋.
- **Exit codes:**
  - 0: OK;
  - 1: a failure inside the run;
  - 2: refused input (missing or non-positive N or R_gpu, an output that exists, a malformed report). Nothing is written.
- **Outputs are no-clobber** through `promptshield.eval.publish.publish_no_clobber`. Nothing deletes or overwrites.
- **Outputs:** `results/step-4/spike/{part-*.json, spike.json, budget.json, spike.md}`.
- **AGENTS.md:**
  - DECISIONS entries for every choice below;
  - a PROGRESS.md entry;
  - lint with exactly `uv run ruff check` (it covers the notebook);
  - the human runs `uv run pytest`; agents never merge.

## Decisions (human, 2026-12-04, answering the 4a questions; go into DECISIONS in Task 9)

1. **KAN:** `efficient-kan` (Blealtan), with its `KANLinear` vendored at a **pinned commit** into `src/promptshield/models/kan.py`.
   - Attribution: an attribution header (repo, commit, author), its MIT `LICENSE` beside it as `src/promptshield/models/LICENSE-efficient-kan`, and a README Credits line.
   - Settings: B-splines, grid 5, order 3 (the library defaults at that commit).
   - KAN image head: [GAP;GMP] 4096 → KAN[4096→64→1], on ResNet-50. The patch head is unchanged.
   - **Step 5's comparison partner is an MLP head of the same shape [4096→64→1],** not the linear head. Parameter counts are reported for both, and the spike measures the MLP head too.
2. **MambaVision-T:** `nvidia/MambaVision-T-1K` through transformers `trust_remote_code`, at a pinned revision.
   - The report records the SHA-256 of every downloaded remote-code `.py` file.
   - If it fails, or would need padding or resizing at 1280×800, the spike reports a **failure with the exact error**. There is no workaround in code; any workaround is the human's decision.
3. **ViT-S/16 = DeiT-S:** timm `deit_small_patch16_224` (non-distilled, ImageNet-1k only), at a pinned HF revision.
   - `img_size=(800, 1280)` with interpolated position embeddings.
   - sdpa: `fused_attn` is asserted true.
   - 50×80 tokens (class token dropped) → 2×2 average pool → 25×40, then the same heads.
   - **Why:** all three backbones then have ImageNet-1k-only pretraining, so Step 5 compares architectures, not pretraining data.
   - timm is added to the `ml` group.
4. **Budget inputs:**
   - Per configuration, t_upd = max(GPU mean update time, 16 ÷ loader images/s, end-to-end mean update time). The report shows all three.
   - The loader is measured with the planned `num_workers`, reading from the VM's local disk.
   - inference_h = 9,450 images per run ÷ the measured forward-only images/s. The 9,450 images are val 1,350, test_id 1,350, test_ood 1,500, the novelty probe 1,200, and a scale-probe upper bound of 4,050.
   - Max update time is reported but not used in the formulas.

## Decisions this plan makes beyond the spec (approve or change)

5. **mamba-ssm and causal-conv1d are not in `uv.lock`.** They need CUDA to build, and the spec says they aren't required on the Mac. The notebook installs them on Colab with `uv pip install --no-build-isolation` at the versions pinned in `configs/step4/spike.json`. The install's success, versions and stderr tail go in the report. A failed install fails only `mambavision_t`.
6. **Pins live in `configs/step4/spike.json`:**
   - the DeiT and MambaVision HF revisions;
   - the efficient-kan commit;
   - the mamba-ssm and causal-conv1d versions;
   - `num_workers`;
   - the counts (warm-up 5, timed 20, end-to-end 50, micro candidates [8, 4, 2, 1], images per run 9,450).

   The implementer looks up the current revisions and versions on the day and records them in DECISIONS.
7. **Planned `num_workers` = min(8, os.cpu_count())** on the VM, stored as the config default `"num_workers": "auto"`. The report records the value it resolved to.
8. **The GPU update timing uses synthetic tensors,** with fixed-seed random pixels and random labels. Data cost is captured separately by the loader and end-to-end measurements (Decision 4).
9. **Spike cost proxies:**
   - **Loss:** image BCE + patch BCE over all cells + pair margin ranking, with λ = 1 and μ = 0.5, normalised as in the Global Constraints. No ignore mask or balancing, since 4e builds those.
   - **Augmentation:** the spec's four operations at the spec's probabilities and parameter ranges, with shared parameters per pair. It is a throughput proxy, not 4e's tested implementation.
10. **Spike hours** = the VM's uptime (`/proc/uptime`) when `spike.json` is merged. It covers install, unpack and all measurements. The human fills N from the Colab page **before** the spike, so N doesn't already include the spike's spend.
11. **GPU type and L4:** the GPU name comes from `torch.cuda.get_device_name()`. `"l4": "measured"` only if that name contains `L4`; otherwise `"unmeasured"`.
12. **CI:** CI doesn't install the `ml` group, so the torch tests are marked `ml` and skip there. The budget, report, config, augmentation-proxy and notebook-structure tests are pure Python and run in CI. The torch tests run on the Mac after `uv sync --group ml`, on CPU with `pretrained=False`, so no weights are downloaded.

## Open questions for the human (asked with the plan; answer before Task 3 and Task 7)

- **Q-A (MambaVision's own window padding).** MambaVision-T's attention stages use fixed windows. Window sizes in the T-1K config are 8, 8, 14 and 7; please check against the pinned revision. At 1280×800 the stride-16 map (50×80) and stride-32 map (25×40) aren't multiples of 14 and 7.
  - I believe the model's **own** code pads internally before windowing (to be confirmed).
  - Under Decision 2, is that a failure, or a recorded fact?
  - **Recommendation:** record it as a fact (`internal_window_padding` with the per-stage amounts), not a failure. It is the published architecture's behaviour at any non-multiple size, and our code adds nothing. Any padding **our** wrapper would need stays a failure.
- **Q-B (Step 5 run count).** The spec's Step 5 projection has 12 runs: 3 backbones × 3 seeds, plus KAN × 3. Decision 1 makes the KAN partner a new MLP head, which is 3 more runs if it is trained separately.
  - **Recommendation:** project with **15 runs** and decide go/reopen on 15. Also show the 12-run figure. Record this in DECISIONS as a spec amendment.

---

## File structure

| File | Responsibility |
| --- | --- |
| `configs/step4/spike.json` | pins and counts (Decision 6) |
| `src/promptshield/models/frozen_bn.py` | `FrozenStatsBatchNorm2d`, `freeze_batchnorm` |
| `src/promptshield/models/kan.py`, `LICENSE-efficient-kan` | the vendored KAN |
| `src/promptshield/models/heads.py` | image, MLP, KAN and patch heads; `TwoHeadModel` |
| `src/promptshield/models/backbones.py` | `build_backbone` for `resnet50`, `deit_s16`, `mambavision_t` |
| `src/promptshield/spike/configs.py` | the five spike configurations and `build_model` |
| `src/promptshield/spike/update.py` | proxy loss, one accumulated update, micro-batch choice, timing |
| `src/promptshield/spike/loader.py` | v1 train pair reader, augmentation proxy, throughput |
| `src/promptshield/spike/run.py` | CLI: measure one configuration → `part-<config>.json` |
| `src/promptshield/spike/report.py` | CLI: merge parts, N, R_gpu, GPU and uptime → `spike.json` |
| `src/promptshield/spike/budget.py` | CLI: formulas and decisions → `budget.json` and `spike.md` |
| `notebooks/step4a_spike_colab.ipynb` | the Colab run |
| `tests/models/`, `tests/spike/` | tests |

---

### Task 1: Config file and `ml` group update

**Files:**
- Create: `configs/step4/spike.json`, `src/promptshield/spike/__init__.py`, `src/promptshield/spike/configs.py` (loader part only)
- Modify: `pyproject.toml` (add `timm` to `ml`), `uv.lock`, `tests/conftest.py` (`ml` group modules add `"timm"`)
- Test: `tests/spike/test_config.py`

**Interfaces:**
- Produces: `load_spike_config(path: Path = Path("configs/step4/spike.json")) -> SpikeConfig`. `SpikeConfig` is a frozen dataclass with these fields:
  - `deit_revision: str`, `mambavision_revision: str`, `efficient_kan_commit: str`;
  - `mamba_ssm_version: str`, `causal_conv1d_version: str`;
  - `num_workers: int | Literal["auto"]`;
  - `warmup: int = 5`, `timed: int = 20`, `e2e_timed: int = 50`, `micro_candidates: tuple[int, ...] = (8, 4, 2, 1)`;
  - `images_per_run: int = 9450`, `updates: int = 9564`.

  Raises `SpikeInputError(ValueError)` on a problem.
- `resolve_workers(cfg, cpu_count: int) -> int` returns min(8, cpu_count) for `"auto"`.

- [ ] **Step 1: Write the failing tests:**
  - `test_config_loads_committed_file`: committed values; revisions are 40-hex.
  - `test_config_refuses_missing_key`, `test_config_refuses_nonpositive_count`, `test_config_refuses_micro_candidates_not_descending_to_1`.
  - `test_resolve_workers_auto`: cpu 4 → 4, cpu 12 → 8.
- [ ] **Step 2:** `uv run pytest tests/spike/test_config.py -v`. Expect FAIL (no module).
- [ ] **Step 3:** Implement. Look up and pin the DeiT and MambaVision HF revisions, the efficient-kan commit and the mamba-ssm and causal-conv1d versions current today. Run `uv add --group ml timm` (pin the resolved version in the lock).
- [ ] **Step 4:** Run the tests: PASS. Run `uv run ruff check`: clean.
- [ ] **Step 5: Commit** `Step 4a: spike config and timm in the ml group`.

### Task 2: Frozen-statistics BN and heads (incl. vendored KAN)

**Files:**
- Create: `src/promptshield/models/frozen_bn.py`, `kan.py`, `LICENSE-efficient-kan` and `heads.py`
- Modify: `README.md` (Credits)
- Test: `tests/models/test_frozen_bn.py`, `tests/models/test_heads.py` (all `@pytest.mark.ml`)

**Interfaces:**
- `FrozenStatsBatchNorm2d(nn.Module)`:
  - built from a `BatchNorm2d` by `FrozenStatsBatchNorm2d.from_bn(bn)`;
  - buffers `running_mean` and `running_var` (never updated), `eps`;
  - parameters `weight` and `bias` (trainable);
  - `forward` normalises with the buffers in both `train()` and `eval()` modes.
- `freeze_batchnorm(module: nn.Module) -> int` replaces every `nn.BatchNorm2d` in place and returns the count.
- Heads:
  - `ImageHead(c: int)`: [GAP; GMP] → `Linear(2c, 1)`;
  - `MLPHead(c, hidden=64)`: [GAP; GMP] → Linear(2c, 64) → GELU → Linear(64, 1);
  - `KANHead(c, hidden=64)`: [GAP; GMP] → `KAN([2c, 64, 1])`.

  Each maps `(B, c, 25, 40)` → `(B,)` logits.
- `PatchHead(c)`: a 1×1 `Conv2d(c, 1)` mapping `(B, c, 25, 40)` → `(B, 25, 40)`.
- `TwoHeadModel(backbone: nn.Module, image_head, patch_head)`, `.forward(x) -> tuple[Tensor, Tensor]`:
  - the backbone runs under the caller's autocast;
  - the heads run inside `torch.autocast(device_type, enabled=False)` on `feat.float()`;
  - both outputs are fp32.
- `param_groups(model: TwoHeadModel, lr_backbone=1e-4, lr_head=1e-3, wd=0.05) -> list[dict]` follows the spec's no-decay rule: 1-D params, every `bias`, and `FrozenStatsBatchNorm2d` weight and bias.

- [ ] **Step 1: Write the failing tests:**
  - `test_frozen_bn_buffers_bit_identical_after_step`: a small conv+BN net, one AdamW step in `train()`; the buffers are `torch.equal` to before, and γ/β changed.
  - `test_frozen_bn_output_independent_of_batchmates`: an image's output is equal (atol 1e-6) alone and batched with a random image.
  - `test_freeze_batchnorm_counts_resnet50`: on a torchvision resnet50 with `weights=None`, the count is 53, and no `nn.BatchNorm2d` remains.
  - `test_heads_shapes_and_fp32`: under CPU bf16 autocast with a `(2, 2048, 25, 40)` bf16 feature, the logits are `(2,)` and `(2, 25, 40)`, both `torch.float32`.
  - `test_mlp_and_kan_param_counts`: MLP = 4096·64 + 64 + 64 + 1. The KAN count equals the vendored formula (record the number).
  - `test_param_groups_no_decay_set`: no bias or BN parameter is in the decay group, and every trainable parameter is in exactly one group.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement.
  - Vendor `KANLinear` and `KAN` verbatim at the pinned commit.
  - The header names the repo URL, the commit, the author and "MIT, see LICENSE-efficient-kan", and records the only edits: imports and ruff fixes.
  - Add the README Credits line.
- [ ] **Step 4:** `uv run pytest tests/models -v`: PASS. `uv run ruff check`: clean.
- [ ] **Step 5: Commit** `Step 4a: frozen-stats BN, image/MLP/KAN/patch heads (efficient-kan vendored)`.

### Task 3: Backbones at native 1280×800

**Files:**
- Create: `src/promptshield/models/backbones.py`
- Test: `tests/models/test_backbones.py` (`ml`; MambaVision test also skips without CUDA)

**Interfaces:**
- `class BackboneFailure(RuntimeError)`: a message with the exact cause and shapes.
- `build_backbone(name: Literal["resnet50", "deit_s16", "mambavision_t"], *, pretrained: bool, cfg: SpikeConfig) -> tuple[nn.Module, int, dict]`. It returns the module, its out-channels and an `info` dict. Every backbone outputs `(B, C, 25, 40)` for a `(B, 3, 800, 1280)` input.
- **`resnet50`:**
  - torchvision `resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)`;
  - the trunk up to `layer4`, then `freeze_batchnorm`;
  - C = 2048;
  - `info["weights_sha256"]` is the SHA-256 of the weights file in the torch hub cache.
- **`deit_s16`:**
  - `timm.create_model("deit_small_patch16_224", pretrained=pretrained, img_size=(800, 1280), num_classes=0)`, with the weights taken from the pinned revision: download the weights file with `huggingface_hub.hf_hub_download(repo_id, filename, revision=cfg.deit_revision)` and pass `pretrained_cfg_overlay=dict(file=<path>)`. timm then interpolates the position embeddings when it loads them. Record the file's SHA-256 in `info`;
  - assert every attention block has `fused_attn is True`, otherwise `BackboneFailure`;
  - `forward_features` → drop the class token → reshape to `(B, 384, 50, 80)` → `avg_pool2d(2)`;
  - C = 384;
  - `info["pos_embed_interpolated_from"] = (14, 14)`.
- **`mambavision_t`:**
  - `AutoModel.from_pretrained("nvidia/MambaVision-T-1K", revision=..., trust_remote_code=True)`, then `freeze_batchnorm`;
  - the last-stage feature map is used. If its shape isn't `(B, 640, 25, 40)`, raise `BackboneFailure` with the shape;
  - C = 640;
  - `info["remote_code_sha256"] = {filename: sha256}` over the `.py` files in the HF module cache for that revision;
  - `info["stage_resolutions"]` and `info["window_sizes"]` come from the model config. `info["internal_window_padding"]` holds the per-stage pad amounts, recorded per Q-A's answer.
  - The wrapper never pads or resizes.
- An import or install failure is raised as `BackboneFailure(f"{type(e).__name__}: {e}")`.

- [ ] **Step 1: Write the failing tests:**
  - `test_resnet50_native_grid`: with `pretrained=False` on CPU, `(1, 3, 800, 1280)` → `(1, 2048, 25, 40)`.
  - `test_deit_native_grid_and_sdpa`: with `pretrained=False`, → `(1, 384, 25, 40)`; `fused_attn` is true in every block.
  - `test_wrong_input_size_is_failure_not_adapted`: a `(1, 3, 224, 224)` input to resnet50 gives a map that isn't 25×40, and the shape check raises `BackboneFailure` naming `(7, 7)`.
  - `test_mambavision_native_grid` (`ml`, CUDA + mamba_ssm importable, else skip): pretrained → `(1, 640, 25, 40)` or `BackboneFailure`; `remote_code_sha256` is non-empty.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement `build_backbone` plus a shared `check_grid(feat, c)`.
- [ ] **Step 4:** `uv run pytest tests/models/test_backbones.py -v`: PASS, with the Mamba test skipped on the Mac.
- [ ] **Step 5: Commit** `Step 4a: ResNet-50, DeiT-S and MambaVision-T backbones at 1280x800`.

### Task 4: Spike configurations and one accumulated update with timing

**Files:**
- Create: `src/promptshield/spike/update.py`
- Modify: `src/promptshield/spike/configs.py` (adds the model part)
- Test: `tests/spike/test_update.py` (`ml`)

**Interfaces:**
- `CONFIGS: dict[str, tuple[str, str]]` maps a name to (backbone, image head):
  - `resnet50` → (`resnet50`, `linear`);
  - `deit_s16` → (`deit_s16`, `linear`);
  - `mambavision_t` → (`mambavision_t`, `linear`);
  - `resnet50_kan` → (`resnet50`, `kan`);
  - `resnet50_mlp` → (`resnet50`, `mlp`).
- `build_model(name, *, pretrained, cfg) -> tuple[TwoHeadModel, dict]`. The info includes `params_total` and `params_image_head`.
- `synthetic_update_batch(pairs=8, seed=0, device) -> Batch` returns a dataclass with these fields:
  - `x (16, 3, 800, 1280)`, where twins are rows 2k and 2k+1;
  - `y_img (16,)`, with 1 for the injected twin;
  - `y_patch (16, 25, 40)`.
- `proxy_loss_sum(img_logit, patch_logit, batch_slice) -> Tensor` returns the **sum** of the per-image BCE terms, plus the per-image mean patch BCE, plus 0.5 × the per-pair margin hinge. The caller divides by I and P (see `accumulated_update`).
- `accumulated_update(model, opt, batch, micro_pairs: int, device) -> float`:
  - splits the batch into whole-pair micro-batches;
  - for each micro-batch, runs the backward pass on (image sum)/I + λ·(patch sum)/I + μ·(rank sum)/P, using the whole update's I and P;
  - runs `clip_grad_norm_(…, 1.0)` once, then `opt.step()` and `zero_grad(set_to_none=True)`;
  - returns the update loss.
- `choose_micro_pairs(model, opt, batch, candidates, device) -> int` tries one update per candidate in order.
  - `torch.cuda.OutOfMemoryError` → free the memory, `empty_cache`, try the next.
  - If all fail, raise `BackboneFailure("OOM at 1 pair")`.
  - Since this runs an update, the timing that follows reuses this optimizer state.
- `time_updates(model, opt, make_batch, micro_pairs, warmup, timed, device) -> dict` returns `{mean_s, max_s, times_s, peak_alloc_bytes, peak_reserved_bytes}`. The memory fields are null on CPU; the peak counter is reset after warm-up.
- `time_inference(model, batch, warmup, timed, device) -> float` returns forward-only images/s under bf16 autocast in `no_grad`.

- [ ] **Step 1: Write the failing tests** (on a tiny stand-in backbone, a conv with 25×40 output on 32×32-px input, to stay fast on CPU):
  - `test_accumulation_matches_unsplit`: micro 8 vs 4 vs an uneven 3 + 5. The grads before clipping and the params after one step match (atol 1e-6). A version that averages micro-batch means fails this.
  - `test_clip_called_once_per_update`: monkeypatch `clip_grad_norm_`; it is called once.
  - `test_choose_micro_pairs_falls_back_on_oom`: a fake model raises `torch.cuda.OutOfMemoryError` when the micro-batch is above 2 pairs → 2. When it always raises → `BackboneFailure`.
  - `test_time_updates_excludes_warmup`: with warmup 5 and timed 20, `times_s` has length 20 and the model ran 25 updates.
  - `test_configs_param_counts` (resnet50, `pretrained=False`): `resnet50_kan.params_image_head` > `resnet50_mlp.params_image_head` > `resnet50.params_image_head`.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run: PASS.
- [ ] **Step 5: Commit** `Step 4a: accumulated AdamW update, micro-batch choice, update and inference timing`.

### Task 5: Loader and augmentation proxy

**Files:**
- Create: `src/promptshield/spike/loader.py`
- Test: `tests/spike/test_loader.py`

**Interfaces:**
- `train_pairs(dataset_root: Path) -> list[tuple[Path, Path, dict]]` reads `manifest.jsonl` and the labels.
  - It returns (clean image, injected image, injected label) for every `split == "train"` pair, in pair-id order.
  - A pair without exactly one clean and one injected image raises `SpikeInputError`.
  - It doesn't verify the inventory: the zip was SHA-checked on unpack.
- `sample_aug_params(rng: np.random.Generator) -> AugParams` follows the spec table:
  - shift: dx and dy in 0–31;
  - JPEG: p 0.5, quality 60–95;
  - brightness/contrast: p 0.5, c ∈ [0.9, 1.1], b ∈ [−0.1, 0.1];
  - blur: p 0.2, σ 0.3–0.7.
- `augment(img: np.ndarray[uint8, (800,1280,3)], p: AugParams) -> np.ndarray[float32, (3,800,1280)]`:
  - an edge-pad shift, then a crop back to 1280×800;
  - JPEG with Pillow;
  - x′ = clip((x − 0.5)·c + 0.5 + b, 0, 1);
  - Pillow `GaussianBlur(radius=σ)`.
- `decode(path) -> np.ndarray` refuses (`SpikeInputError`) any image that isn't 1280×800 RGB.
- `pair_sample(pair, rng) -> tuple[np.ndarray, np.ndarray]` returns both twins, augmented with **one shared** `AugParams`.
- `loader_throughput(pairs, num_workers, n_updates, seed) -> dict` (torch DataLoader, `pin_memory=True`, batch = 8 pairs) returns `{images_per_s, num_workers, n_images}`.
- `real_update_batches(pairs, num_workers, seed)` is an iterator of `Batch` (as in Task 4), with random patch labels, used for the end-to-end timing.

- [ ] **Step 1: Write the failing tests.** These are pure numpy and Pillow (CI), except the last, which is marked `ml`.
  - `test_train_pairs_groups_twins`: on a tmp dataset with 3 pairs (1280×800 PNGs written in the test), the result has 3 entries and the clean and injected images in the right order.
  - `test_train_pairs_refuses_missing_twin`.
  - `test_decode_refuses_wrong_size`.
  - `test_aug_params_ranges_and_seeded`: 1,000 draws stay in range; the same seed gives the same draws.
  - `test_augment_shape_and_range`: `(3, 800, 1280)`, float32, values in [0, 1].
  - `test_twins_share_params`: on a pair of identical images, the augmented outputs are equal.
  - `test_loader_throughput_reports_workers` (`ml`): with 0 workers and 2 updates, `n_images == 32`.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run: PASS. `uv run ruff check`: clean.
- [ ] **Step 5: Commit** `Step 4a: v1 train pair reader, augmentation cost proxy, loader throughput`.

### Task 6: `spike.run` CLI → `part-<config>.json`

**Files:**
- Create: `src/promptshield/spike/run.py`
- Test: `tests/spike/test_run.py` (`ml`)

**Interfaces:**
- `python -m promptshield.spike.run --config <name> --dataset data/generated/v1 --out results/step-4/spike [--device cuda] [--mamba-install-log PATH]`.
- **Exit codes:**
  - 2: unknown config, `--out/part-<config>.json` already exists, or the dataset is missing;
  - 0: the part was written, **even when the configuration failed**. A failure is a result.
- **The part's fields:**
  - `config`;
  - `status`: `"ok"` or `"failed"`;
  - `error`: the exact `type: message` text, plus the last 20 traceback lines;
  - `backbone_info`, `params_total`, `params_image_head`, `micro_pairs`, `accumulation_steps`;
  - `gpu_update`: from `time_updates`;
  - `inference_images_per_s`;
  - `loader`: from `loader_throughput`;
  - `e2e_update`: `time_updates` with the real batches and `e2e_timed`;
  - `environment`: GPU name, torch, CUDA, timm, transformers, mamba_ssm and causal_conv1d versions (or null), and `cudnn.benchmark`;
  - `mamba_install`: for `mambavision_t`, from the log (`ok`, versions and stderr tail);
  - `started_at` and `finished_at`.
- **Order:** build → `choose_micro_pairs` → GPU timing → inference timing → loader → end-to-end. On any exception, the run writes what it has, with `status: "failed"`.

- [ ] **Step 1: Write the failing tests** (CPU; monkeypatch `build_model` to the tiny stand-in, and lower the warm-up and timed counts with a test-only config path):
  - `test_run_writes_complete_part`: every field is present, and `status` is `ok`.
  - `test_run_records_failure_with_exact_error`: `build_model` raises `BackboneFailure("boom (1, 640, 26, 40)")` → exit 0, `status` is `failed`, and `error` contains that text.
  - `test_run_refuses_existing_part`: exit 2, and the file is unchanged.
  - `test_run_refuses_unknown_config`: exit 2.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Implement. Publish with `publish_no_clobber`.
- [ ] **Step 4:** Run: PASS.
- [ ] **Step 5: Commit** `Step 4a: per-configuration spike run CLI`.

### Task 7: `spike.report` merge and `spike.budget` formulas

**Files:**
- Create: `src/promptshield/spike/report.py`, `src/promptshield/spike/budget.py`
- Test: `tests/spike/test_report.py`, `tests/spike/test_budget.py` (pure Python, run in CI)

**Interfaces:**
- **`python -m promptshield.spike.report --parts DIR --n-units N --r-gpu R --colab-text "<exact Colab page text>" --out DIR/spike.json [--uptime-file /proc/uptime]`** merges the five parts.
  - It refuses (exit 2) if N or R is missing, non-positive or non-finite, if a part is missing or duplicated, if parts have different GPU names, or if the output exists.
  - Its fields: `gpu`, `l4` (`measured` or `unmeasured`), `n_units`, `r_gpu`, `r_gpu_for` (the GPU name), `colab_text`, `spike_hours` (uptime ÷ 3600), `configs: {name: part}` and `schema: "step4a-spike/1"`.
- **`validate_report(obj) -> None`** raises `SpikeInputError` on a schema violation.
- **`compute_budget(report: dict, updates: int | None = None, step5_runs: Literal[12, 15] = 15) -> dict`**, where `updates` defaults to the config's 9,564. It is pure, with no I/O. For each config with `status == "ok"`:
  - `t_upd_s` = max(`gpu_update.mean_s`, 16 / `loader.images_per_s`, `e2e_update.mean_s`), plus the name of the term that won;
  - `train_h = U · t_upd_s / 3600`;
  - `infer_h = images_per_run / inference_images_per_s / 3600`.
- **The budget figures:**
  - `cap4 = floor(N/2)`;
  - `step4_planned = R · (spike_hours + 6 · (train_h[resnet50] + infer_h[resnet50]))`;
  - `step4_fits = 3 · step4_planned ≤ 2 · cap4`;
  - `budget5 = N − floor(N/2)`;
  - `step5_projection = R · Σ runs (train_h + infer_h)`. The runs are 3 × {resnet50, deit_s16, mambavision_t, resnet50_kan}, plus 3 × resnet50_mlp when `step5_runs` is 15. Both the 12-run and 15-run figures are always reported, and the decision uses `step5_runs`.
  - `step5_fits = step5_projection ≤ budget5`.
- **The decisions block:**
  - `reopen_input`: true if any config failed, listing them;
  - `reopen_no_resume`: `train_h[resnet50] > 2` (each config's single-run hours is reported too);
  - `reopen_step5_scope`: not `step5_fits`. It is `null`, with a reason, if a Step 5 config failed;
  - `epoch_cut_needed`: not `step4_fits`;
  - `suggested_epochs`: the largest E in 1–12 with `step4_planned(U = 797·E)` fitting, or `null` with "no epoch count fits". It is a suggestion only; the human decides once, in DECISIONS.
- **`python -m promptshield.spike.budget --report spike.json --out DIR [--updates U] [--step5-runs 15]`** writes `budget.json` and `spike.md` no-clobber.
  - `spike.md` has a GPU and N/R header, a per-config table (micro-batch, peak memory, GPU mean/max, loader-bound, end-to-end mean, t_upd and its winning term, inference img/s, single-run hours, status and error), the formulas with numbers substituted, and the four decisions.
  - With `--updates`, outputs go to `budget-U<U>.json` and `spike-U<U>.md`, so the original is never overwritten.

- [ ] **Step 1: Write the failing tests** on a hand-built report fixture.
  - `test_t_upd_takes_max_and_names_term`: three cases, where the GPU, the loader and end-to-end each win.
  - `test_step4_planned_hand_computed`: with N = 301, R = 2.0, spike 1 h, t = 0.5 s, inference 20 img/s, U = 9,564, cap4 = 150 and planned = 2·(1 + 6·(1.3283 + 0.13125)), checked to 1e-9.
  - `test_step4_fits_boundary`: planned exactly 2/3 of the cap fits; one unit more doesn't.
  - `test_step5_12_vs_15_runs`: both figures are present, and the decision follows `step5_runs`.
  - `test_reopen_input_on_failed_config`: a failed `mambavision_t` gives `reopen_input` true and `reopen_step5_scope` null with a reason.
  - `test_reopen_no_resume_over_2h`: resnet50 train_h of 2.0001 → true; exactly 2.0 → false.
  - `test_suggested_epochs`: a case where E = 9 fits and E = 10 doesn't → 9; a case where nothing fits → null with the reason.
  - `test_updates_override_recomputes_and_new_filenames`.
  - `test_report_refuses`: N 0, R −1, NaN, a missing part, mixed GPUs and an existing output each give exit 2, with nothing written.
  - `test_l4_flag`: "NVIDIA L4" → measured; "NVIDIA RTX PRO 6000 Blackwell Server Edition" → unmeasured.
  - `test_spike_md_lists_every_config_and_decision`.
- [ ] **Step 2:** `uv run pytest tests/spike/test_budget.py tests/spike/test_report.py -v`: FAIL.
- [ ] **Step 3:** Implement. Comparisons in the formulas use plain floats except `step4_fits`, which uses the stated integer-safe form.
- [ ] **Step 4:** Run: PASS.
- [ ] **Step 5: Commit** `Step 4a: spike report merge and budget formulas`.

### Task 8: Colab notebook

**Files:**
- Create: `notebooks/step4a_spike_colab.ipynb`
- Test: `tests/spike/test_notebook.py` (pure: parses the JSON)

**The cells, in order:**

0. **Markdown:** the purpose, the Drive files needed (`v1.zip` with its SHA-256; the `promptshield-4a.bundle` of branch `step-4a-spike`), and "fill N and R first".
1. **`!nvidia-smi`** with the name and total memory.
2. **The `N_UNITS`, `R_GPU` and `COLAB_TEXT` assignments.** The text says "copy from your Colab page before running anything else". The cell raises `SystemExit` if any is still `None` or N or R is ≤ 0.
3. **Drive mount and file check** (as in Step 3).
4. **The clone from the bundle,** then `uv sync --group ml` and the torch, CUDA and bf16 print.
5. **The mamba-ssm and causal-conv1d install** at the versions in `configs/step4/spike.json`, with output teed to `/content/mamba_install.log` and the exit code appended. It **doesn't stop** on failure. Then an import check (a tiny `selective_scan_fn` call and a `causal_conv1d_fn` call on CUDA), also logged.
6. **`scripts/colab_unpack.py`** for `v1.zip` with its pinned SHA-256, onto `/content/promptshield/data/generated` (local disk).
7. **Five cells,** one per config: `!uv run --group ml python -m promptshield.spike.run --config <name> --dataset data/generated/v1 --out results/step-4/spike --device cuda [--mamba-install-log /content/mamba_install.log]`.
8. **Merge:** `promptshield.spike.report` with N, R and the text.
9. **Budget:** `promptshield.spike.budget`, then display `spike.md`.
10. **Copy `results/step-4/spike/` to `MyDrive/promptshield/results/step-4-spike/`,** refused if it exists (as in Step 3).
11. **Markdown:** back on the Mac, copy the folder into the repo and commit `spike.json`, `budget.json`, `spike.md` and the parts. N, R and the Colab text go into DECISIONS.

- [ ] **Step 1: Write the failing tests:**
  - `test_notebook_runs_every_config`: one `spike.run` call per name in `CONFIGS`.
  - `test_notebook_nr_guard_before_any_run`: the N/R cell comes before the clone cell, and contains `SystemExit`.
  - `test_notebook_uses_pinned_zip_sha`.
  - `test_notebook_has_no_outputs`: outputs cleared, and `execution_count` null.
- [ ] **Step 2:** Run: FAIL.
- [ ] **Step 3:** Write the notebook.
- [ ] **Step 4:** Run the tests: PASS. `uv run ruff check`: clean (it lints the notebook).
- [ ] **Step 5: Commit** `Step 4a: Colab spike notebook`.

### Task 9: DECISIONS, PROGRESS, and the human's Colab run

**Files:**
- Modify: `DECISIONS.md`, `PROGRESS.md`
- Later, from the human's run: `results/step-4/spike/*`

- [ ] **Step 1: The DECISIONS entry** "Step 4a: spike choices (human)" covers:
  - Decisions 1–4, with the KAN/MLP partner rule;
  - the pinned revisions, commit and versions;
  - Decisions 5–12 as approved;
  - the answers to Q-A and Q-B. Q-B amends the spec's 12-run projection if 15 is chosen.
- [ ] **Step 2:** Add the PROGRESS.md entry for this PR: done, next (the human's Colab run), blockers.
- [ ] **Step 3:** Run `uv run ruff check` and `uv run pytest -m "not slow"` locally, and with `--group ml` installed. Report the output as it is.
- [ ] **Step 4:** Commit, push, open the PR. The human runs the notebook.
- [ ] **Step 5: After the run:**
  - commit the results;
  - add a DECISIONS entry "Step 4a: spike result": the GPU, N, R and the Colab text, every config's status, the four decisions and L4 measured or unmeasured;
  - any reopen goes to the human before 4b;
  - update PROGRESS.

## Review Focus

1. **A configuration that OOMs even at 1 pair, or a mamba-ssm build that fails:** the other configurations still run, and the report says `failed` with the exact error. The budget marks `reopen_input` and doesn't crash. Pinned by `test_run_records_failure_with_exact_error` (Task 6) and `test_reopen_input_on_failed_config` (Task 7).
2. **N or R left at the placeholder or typed as 0:** nothing runs and nothing is written. Pinned by `test_notebook_nr_guard_before_any_run` (Task 8) and `test_report_refuses` (Task 7).
3. **A slow loader that the GPU timing hides:** t_upd takes the loader or end-to-end term, and the report names it. Pinned by `test_t_upd_takes_max_and_names_term` (Task 7).
4. **A disconnect and re-run on the same VM:** an existing `part-*.json` refuses (exit 2) rather than being overwritten. The human deletes it by hand. Pinned by `test_run_refuses_existing_part` (Task 6).
5. **A backbone whose map isn't 25×40 at 1280×800** (MambaVision padding, a ViT position-embedding mismatch): this is a failure with the shape, never a silent resize. Pinned by `test_wrong_input_size_is_failure_not_adapted` (Task 3).
