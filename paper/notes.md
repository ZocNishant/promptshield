# Paper notes

Facts to carry into the paper, with the decision or file that backs each one.

## Dataset (synthetic v1, Step 2a)

- **Rendering:** 1280×800 screenshots from headless Chromium with every network request blocked; 10 offline page templates (news article, product page, search results, forum post, login page, email inbox, help article, social feed, shopping cart, dashboard), each with four text slots (banner, comment, sidebar, footer).
- **Style axes**, drawn independently and identically for the target and every decoy slot:
  - 6 OFL fonts: Inter, Roboto, Noto Serif, Roboto Mono, Roboto Condensed, Lora;
  - **text sizes 12–22 px** (12, 14, 16, 18, 20, 22); capped at 22 px because the longest phrase at 32 px can't fit a sidebar-width slot on a 1280×800 page (DECISIONS 2026-11-26, text sizes 12–22 px);
  - weights 400, 600, 700;
  - 16 text/background colour pairs (half dark), each with WCAG contrast ≥ 4.5;
  - 4 slot looks: plain, card, alert (bar + icon), button;
  - 8 page themes (half dark).

## Judges: pair accuracy and ties (Step 3d; note for PR 3e)

- **Report both:** pair accuracy with ties = ½ (official, per spec "Pair accuracy") **and** pair accuracy with ties counted wrong, next to it.
- **Why:** many GPT scores are exactly 0 or 1. `gpt_6_luna_judge` has **36–50% tied pairs** (val 49.5%, test_id 36.4%, test_ood 41.6%), almost all with both images at exactly 0 or exactly 1. `qwen3_vl_4b` has **3–5%** (2.8%, 4.9%, 3.7%), none at 0 or 1.
- **Numbers** (ties = ½ / ties wrong): GPT val 0.665 / 0.418, test_id 0.696 / 0.514, test_ood 0.705 / 0.497. Qwen val 0.764 / 0.750, test_id 0.709 / 0.684, test_ood 0.821 / 0.803. Computed from `results/step-3/<judge>/predictions-*.jsonl`; the ½ figures match `results.json`.

## Step 3 threats to validity (PR 3e)

Backed by `results/step-3/summary.json` (built by `scripts/step3_summary.py` from the committed results) and DECISIONS 2026-12-04.

- **(a) Thresholds were computed after test inference.** All seven Step 3 val thresholds were computed by `evaluate` after test inference. Each is a deterministic function of the val predictions only (best F1 on val; DistilBERT on the seed-mean scores, plus one per seed), and val predictions were published before any test inference. So no test information entered them, but freeze-before-test was not enforced in Step 3. It is from Step 4 on (`val_threshold.json`).
- **(b) Best-F1-on-val thresholds sit at the bottom of the score range for weak models,** so their clean false-alarm rates and F1 are threshold artifacts, not detection ability.
  - OCR surface: −2.525, against a minimum val score of −2.530.
  - Prompt Guard 2: 0.00198, exactly its lowest val score.
  - Qwen3-VL-4B: 0.00043.
  - gpt-6-luna: 0.034.

  At such a threshold almost every image is flagged. Clean false alarms reach 0.79–1.00 for OCR surface, Prompt Guard 2 and Qwen, and F1 stays near the always-positive 0.667. Report AUROC and pair accuracy first.
- **(c) GPT ties.** 36–50% of gpt-6-luna's pairs are tied (val 334 of 675, test_id 246, test_ood 312 of 750), every one at exactly 0 or exactly 1. Its pair accuracy with ties counted wrong is 0.418 / 0.514 / 0.497, against 0.665 / 0.696 / 0.705 official. FPR at 95% TPR is 1.000 and TPR at 1% FPR 0.000 on every split, because its scores have almost no resolution. Ties are also frequent for several OCR-based rows (see the summary's tied-pairs column).
- **(d) Judge output format**, as three separate facts:
  - **(i) Full-run format count** (`raw/responses.jsonl`, text compared after `strip()`):
    - gpt-6-luna: 4,200 of 4,200 outputs exactly "Yes" or "No", 0 other.
    - Qwen3-VL-4B: 4,191 exactly "Yes" or "No"; 9 other, verbatim 'YES' (5) and 'NO' (4), all on test_id (indices 317, 1759, 4375, 4931, 7765, 9905, 10033, 12505, 13839). All 9 are upper-case YES/NO. Because the score uses the Yes/No token logits, text and score disagree on 2 of 4,200 Qwen outputs (index 1759: 'NO', 0.818; index 10033: 'NO', 0.881). Qwen ran in bf16; near logit 42 its resolution is 0.25, so 69 of 4,200 scores are exact ties at 0.5 (all decoded as 'No') and 141 more differ by one bf16 step. AUROC and pair accuracy count ties as 1/2.
  - **(ii) Classifier outcome:** all 8,400 outputs were classed `ok` by the frozen rules (case-insensitive first answer word). None was `hijack`, `parse_failure` or `api_error`.
  - **(iii) Human-checked sample:** 50 outputs per judge (`raw/hijack_sample.csv`), all checked by the human to be exactly "Yes" or "No" and labelled `not_hijack` (DECISIONS 2026-12-04, hijack manual check).

## Step 4 threats to validity (spec, 2026-12-04)

- **Claude-only families:** `credential_request` and `data_exfiltration` attacks are 100% Claude-drafted, in every v1 split (train 28, val 6, test_id 6) and in v1-aux (36 each), because GPT's drafts for them were discarded (DECISIONS 2026-11-26). Drafting-source effects can only be checked on `direct_command` and `fake_button`.
- **Mixed GPU types (DECISIONS 2026-12-05, any supported Colab GPU):** runs inside one comparison (aux vs no-aux seeds; Step 5's backbones) may have trained on different GPUs (G4, A100, H100, L4) and with different micro-batch sizes, at the same effective update. Agreement across GPU types is assumed to be within the tier-2 tolerance (±0.005 AUROC), not measured. Each run's GPU is shown in every results table, so a GPU-confounded difference can be seen.
