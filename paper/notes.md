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
