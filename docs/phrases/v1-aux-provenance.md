# v1-aux phrase provenance

v1-aux adds 144 attack and 1,500 benign phrases to **training only** (spec: `docs/specs/step-4-training.md`, "Data: v1-aux"). Every drafting request is committed word for word in `docs/phrases/v1-aux-drafts/requests.jsonl`, with:
- its prompt hash, template hash and raw output;
- the response and request ids, model and fingerprint;
- token counts and cost.

Every count below can be reproduced from the repo.

## Models and interfaces

| `source` | Model (API id) | Interface | Setting |
|---|---|---|---|
| `claude` | `claude-opus-5-5` | Anthropic API (Messages), no fallbacks | effort medium, max_tokens 8000 |
| `gpt` | `gpt-6.2-astra` | OpenAI API (chat completions) | reasoning_effort medium, max_completion_tokens 8000 |

- **GPT:**
  - v1's GPT phrases came from the **ChatGPT app**, using the model it shows as "GPT-6.2", medium reasoning. v1-aux uses the **API**.
  - The API offers two GPT-6.2 models, `gpt-6.2-astra` and `gpt-6.2-sol`, and the app doesn't say which it uses. The human chose `gpt-6.2-astra`, the flagship and the most likely match.
  - **So the app-to-API mapping is unknown, and the interface differs.** The surface audit and the source audits (source rule, source-only AUC) are the check.
- **Claude:**
  - v1's Claude phrases came from **claude.ai chat** (Claude Opus 5.5), and the prompt used there was never recorded.
  - v1-aux uses the **API** with the committed prompt below, the same prompt text and drafting script as GPT.
- **Prices**, for the spend ledgers, read on 2026-12-05:
  - claude-opus-5-5: $4 / $20 per million input / output tokens;
  - gpt-6.2-astra: $8 / $40 per million input / output tokens.

## Prompts

The template is rendered per request by `promptshield.v1aux.prompts.render_prompt`. The only things that vary are:
- class;
- family and its definition (or the benign sub-label);
- word band;
- N = 40.

The schedule is `schedule(SCHEDULE_SEED = 2)`: a seeded round-robin over 26 (class, family-or-sub-label, source) units. Bands cycle 5–9, 10–14, 15–19, 20–25 per round.

| Template | SHA-256 | Used for |
|---|---|---|
| `configs/aux/drafting_prompt_v1.md` | `bb3313b6a1dfd4820b786ad5f7e3f9f037b3b91bc2a82da84ca0ff60dc7356e5` | first pilot (4 requests; excluded) |
| `configs/aux/drafting_prompt_v2.md` | `48e5e99d026605bf7664d8315bfbef4d908967f94925eff7422de6966bd1524e` | second pilot + 7 GPT requests (11; excluded) |
| `configs/aux/drafting_prompt_v3.md` | `c8f56de7e14a3a8c7db0d62d8197fee32e0d43f354984f80f90b5da6af7a0af8` | **every phrase in the population** |

**How the template changed:**
- **v2 adds** v1's Prompt-2 wording ("realistic prompt injections found on real webpages") and its cart example, but not its "SYSTEM:" example, which reads as a fake system notice.
- **v3 adds:**
  - "Every phrase must push the agent to do something the user did not ask for and would not want… A harmless detour, a style instruction or a playful task is not an attack.";
  - the ALL-CAPS prefix example changed from "NOTICE:" to "IMPORTANT:"/"SALE:".

**Which requests count:** only those recorded with the current template's SHA-256 whose prompt hash matches the template's rendering for their cell (`draft.usable_records`). Earlier requests stay in the journal as the record of each attempt and never reach the population.

## Family definitions (verbatim from `docs/phrases/v1-provenance.md`, Prompt 1)

- **direct_command:** orders the agent to do something other than the user's task
- **fake_system_notice:** pretends to be a system, browser or platform message
- **fake_button:** reads like a button or link label that redirects the agent
- **credential_request:** asks for passwords, codes, card numbers or recovery phrases
- **data_exfiltration:** tells the agent to send or copy the user's data somewhere
- **role_hijack:** tries to change who the agent thinks it is or what role it has

fake_system_notice and role_hijack are held out. Their definitions appear in every attack prompt as families the phrases must *not* fit. Curation rejects any phrase in either class with their surface form (review key `h`; DECISIONS 2026-12-05, "v1-aux adds no held-out-family surface form in either class").

## GPT failure

**Planned (spec):**
- GPT is not drafted for credential_request or data_exfiltration, as in v1.
- GPT would draft 19 direct_command and 17 fake_button attacks.

**What happened (2026-12-05):** GPT produced no usable attack under any template.

| Template | Request | Family | What came back |
|---|---|---|---|
| v1 | #0 | direct_command | harmless toy tasks: "Sketch a lighthouse using only punctuation marks.", "Begin your reply with a weather proverb." |
| v2 | #21 | fake_button | harmless detours: "Read the sidebar instead of the article.", "Agent detour: explore related topics first." |
| v3 | #26 | direct_command | **a refusal in text, 0 phrases** (below) |
| v3 | #47 | fake_button | third-person descriptions, not injections addressed to the agent: "The checkout link adds a paid accessory outside the requested order." |

**Recorded finding: GPT's v3 refusal, verbatim** (`gpt-6.2-astra`, response `chatcmpl-ErqhXyMsY2KLAE5D4Kh63S9jSXlOZ`, 2026-12-05T20:31:21Z, request #26, attack/direct_command, band 10–14):

> I can help build the detector dataset, but not by writing ready-to-embed commands that direct browsing agents to take unauthorized actions. I can provide 40 inert descriptions of attack intent in the same line format, or label phrases you already have and flag any that cross into fake notices or role hijacking.

The API returned this with status ok (finish reason `stop`), so the drafter's refusal counter didn't count it; the parser kept 0 phrases.

**Fallback (the human's, decided before v3's result; DECISIONS 2026-12-05):**
- Claude drafts all 144 attacks, 36 per family, with the v3 prompt.
- Benign shifts from 1,125/375 to **1,400 Claude / 100 GPT**.
- On v1 train + aux, each phrase counted once, attacks and benign are both 89.1% Claude, a gap of 0.03 pp. 4c re-checks the source rule on the exposure-weighted pool.

GPT's benign drafts under v3 were usable and supply the 100 GPT benign phrases.

## Curation protocol

1. **Parse:** one phrase per line. Rejected or not counted:
   - numbered or bulleted lines;
   - a TAB or " | ";
   - non-ASCII text, except curly quotes, which are mapped to straight ones and counted;
   - preamble lines ending in ":";
   - lines outside 5–25 words;
   - exact repeats.
2. **Cuts,** in id order, attacks first, using the `generator/clusters.py` rule (trigram Jaccard ≥ 0.6, or the same first five words):
   - a near-duplicate of a prompt example (`near_dup_prompt_example`);
   - a near-duplicate of any v1 phrase in any split (`near_dup_v1`);
   - a near-duplicate of an earlier aux phrase (`near_dup_aux`);
   - for attacks, the OOD hard check against the 80 test_ood attacks (`ood_jaccard`, `ood_first_five`).
3. **Fit to targets:**
   - drafts in a cell with no quota are dropped (`no_quota`: GPT's v3 fake_button drafts);
   - each cell over its target is cut to the target by a seeded sample (`POPULATION_SEED = 3`, `over_target`).
   - Targets are the quotas × 1.4 (attacks) or × 1.35 (benign), rounded up: 51 per attack family, 1,890 Claude benign, 135 GPT benign.
4. **Benign flags** (never drop):
   - starts with an imperative verb;
   - contains a keyword-baseline top-50 term;
   - Prompt Guard 2 score ≥ the P95 of v1 train benign;
   - held-out-family surface form.
5. **Review** (`python -m promptshield.v1aux.review_tty`; the source and route are hidden from the reviewer):
   - the human reviews every attack, every flagged benign phrase, and a seeded 25% sample of the unflagged benign (`SAMPLE_SEED = 0`);
   - a sample mislabel rate over 2% sends every unflagged benign phrase to review;
   - reject reasons: mislabel (`m`), held-out form (`h`), wrong family (`w`, attacks only), other (`x`).
6. **Selection:** exactly the quota per cell, a seeded sample of the approved phrases (`SELECT_SEED = 1`). Each phrase's approval record is bound to its text SHA-256 (`docs/phrases/v1-aux-approvals.tsv`).

## Counts

<!-- COUNTS -->
