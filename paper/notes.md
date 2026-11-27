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
