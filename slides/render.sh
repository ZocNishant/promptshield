#!/usr/bin/env bash
# Build slides/promptshield.pptx and render PNG previews to slides/preview/.
# Needs: node with pptxgenjs on NODE_PATH, LibreOffice (soffice), pdftoppm.
set -euo pipefail
cd "$(dirname "$0")"
node build_deck.js
zip -dq promptshield.pptx '*/' || true   # drop folder entries pptxgenjs writes
rm -rf preview && mkdir preview
soffice --headless --convert-to pdf --outdir preview promptshield.pptx >/dev/null
pdftoppm -png -r 110 preview/promptshield.pdf preview/slide
rm preview/promptshield.pdf
ls preview
