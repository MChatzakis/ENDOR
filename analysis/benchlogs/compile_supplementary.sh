#!/usr/bin/env bash
# Compile supplementary_results.tex in this directory into
# docs/endor_supplementary.pdf, at the repository root.
# The notebook's last cell rewrites the .tex file and compiles it; run this to rebuild only the PDF.
set -euo pipefail
cd "$(dirname "$0")"

# The notebook generates this file; it is not kept in the repository.
if [[ ! -f supplementary_results.tex ]]; then
  echo "Run analysis/benchmark.ipynb to generate benchlogs/supplementary_results.tex first." >&2
  exit 2
fi

# pdflatex: the one on PATH, else this machine's TinyTeX, else the old server's.
if command -v pdflatex >/dev/null 2>&1; then
  PDFLATEX="$(command -v pdflatex)"
elif [ -x "$HOME/.TinyTeX/bin/x86_64-linux/pdflatex" ]; then
  PDFLATEX="$HOME/.TinyTeX/bin/x86_64-linux/pdflatex"
else
  PDFLATEX=/path/to/texlive/bin/pdflatex
fi

for _pass in 1 2; do
  "$PDFLATEX" -interaction=nonstopmode supplementary_results.tex
done

# Move the PDF to the supplementary material.
mkdir -p ../../docs
mv supplementary_results.pdf ../../docs/endor_supplementary.pdf
