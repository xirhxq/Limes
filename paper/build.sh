#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PATH="/Library/TeX/texbin:$PATH"

if ! command -v latexmk >/dev/null 2>&1; then
  echo "error: latexmk not found on PATH" >&2
  exit 1
fi

latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

echo "=== Audit: warnings / undefined refs / citations ==="
grep -E "Overfull|LaTeX Warning: Reference|LaTeX Warning: Citation|Undefined control sequence|Error" main.log || echo "Clean: no overfull/undefined/error warnings."

if command -v pdffonts >/dev/null 2>&1; then
  echo "=== Audit: fonts in main.pdf ==="
  pdffonts main.pdf | awk 'NR<=2 || $2=="Type" || $5=="no" || $3=="Type 3" {print}'
fi
