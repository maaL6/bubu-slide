#!/bin/sh
# Build every figure in this folder to ../<name>.pdf
set -e
cd "$(dirname "$0")"
for f in ${@:-fig_*.tex}; do
  n=$(basename "$f" .tex)
  pdflatex -interaction=nonstopmode -halt-on-error "$n.tex" >/dev/null || { echo "FAIL $n"; tail -30 "$n.log"; exit 1; }
  mv "$n.pdf" "../$n.pdf"
  rm -f "$n.aux" "$n.log"
  echo "ok $n"
done
