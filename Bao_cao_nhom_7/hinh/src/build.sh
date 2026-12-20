#!/bin/sh
# Biên dịch từng hình trong thư mục này thành ../<tên>.pdf
set -e
cd "$(dirname "$0")"
for f in ${@:-fig*.tex}; do
  n=$(basename "$f" .tex)
  pdflatex -interaction=nonstopmode -halt-on-error "$n.tex" >/dev/null || { echo "FAIL $n"; grep -A5 '^!' "$n.log" | head -20; exit 1; }
  mv "$n.pdf" "../$n.pdf"
  rm -f "$n.aux" "$n.log"
  echo "ok $n"
done
