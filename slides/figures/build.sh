#!/bin/zsh
# Build every figure: src/fig_*.tex -> fig_*.pdf (+ preview/*.png)
cd "$(dirname "$0")/src"
mkdir -p ../preview
for f in ${@:-fig_*.tex}; do
  n=${f:r}
  xelatex -interaction=nonstopmode -halt-on-error $n.tex >/dev/null 2>&1 || { echo "FAIL $n"; grep -m5 -A3 '^!' $n.log; continue; }
  mv $n.pdf ../$n.pdf
  pdftoppm -r 110 -png -singlefile ../$n.pdf ../preview/$n
  echo "ok $n"
done
rm -f *.aux(N) *.log(N)
