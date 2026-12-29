#!/bin/sh
# Puts the project page together: sh site/build.sh <output folder>
# The figures and the report are copied from their places in the repository. The map data are made by site/build_data.py
# and site/build_soundings.py; the chart numbers are read from results/ here.
set -e
cd "$(dirname "$0")/.."
out="${1:-_site}"
mkdir -p "$out/images" "$out/data"
cp site/index.html site/style.css site/maps.js site/figures.js "$out/"
cp site/data/map.js site/data/compare.js site/data/soundings.js "$out/data/"
"${PYTHON:-python3}" site/build_figures.py "$out"
cp demo/index.html "$out/demo.html"
cp report/seafloorfromspace_final.pdf "$out/report.pdf"
cp figures/readme_3d.png "$out/images/margin_3d.png"
for n in 1 4; do cp "figures/readme_fig$n.png" "$out/images/fig$n.png"; done
touch "$out/.nojekyll"
