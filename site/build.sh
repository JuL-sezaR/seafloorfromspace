#!/bin/sh
# Puts the project page together: sh site/build.sh <output folder>
# The figures and the report are copied from their places in the repository. The map data are made by site/build_data.py.
set -e
cd "$(dirname "$0")/.."
out="${1:-_site}"
mkdir -p "$out/images" "$out/data"
cp site/index.html site/maps.js "$out/"
cp site/data/map.js site/data/compare.js "$out/data/"
cp demo/index.html "$out/demo.html"
cp report/seafloorfromspace_final.pdf "$out/report.pdf"
cp figures/readme_3d.png "$out/images/margin_3d.png"
for n in 1 2 4; do cp "figures/readme_fig$n.png" "$out/images/fig$n.png"; done
touch "$out/.nojekyll"
