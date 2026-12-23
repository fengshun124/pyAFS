#!/bin/sh
# Run from any directory. Read the Docs supplies an absolute output path.
set -eu
cd "$(dirname "$0")/.."
out=${1:-docs/_build/html}
export MPLBACKEND=Agg
python -m sphinx -E -W -b html -c docs -D language=en -d docs/_build/doctrees/en docs/en "$out"
python -m sphinx -E -W -b html -c docs -D language=zh_CN -D html_search_language=zh -d docs/_build/doctrees/zh docs/zh-cn "$out/zh-cn"
