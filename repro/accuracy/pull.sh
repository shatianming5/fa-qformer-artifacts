#!/bin/bash
# usage: pull.sh <base url> <sha256 list "hash  name"> <dir> ; fetches every listed file (P at a time, default 4), then checks them
set -o pipefail
U=$1; L=$(realpath $2); cd $3
awk '{print $2}' $L | xargs -P${P:-4} -I{} sh -c 'mkdir -p "$(dirname -- "{}")"; curl -sS --retry 10 --retry-all-errors -o "./{}" '"$U"'/{} || echo FAIL {}'
sha256sum -c $L > check.log 2>&1 && echo PULL_OK || echo PULL_BAD
