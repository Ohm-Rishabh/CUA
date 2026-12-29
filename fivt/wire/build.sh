#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ $(uname) == Darwin ]]; then clang++ -O3 -std=c++17 -mcpu=native -Wall -Wextra -fblocks -dynamiclib diff.cpp -o diff.dylib; else g++ -O3 -std=c++17 -fPIC -shared diff.cpp -o diff.dylib; fi
