#!/usr/bin/env bash
# Linux 编译：sim/libkzsim.so（需要 g++ 和 OpenMP）
set -e
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -fopenmp -shared -fPIC -Wall -Wno-unknown-pragmas -o sim/libkzsim.so sim/kzsim.cpp
echo "built sim/libkzsim.so"
