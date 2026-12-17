# Build the C++ simulator into sim/kzsim.dll (needs MinGW-w64 g++); OpenMP runs envs in parallel
$src = Join-Path $PSScriptRoot "sim\kzsim.cpp"
$out = Join-Path $PSScriptRoot "sim\kzsim.dll"
& g++ -O2 -std=c++17 -fopenmp -shared -static -Wall -Wno-unknown-pragmas -o $out $src 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Output "built $out"
