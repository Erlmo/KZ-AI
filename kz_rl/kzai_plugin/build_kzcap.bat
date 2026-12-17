@echo off
call "%~dp0vcvars.bat" 64 || exit /b 1
cd /d "%~dp0"
if not exist build mkdir build
cl /nologo /utf-8 /O2 /MT /EHsc /std:c++17 /DNOMINMAX- /Fobuild\ kzcap.cpp /Fe:build\kzcap.exe || exit /b 1
echo built build\kzcap.exe
