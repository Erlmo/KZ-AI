@echo off
rem Build kzai_launcher.exe (KZ AI launcher: pick map / start game + AI keyboard-mouse driver) with MSVC x64, then copy to kz_rl\
call "%~dp0vcvars.bat" 64 || exit /b 1
cd /d "%~dp0"
if not exist build mkdir build
cl /nologo /utf-8 /O2 /MT /EHsc /std:c++17 /W3 /D_CRT_SECURE_NO_WARNINGS /Fobuild\ kzai_launcher.cpp /Fe:build\kzai_launcher.exe /link /SUBSYSTEM:WINDOWS || exit /b 1
copy /y build\kzai_launcher.exe ..\kzai_launcher.exe >nul 2>nul
echo built build\kzai_launcher.exe
