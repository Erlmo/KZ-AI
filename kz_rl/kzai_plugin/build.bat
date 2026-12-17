@echo off
rem Build kzai.dll (32-bit Metamod plugin) with MSVC. Usage: build.bat [install]
rem Install target: set CS_DIR=<your CS 1.6 folder> (default D:\Games\Counter-Strike 1.6)
if not defined CS_DIR set "CS_DIR=D:\Games\Counter-Strike 1.6"
call "%~dp0vcvars.bat" 32 || exit /b 1
set INC=..\third_party\metamod-r\example_plugin\include
set CFLAGS=/nologo /utf-8 /O2 /MT /EHsc /std:c++17 /D_CRT_SECURE_NO_WARNINGS /W3 /wd4996 /I%INC% /I%INC%\metamod /I%INC%\hlsdk\common /I%INC%\hlsdk\dlls /I%INC%\hlsdk\engine /I%INC%\hlsdk\pm_shared /I%INC%\hlsdk\public
cd /d "%~dp0"
if not exist build mkdir build
cl %CFLAGS% /Fobuild\ kzai.cpp /link /DLL /DEF:kzai.def /OUT:build\kzai.dll || exit /b 1
if "%1"=="install" (
  if not exist "%CS_DIR%\cstrike\addons\kzai" mkdir "%CS_DIR%\cstrike\addons\kzai"
  copy /y build\kzai.dll "%CS_DIR%\cstrike\addons\kzai\kzai.dll" >nul && echo installed
)
