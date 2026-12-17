@echo off
rem Find Visual Studio and run its vcvars script. Usage: call vcvars.bat 32   or   call vcvars.bat 64
rem Uses vswhere automatically; or set VS_DIR=<your VS install dir> (the folder that contains VC\Auxiliary\Build)
set "_BITS=%~1"
if "%_BITS%"=="" set "_BITS=64"
if defined VS_DIR goto :have
set "_VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%_VSWHERE%" goto :none
for /f "usebackq delims=" %%i in (`"%_VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_DIR=%%i"
if not defined VS_DIR goto :none
:have
call "%VS_DIR%\VC\Auxiliary\Build\vcvars%_BITS%.bat" >nul || exit /b 1
exit /b 0
:none
echo [vcvars] Visual Studio not found. Install VS 2022 with "Desktop development with C++", or set VS_DIR=your VS install dir
exit /b 1
