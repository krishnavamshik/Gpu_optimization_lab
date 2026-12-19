@echo off
rem Build and run a CUDA file on the Windows GPU laptop.
rem   run.bat                      -> programs\main.cu
rem   run.bat programs\foo.cu      -> that file (relative to repo root, or absolute)
cd /d "%~dp0..\.."
set "SRC=%~1"
if "%SRC%"=="" set "SRC=programs\main.cu"

rem find Visual Studio / Build Tools and load the C++ compiler
set "VSCMD_START_DIR=%CD%"
pushd "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
for /f "usebackq delims=" %%i in (`vswhere.exe -latest -products * -property installationPath`) do set "VSDIR=%%i"
popd
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

if not exist out mkdir out
nvcc "%SRC%" -o out\app.exe && out\app.exe
