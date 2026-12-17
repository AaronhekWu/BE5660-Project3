@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

set "PAPER_AUTOMATED="
if /i "%~1"=="--no-open" set "PAPER_AUTOMATED=1"
set "PAPER_COMPILER="
if exist "tectonic.exe" set "PAPER_COMPILER=%CD%\tectonic.exe"
if not defined PAPER_COMPILER if exist "..\Proj1\_qa\tectonic.exe" set "PAPER_COMPILER=%CD%\..\Proj1\_qa\tectonic.exe"
if not defined PAPER_COMPILER for %%T in (tectonic.exe) do set "PAPER_COMPILER=%%~$PATH:T"
if not defined PAPER_COMPILER (
    echo Could not find Tectonic. Put tectonic.exe next to this script or add it to PATH.
    goto failed
)
if not exist "main.tex" (
    echo Could not find main.tex next to this script.
    goto failed
)
if not exist "build\" mkdir "build"
if not exist "build\" goto failed

echo Compiling main.tex ...
"%PAPER_COMPILER%" --keep-logs --outdir "build" "main.tex" > "build\export.log" 2>&1
if errorlevel 1 (
    type "build\export.log"
    echo Compilation failed. See build\export.log for details.
    goto failed
)
move /y "build\main.pdf" "Project3_Paper_Revised.pdf" >nul
if errorlevel 1 (
    echo Could not replace Project3_Paper_Revised.pdf. Close the PDF reader and try again.
    echo The compiled copy is in build\main.pdf.
    goto failed
)
echo Updated Project3_Paper_Revised.pdf.
if not defined PAPER_AUTOMATED start "" "%CD%\Project3_Paper_Revised.pdf"
popd
exit /b 0

:failed
if not defined PAPER_AUTOMATED pause
popd
exit /b 1
