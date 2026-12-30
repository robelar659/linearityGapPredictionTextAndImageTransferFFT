@echo off
setlocal
cd /d "%~dp0"

set "VENV_PYW=%~dp0.venv\Scripts\pythonw.exe"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"

set "RUN_TESTS=0"
set "USE_CONSOLE=0"
for %%A in (%*) do (
    if /I "%%~A"=="--test" set "RUN_TESTS=1"
    if /I "%%~A"=="-t" set "RUN_TESTS=1"
    if /I "%%~A"=="--console" set "USE_CONSOLE=1"
    if /I "%%~A"=="--debug" set "USE_CONSOLE=1"
    if /I "%%~A"=="--help" set "USE_CONSOLE=1"
    if /I "%%~A"=="-h" set "USE_CONSOLE=1"
)

if "%RUN_TESTS%"=="1" (
    if exist "%VENV_PY%" (
        "%VENV_PY%" -m unittest discover -s tests -v
        set "EXIT_CODE=%ERRORLEVEL%"
        goto :check_exit
    )
    py -3 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        py -3 -m unittest discover -s tests -v
        set "EXIT_CODE=%ERRORLEVEL%"
        goto :check_exit
    )
    python -m unittest discover -s tests -v
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :check_exit
)

if "%USE_CONSOLE%"=="0" (
    if exist "%VENV_PYW%" (
        start "" "%VENV_PYW%" "%~dp0main.py" %*
        exit /b 0
    )
    where pyw.exe >nul 2>&1
    if not errorlevel 1 (
        py -3 -c "import tkinter" >nul 2>&1
        if not errorlevel 1 (
            start "" pyw.exe -3 "%~dp0main.py" %*
            exit /b 0
        )
    )
    where pythonw.exe >nul 2>&1
    if not errorlevel 1 (
        python -c "import sys, tkinter; sys.exit(0 if sys.version_info[0] == 3 else 1)" >nul 2>&1
        if not errorlevel 1 (
            start "" pythonw.exe "%~dp0main.py" %*
            exit /b 0
        )
    )
)

if exist "%VENV_PY%" (
    "%VENV_PY%" "%~dp0main.py" %*
    set "EXIT_CODE=%ERRORLEVEL%"
) else (
    py -3 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        py -3 "%~dp0main.py" %*
        set "EXIT_CODE=%ERRORLEVEL%"
    ) else (
        python "%~dp0main.py" %*
        set "EXIT_CODE=%ERRORLEVEL%"
    )
)

:check_exit
if not "%EXIT_CODE%"=="0" (
    echo.
    echo Failed to run FFT-Lineariseringslab v8 ^(exit code %EXIT_CODE%^).
    echo Make sure Python 3 with tkinter is installed and available on PATH.
    pause
)
exit /b %EXIT_CODE%
