@echo off
setlocal EnableDelayedExpansion

title Jelibox Installer
cd /d "%~dp0"

:: =========================================================
:: ADMINISTRATOR RIGHTS
:: This installer does NOT run as administrator. Python, PyTorch and everything else live inside this
:: folder. The one step that needs administrator permission is installing the Microsoft Visual C++
:: runtime (PyTorch needs it), and only when it is missing: then just that installer is started
:: elevated and Windows shows its permission prompt.
:: =========================================================
set "VCREDIST=%~dp0VC_redist\VC_redist.x64.exe"
set "VENV_PY=%~dp0venv\Scripts\python.exe"

set FAILED=0
set TORCH_STATUS=SUCCESS
set CLIP_STATUS=SUCCESS
set WEB_STATUS=SUCCESS
set WEB_WAS_RUNNING=0
set WEB_RESTARTED=0
set WEB_CHOICE=yes
set GPU_TYPE=CPU
set ARCH=x64

:: The one-line installer (install.ps1) drops this marker so nobody has to answer Y/N.
set ASSUME_YES=0
if /i "%~1"=="/yes" set ASSUME_YES=1
if exist "%~dp0.install-yes" (
    set ASSUME_YES=1
    del "%~dp0.install-yes" >nul 2>&1
)

cls
echo ==========================================
echo   Welcome to Jelibox, Local annotation tool
echo         Thanks for choosing us
echo ==========================================
echo System is preparing your environment...
echo ==========================================

if "%ASSUME_YES%"=="1" goto CONFIRMED
choice /c YN /m "Continue installation?"
if errorlevel 2 (
    echo.
    echo Installation cancelled.
    timeout /t 2 >nul
    exit
)
:CONFIRMED

:: =========================================================
:: 0. INTERNET CHECK
:: =========================================================
echo.
echo [0/6] Checking internet connection...
ping google.com -n 1 -w 3000 >nul
if errorlevel 1 (
    ping 1.1.1.1 -n 1 -w 3000 >nul
    if errorlevel 1 (
        echo [ERROR] No internet connection detected.
        set FAILED=1
        goto END
    )
)
echo [OK] Internet connection detected.

:: =========================================================
:: 1. SYSTEM SCAN
:: =========================================================
echo.
echo [1/6] Scanning system...

echo %PROCESSOR_ARCHITECTURE% | findstr /i "ARM" >nul
if %ERRORLEVEL% equ 0 (
    set ARCH=ARM
    echo [!] Windows ARM detected.
)

where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    nvidia-smi -L >nul 2>&1
    if not errorlevel 1 (
        set GPU_TYPE=NVIDIA
        echo [OK] NVIDIA GPU detected through nvidia-smi.
        nvidia-smi --query-gpu=name --format=csv,noheader,nounits 2>nul
    ) else (
        echo [!] nvidia-smi is installed but no usable NVIDIA GPU was reported.
    )
) else (
    :: Fallback for systems where the NVIDIA utility is unavailable or not on PATH.
    powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; $gpu = Get-CimInstance Win32_VideoController; if($gpu.Name -match 'NVIDIA|RTX|GTX|TESLA'){ exit 0 } else { exit 1 }"
    if not errorlevel 1 (
        set GPU_TYPE=NVIDIA
        echo [OK] NVIDIA GPU detected through Windows device information.
    ) else (
        echo [!] NVIDIA GPU not detected.
    )
)

:: =========================================================
:: 1a. DISCRETE NVIDIA GPU OR NOT?
:: Decides which PyTorch is downloaded: the CUDA build or the much smaller CPU build. install.ps1 asks this
:: question itself and passes the answer in JELIBOX_GPU (nvidia or cpu); started on its own, this asks it.
:: The detection above is only the suggestion. Windows on ARM has no CUDA PyTorch, so nothing is asked there.
:: =========================================================
if "%ARCH%"=="ARM" (
    set GPU_TYPE=CPU
    goto GPU_DONE
)
if defined JELIBOX_GPU goto GPU_PRESET
echo.
if "%GPU_TYPE%"=="NVIDIA" (
    echo [*] Detected: an NVIDIA GPU.
) else (
    echo [*] Detected: no NVIDIA GPU.
)
echo     Yes = the CUDA build of PyTorch, about 2.5 GB, needs the NVIDIA driver.
echo     No  = the much smaller CPU build. AMD and Intel graphics cannot use CUDA, answer No for them.
choice /c YN /m "Does this computer have a discrete NVIDIA graphics card"
if errorlevel 2 (
    set GPU_TYPE=CPU
) else (
    set GPU_TYPE=NVIDIA
)
goto GPU_DONE

:GPU_PRESET
if /i "%JELIBOX_GPU%"=="nvidia" (
    set GPU_TYPE=NVIDIA
) else if /i "%JELIBOX_GPU%"=="cpu" (
    set GPU_TYPE=CPU
) else (
    echo [ERROR] JELIBOX_GPU must be nvidia or cpu, not "%JELIBOX_GPU%".
    set FAILED=1
    goto END
)

:GPU_DONE
if "%GPU_TYPE%"=="NVIDIA" (
    echo [OK] PyTorch build: NVIDIA GPU ^(CUDA^).
    where nvidia-smi >nul 2>&1
    if errorlevel 1 echo [WARNING] nvidia-smi was not found. PyTorch needs the NVIDIA driver to use the GPU: https://www.nvidia.com/drivers
) else (
    echo [OK] PyTorch build: CPU only.
)

:: =========================================================
:: 1a2. START THE WEB SERVER WHEN YOU SIGN IN?
:: Jelibox is a web server you open in a browser (also from another computer on your network). install.ps1 asks this
:: itself and passes the answer in JELIBOX_WEB (yes or no); started on its own, this asks it.
:: Yes = the server is started for you every time you sign in to Windows (a shortcut in your Startup folder, no
:: administrator rights). No = no Startup shortcut (one of an earlier install in this folder is stopped and removed);
:: the Jelibox shortcut on your Desktop starts the server when you open it. The web packages are installed either way.
:: =========================================================
if defined JELIBOX_WEB goto WEB_PRESET
echo.
echo     Yes = the web server starts by itself when you sign in to Windows ^(a shortcut in your Startup folder^).
echo     No  = it starts only when you open Jelibox from its Desktop shortcut.
choice /c YN /m "Start the web server when you sign in"
if errorlevel 2 (
    set WEB_CHOICE=no
) else (
    set WEB_CHOICE=yes
)
goto WEB_DONE

:WEB_PRESET
if /i "%JELIBOX_WEB%"=="yes" (
    set WEB_CHOICE=yes
) else if /i "%JELIBOX_WEB%"=="no" (
    set WEB_CHOICE=no
) else (
    echo [ERROR] JELIBOX_WEB must be yes or no, not "%JELIBOX_WEB%".
    set FAILED=1
    goto END
)

:WEB_DONE
if "%WEB_CHOICE%"=="yes" (
    echo [OK] Installing Jelibox: the web server starts when you sign in.
) else (
    echo [OK] Installing Jelibox: the web server starts when you open Jelibox.
)
:: An update must not run under the old server: stop it before any package is replaced. A server that was running
:: (install.ps1 may have stopped it already and says so in JELIBOX_WEB_WAS_RUNNING) is started again at the end, and
:: also at :FINISH when this installer stops half way, so an update never leaves the web version switched off.
if "%JELIBOX_WEB_WAS_RUNNING%"=="1" set WEB_WAS_RUNNING=1
if exist "%~dp0tools\web_service.ps1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\web_service.ps1" -Action status -Root "%~dp0." >nul 2>&1
    if not errorlevel 1 set WEB_WAS_RUNNING=1
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\web_service.ps1" -Action stop -Root "%~dp0." >nul 2>&1
)

:: =========================================================
:: 1b. VISUAL C++ RUNTIME (required by PyTorch)
:: =========================================================
if "%ARCH%"=="x64" (
    reg query "HKLM\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64" /v Installed 2>nul | find "0x1" >nul
    if errorlevel 1 (
        if exist "%VCREDIST%" (
            echo [*] The Microsoft Visual C++ runtime ^(needed by PyTorch^) is missing.
            echo [*] Installing it needs administrator permission - Windows will ask you to approve it.
            call :INSTALL_VCREDIST
            if errorlevel 1 (
                set FAILED=1
                goto END
            )
        ) else (
            echo [WARNING] The Visual C++ runtime is missing and VC_redist\VC_redist.x64.exe was not found.
        )
    ) else (
        echo [OK] Visual C++ runtime already installed.
    )
)

:: =========================================================
:: 2. PYTHON
:: Jelibox gets its own Python 3.12, downloaded by uv into this folder. It is never installed system-wide,
:: never added to PATH and never registered with Windows, so the Python you already have is left alone.
:: uv itself is installed (official installer) only if it is not there yet. No administrator rights needed.
:: =========================================================
echo.
echo [2/6] Preparing Jelibox's private Python 3.12...

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\setup_python.ps1" -Root "%~dp0."
if errorlevel 1 (
    echo [ERROR] Could not set up Jelibox's private Python. Check your internet connection and try again.
    set FAILED=1
    goto END
)

:: =========================================================
:: 3. VIRTUAL ENVIRONMENT
:: The environment is never "activated": every command below calls its python.exe directly, so nothing
:: here can change which Python the rest of your system finds on PATH.
:: =========================================================
echo.
echo [3/6] Checking virtual environment...

if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment is corrupted.
    set FAILED=1
    goto END
)
echo [OK] Virtual environment ready.

:: =========================================================
:: 4. UPDATE PIP
:: =========================================================
echo.
echo [4/6] Updating package manager...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --retries 5 --timeout 30
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to update pip.
    set FAILED=1
    goto END
)

:: =========================================================
:: [5/6] INSTALL PYTORCH
:: =========================================================
echo.
echo [5/6] Installing AI engine...

if "%ARCH%"=="ARM" goto TORCH_ARM
if "%GPU_TYPE%"=="NVIDIA" goto TORCH_NVIDIA

:: Default CPU fallback
echo [*] Installing PyTorch (CPU version)...
"%VENV_PY%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --retries 5 --timeout 60
goto CHECK_TORCH

:TORCH_NVIDIA
echo [*] Installing PyTorch with CUDA 12.1 support...
"%VENV_PY%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --retries 5 --timeout 60
goto CHECK_TORCH

:TORCH_ARM
echo [!] ARM detected.
echo [!] PyTorch installation skipped.
set TORCH_STATUS=SKIPPED_ARM
goto TORCH_DONE

:CHECK_TORCH
if errorlevel 1 (
    echo [WARNING] PyTorch installation failed.
    set TORCH_STATUS=FAILED
)

:TORCH_DONE

:: =========================================================
:: 6. INSTALL DEPENDENCIES
:: =========================================================
echo.
:: requirements.txt holds everything for all three modes (YOLO-World, LocateAnything, custom head models),
:: including the version limits that keep them compatible: ultralytics>=8.4.68, transformers==4.57.6.
echo [6/6] Installing Jelibox dependencies...
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt" --retries 5 --timeout 30

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Dependency installation failed.
    set FAILED=1
    goto END
)
echo [OK] Dependencies installed successfully.

:: The web server and its uploads (Jelibox is the web version, so this is not optional).
echo [*] Installing the web server's packages...
"%VENV_PY%" -m pip install -r "%~dp0requirements-web.txt" --retries 5 --timeout 30
if errorlevel 1 (
    echo [ERROR] The web server's packages could not be installed. Check your internet connection and try again.
    set FAILED=1
    goto END
)
echo [OK] Web packages installed.

:: CLIP powers the YOLO-World Label Assistant. Installed from a zip archive so
:: git is not required. Non-fatal: without it only YOLO-World is unavailable.
echo [*] Installing CLIP (required by YOLO-World)...
"%VENV_PY%" -m pip install ftfy regex tqdm https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip --retries 5 --timeout 60
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] CLIP installation failed. YOLO-World Label Assistant will be unavailable.
    set CLIP_STATUS=FAILED
) else (
    echo [OK] CLIP installed successfully.
)

:: =========================================================
:: CREATE SHORTCUTS
:: =========================================================
echo.
echo [*] Creating Jelibox shortcuts...

set "PS_SCRIPT=%TEMP%\jelibox_shortcut.ps1"

> "%PS_SCRIPT%" echo $rootPath = Split-Path -Parent "%~f0"
>> "%PS_SCRIPT%" echo $desktop = [Environment]::GetFolderPath('Desktop')
>> "%PS_SCRIPT%" echo $pythonExe = Join-Path $rootPath 'venv\Scripts\pythonw.exe'
>> "%PS_SCRIPT%" echo $scriptPath = Join-Path $rootPath 'utils\open_web.py'
>> "%PS_SCRIPT%" echo $iconPath = Join-Path $rootPath 'assets\jelibox.ico'
>> "%PS_SCRIPT%" echo $rootShortcut = Join-Path $rootPath 'Jelibox Launcher.lnk'
>> "%PS_SCRIPT%" echo $desktopShortcut = Join-Path $desktop 'Jelibox.lnk'
>> "%PS_SCRIPT%" echo $ws = New-Object -ComObject WScript.Shell

>> "%PS_SCRIPT%" echo $sc1 = $ws.CreateShortcut($rootShortcut)
>> "%PS_SCRIPT%" echo $sc1.TargetPath = $pythonExe
>> "%PS_SCRIPT%" echo $sc1.Arguments = '"' + $scriptPath + '"'
>> "%PS_SCRIPT%" echo $sc1.WorkingDirectory = $rootPath
>> "%PS_SCRIPT%" echo $sc1.Description = 'Annotate datasets with Jelibox (opens in your browser)'
>> "%PS_SCRIPT%" echo if (Test-Path $iconPath^) { $sc1.IconLocation = $iconPath }
>> "%PS_SCRIPT%" echo $sc1.Save(^)

>> "%PS_SCRIPT%" echo $sc2 = $ws.CreateShortcut($desktopShortcut)
>> "%PS_SCRIPT%" echo $sc2.TargetPath = $rootShortcut
>> "%PS_SCRIPT%" echo $sc2.Description = 'Annotate datasets with Jelibox (opens in your browser)'
>> "%PS_SCRIPT%" echo if (Test-Path $iconPath^) { $sc2.IconLocation = $iconPath }
>> "%PS_SCRIPT%" echo $sc2.Save(^)

>> "%PS_SCRIPT%" echo Write-Host "[OK] Root launcher created:"
>> "%PS_SCRIPT%" echo Write-Host $rootShortcut
>> "%PS_SCRIPT%" echo Write-Host "[OK] Desktop shortcut created:"
>> "%PS_SCRIPT%" echo Write-Host $desktopShortcut

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%"

del "%PS_SCRIPT%" >nul 2>&1

:: =========================================================
:: WEB SERVER AT SIGN IN
:: tools\web_service.ps1 puts a shortcut in your Startup folder (no administrator rights) and starts the server
:: now; "no" removes it again. A server that does not start is a warning, not a failed install.
:: =========================================================
if "%FAILED%"=="1" goto WEB_SKIP
echo.
if "%WEB_CHOICE%"=="no" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\web_service.ps1" -Action remove -Root "%~dp0."
    set WEB_RESTARTED=1
) else if not "%WEB_STATUS%"=="FAILED" (
    echo [*] Starting the Jelibox web server and adding it to Windows Startup...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\web_service.ps1" -Action install -Root "%~dp0."
    if errorlevel 1 set WEB_STATUS=NOTSTARTED
    set WEB_RESTARTED=1
)
:WEB_SKIP

:: =========================================================
:: SUCCESS
:: =========================================================
echo.
echo =========================================================
if %FAILED% equ 1 (
    echo                    INSTALLATION FAILED
) else (
    echo                     JELIBOX IS READY
)
echo =========================================================

:: Tells the one-line installer (install.ps1) that this install finished, so it can
:: say "already up to date" next time instead of repeating the whole setup.
if %FAILED% neq 1 echo done> "%~dp0.jelibox-ready"
if %FAILED% neq 1 echo %WEB_CHOICE%> "%~dp0.jelibox-web"

if "%TORCH_STATUS%"=="SKIPPED_ARM" (
    echo [NOTICE] ARM platform detected.
    echo [NOTICE] AI acceleration disabled.
)

if "%GPU_TYPE%"=="CPU" (
    echo [NOTICE] Running in CPU mode.
)

if "%TORCH_STATUS%"=="FAILED" (
    echo [WARNING] PyTorch installation failed.
)

if "%WEB_STATUS%"=="NOTSTARTED" (
    echo [WARNING] The web server did not start - see temp\server.log. Try again with: tools\web_service.ps1 -Action start
)

if "%CLIP_STATUS%"=="FAILED" (
    echo [WARNING] CLIP installation failed - YOLO-World Label Assistant is unavailable.
    echo [WARNING] Retry with: venv\Scripts\python -m pip install ftfy regex tqdm https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip
)

echo.
echo Open Jelibox from the Desktop shortcut ^(Jelibox.lnk^); it opens in your browser,
echo or go to http://localhost:8420 ^(sign in as admin / admin; you are asked for a new password^).
echo.
echo Thank you for using Jelibox.
echo =========================================================
goto FINISH

:: =========================================================
:: ERROR HANDLER
:: =========================================================
:END
echo.
echo =========================================================
echo                    INSTALLATION FAILED
echo =========================================================
echo Please check your internet connection or permissions.
echo =========================================================

:FINISH
:: The server that was running is started again when the update did not get as far as starting it itself.
if "%WEB_WAS_RUNNING%"=="1" if not "%WEB_CHOICE%"=="no" if not "%WEB_RESTARTED%"=="1" (
    echo.
    echo [*] The update did not finish - starting the web server again.
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\web_service.ps1" -Action start -Root "%~dp0." >nul 2>&1
)
echo.
pause
exit

:: =========================================================
:: INSTALL_VCREDIST - run only the Visual C++ runtime installer elevated (Windows shows its permission
:: prompt) and wait for it. The rest of this installer keeps running as the normal user.
:: Returns 0 on success, 1 when it failed or permission was refused.
:: 1638 = a newer runtime is already installed, 3010 = installed, a restart is recommended.
:: =========================================================
:INSTALL_VCREDIST
powershell -NoProfile -Command "try { $p = Start-Process -FilePath $env:VCREDIST -ArgumentList '/install','/quiet','/norestart' -Verb RunAs -Wait -PassThru; exit $p.ExitCode } catch { exit 1223 }"
set "VC_RC=!ERRORLEVEL!"
if "!VC_RC!"=="0" exit /b 0
if "!VC_RC!"=="1638" exit /b 0
if "!VC_RC!"=="3010" (
    echo [NOTICE] The Visual C++ runtime was installed. Restart Windows if Jelibox reports a missing DLL.
    exit /b 0
)
if "!VC_RC!"=="1223" (
    echo [ERROR] Administrator permission was not granted, so the Visual C++ runtime was not installed.
) else (
    echo [ERROR] The Visual C++ runtime installer failed ^(code !VC_RC!^).
)
exit /b 1
