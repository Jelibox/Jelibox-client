#!/bin/bash
set -Eeuo pipefail

# ==========================================
#    Jelibox Universal Installer
# ==========================================

echo "=========================================="
echo "  Welcome to Jelibox, Local annotation tool"
echo "        Thanks for choosing us"
echo "=========================================="
echo "System is preparing your environment..."
echo "=========================================="
sleep 1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_PATH="$SCRIPT_DIR"
PYTHON_VERSION_PREFIX="3.12"
VENV_DIR="$APP_PATH/jelibox"
VENV_PY="$VENV_DIR/bin/python"
WEB_STATUS="ok"

# ──────────────────────────────────────────
# START THE WEB SERVER AT BOOT?
# Jelibox is a web server you open in a browser (also from another computer on your network). install.sh asks this
# itself and passes the answer in JELIBOX_WEB (yes or no); started on its own, this asks it.
# yes = a systemd user service starts the server when the computer boots (no sudo for the service).
# no  = no service (one of an earlier install in this folder is stopped and removed); the Jelibox entry in the
#       Application Menu starts the server when you open it, or run:  python utils/server.py
# The web packages are installed either way.
# ──────────────────────────────────────────
WEB_CHOICE="${JELIBOX_WEB:-}"
WEB_CHOICE="$(printf '%s' "$WEB_CHOICE" | tr '[:upper:]' '[:lower:]')"
case "$WEB_CHOICE" in
    ""|yes|no) ;;
    *) echo "[ERROR] JELIBOX_WEB must be 'yes' or 'no', not '$WEB_CHOICE'."; exit 1 ;;
esac
if [ -z "$WEB_CHOICE" ]; then
    WEB_REPLY=""
    if [ -t 0 ]; then
        echo ""
        echo "    Yes = the web server starts by itself when this computer boots (a systemd user service)."
        echo "    No  = it starts only when you open Jelibox from the Application Menu."
        read -r -p "Start the web server when this computer boots? [Y/N, Enter = Y]: " WEB_REPLY || WEB_REPLY=""
    else
        echo "[*] No keyboard available - the web server will start at boot."
    fi
    case "$WEB_REPLY" in
        [Nn]|[Nn][Oo]) WEB_CHOICE="no" ;;
        *)             WEB_CHOICE="yes" ;;
    esac
fi
echo "[OK] Installing Jelibox: $([ "$WEB_CHOICE" = "yes" ] && echo 'the web server starts at boot' || echo 'the web server starts when you open Jelibox')"
# An update must not run under the old server: stop it before any package is replaced. A server that was running
# (install.sh may have stopped it already and says so in JELIBOX_WEB_WAS_RUNNING) is started again at the end, and
# also when this script stops half way (bring_web_back), so an update never leaves the web version switched off.
WEB_WAS_RUNNING=0
[ "${JELIBOX_WEB_WAS_RUNNING:-}" != "1" ] || WEB_WAS_RUNNING=1
WEB_BACK=0
if [ -f "$SCRIPT_DIR/tools/web_service.sh" ]; then
    if bash "$SCRIPT_DIR/tools/web_service.sh" status "$APP_PATH" >/dev/null 2>&1; then WEB_WAS_RUNNING=1; fi
    bash "$SCRIPT_DIR/tools/web_service.sh" stop "$APP_PATH" >/dev/null 2>&1 || true
fi
bring_web_back() {
    if [ "$WEB_WAS_RUNNING" = 1 ] && [ "$WEB_BACK" != 1 ] && [ "$WEB_CHOICE" != "no" ]; then
        echo "[*] The update did not finish - starting the web server again."
        bash "$SCRIPT_DIR/tools/web_service.sh" start "$APP_PATH" >/dev/null 2>&1 \
            || echo "[WARNING] The web server did not start. Try:  bash tools/web_service.sh start"
    fi
}
trap bring_web_back EXIT

# ──────────────────────────────────────────
# PYTHON
# Jelibox gets its own Python 3.12, downloaded by uv into this folder (uv itself is installed with its
# official installer if it is missing). Nothing is installed system-wide, no sudo is needed, Python is
# never put on your PATH and the Python you already have is left alone.
# ──────────────────────────────────────────
echo "[*] Preparing Jelibox's private Python $PYTHON_VERSION_PREFIX (no sudo needed)..."
if ! bash "$SCRIPT_DIR/tools/setup_python.sh" "$APP_PATH" "$(basename "$VENV_DIR")"; then
    echo "[ERROR] Could not set up Jelibox's private Python. Check your internet connection and try again."
    exit 1
fi

# The environment is never "activated": every command below calls its python directly, so nothing here
# can change which Python the rest of your system finds on PATH.

# ──────────────────────────────────────────
# INSTALL PYTHON PACKAGES
# ──────────────────────────────────────────
echo "[*] Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip setuptools wheel
"$VENV_PY" -m pip install pycocotools
MACHINE_ARCH=$(uname -m)

# ──────────────────────────────────────────
# DISCRETE NVIDIA GPU OR NOT?
# Decides which PyTorch is downloaded: the CUDA build (with its NVIDIA libraries, several GB) or the much
# smaller CPU build. install.sh asks this itself and passes the answer in JELIBOX_GPU (nvidia or cpu);
# started on its own, this script asks. The detection is only the suggestion. On ARM nothing is asked.
# ──────────────────────────────────────────
GPU_TYPE="${JELIBOX_GPU:-}"
GPU_TYPE="$(printf '%s' "$GPU_TYPE" | tr '[:upper:]' '[:lower:]')"
case "$GPU_TYPE" in
    ""|nvidia|cpu) ;;
    *) echo "[ERROR] JELIBOX_GPU must be 'nvidia' or 'cpu', not '$GPU_TYPE'."; exit 1 ;;
esac
if [[ "$MACHINE_ARCH" != "aarch64" && -z "$GPU_TYPE" ]]; then
    GPU_DETECTED=0
    if command -v nvidia-smi &> /dev/null && nvidia-smi -L &> /dev/null; then
        GPU_DETECTED=1
    elif command -v lspci &> /dev/null && lspci 2>/dev/null | grep -Ei 'vga|3d|display' | grep -qi nvidia; then
        GPU_DETECTED=1
    fi
    GPU_REPLY=""
    if [ -t 0 ]; then
        echo ""
        if [ "$GPU_DETECTED" = 1 ]; then echo "[*] Detected: an NVIDIA GPU."; else echo "[*] Detected: no NVIDIA GPU."; fi
        echo "    Yes = the CUDA build of PyTorch (about 2.5 GB, needs the NVIDIA driver)."
        echo "    No  = the much smaller CPU build. AMD and Intel graphics cannot use CUDA - answer No for them."
        read -r -p "Does this computer have a discrete NVIDIA graphics card? [Y/N, Enter = $([ "$GPU_DETECTED" = 1 ] && echo Y || echo N)]: " GPU_REPLY || GPU_REPLY=""
    else
        echo "[*] No keyboard available - using what was detected."
    fi
    case "$GPU_REPLY" in
        [Yy]|[Yy][Ee][Ss]) GPU_TYPE="nvidia" ;;
        [Nn]|[Nn][Oo])     GPU_TYPE="cpu" ;;
        *) if [ "$GPU_DETECTED" = 1 ]; then GPU_TYPE="nvidia"; else GPU_TYPE="cpu"; fi ;;
    esac
fi

if [[ "$MACHINE_ARCH" == "aarch64" ]]; then
    echo "[!] ARM detected - installing the standard PyTorch build"
    "$VENV_PY" -m pip install torch torchvision torchaudio

elif [[ "$GPU_TYPE" == "nvidia" ]]; then
    echo "[OK] PyTorch build: NVIDIA GPU (CUDA)"
    if ! command -v nvidia-smi &> /dev/null; then
        echo "[WARNING] nvidia-smi was not found. PyTorch needs the NVIDIA driver to use the GPU."
    fi
    "$VENV_PY" -m pip install torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu121 --retries 5 --timeout 60 || TORCH_FAILED=1

else
    # The default Linux wheel on PyPI is the CUDA build and pulls in several GB of NVIDIA libraries - not wanted here.
    echo "[OK] PyTorch build: CPU only"
    "$VENV_PY" -m pip install torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cpu --retries 5 --timeout 60 || TORCH_FAILED=1
fi

if [ "${TORCH_FAILED:-0}" = 1 ]; then
    echo "[ERROR] PyTorch could not be downloaded from download.pytorch.org."
    echo "        'Name or service not known' means this computer cannot resolve that address (DNS or no internet)."
    echo "        Check with: curl -I https://download.pytorch.org/whl/cu121/ ; then run the installer again."
    exit 1
fi

# requirements.txt holds everything for all three modes (YOLO-World, LocateAnything, custom head models),
# including the version limits that keep them compatible: ultralytics>=8.4.68, transformers==4.57.6.
echo "[*] Installing application dependencies..."
"$VENV_PY" -m pip install -r "$APP_PATH/requirements.txt"

# The web server and its uploads (Jelibox is the web version, so this is not optional).
echo "[*] Installing the web server's packages..."
"$VENV_PY" -m pip install -r "$APP_PATH/requirements-web.txt" || {
    echo "[ERROR] The web server's packages could not be installed. Check your internet connection and try again."
    exit 1
}
echo "[OK] Web packages installed."

# CLIP powers the YOLO-World Label Assistant. Installed from a zip archive so
# git is not required. Non-fatal: without it only YOLO-World is unavailable.
echo "[*] Installing CLIP (required by YOLO-World)..."
"$VENV_PY" -m pip install ftfy regex tqdm https://github.com/ultralytics/CLIP/archive/refs/heads/main.zip ||     echo "[WARNING] CLIP installation failed. YOLO-World Label Assistant will be unavailable."

# ──────────────────────────────────────────
# SYSTEM LIBRARIES (the only step that can need sudo)
# OpenCV needs the system graphics library (libGL) and GLib. They are normally present on a desktop. When
# they are missing this is the one thing the installer cannot do without administrator rights: it asks
# for your sudo password (or tells you the exact command when sudo is not available).
# ──────────────────────────────────────────
if ! "$VENV_PY" -c "import cv2" 2>/dev/null; then
    echo "[*] OpenCV could not load - a system graphics library is missing."
    SYSTEM_PACKAGES=""
    INSTALL_CMD=""
    OS_ID=""
    if [ -f /etc/os-release ]; then
        OS_ID="$(. /etc/os-release && echo "${ID:-} ${ID_LIKE:-}")"
    fi
    case " $OS_ID " in
        *" debian "*|*" ubuntu "*|*" linuxmint "*) SYSTEM_PACKAGES="libgl1 libglib2.0-0"; INSTALL_CMD="apt-get install -y" ;;
        *" fedora "*|*" rhel "*|*" centos "*)      SYSTEM_PACKAGES="mesa-libGL glib2";     INSTALL_CMD="dnf install -y" ;;
        *" arch "*|*" manjaro "*)                  SYSTEM_PACKAGES="mesa glib2";           INSTALL_CMD="pacman -S --noconfirm --needed" ;;
    esac
    if [ -z "$INSTALL_CMD" ]; then
        echo "[WARNING] Unknown Linux distribution. Install your distribution's libGL and GLib packages, then start Jelibox."
    else
        SUDO=""
        if [ "$(id -u)" != "0" ]; then SUDO="sudo"; fi
        if [ -n "$SUDO" ] && ! command -v sudo >/dev/null 2>&1; then
            echo "[WARNING] sudo is not available. As an administrator run:  $INSTALL_CMD $SYSTEM_PACKAGES"
        else
            echo "[*] Installing $SYSTEM_PACKAGES needs administrator permission."
            if [ -n "$SUDO" ]; then sudo -v || echo "[WARNING] Sudo authentication failed."; fi
            if { [ -z "$SUDO" ] || sudo -n true 2>/dev/null; } && $SUDO $INSTALL_CMD $SYSTEM_PACKAGES; then
                echo "[OK] System libraries installed."
            else
                echo "[WARNING] Could not install them. As an administrator run:  $INSTALL_CMD $SYSTEM_PACKAGES"
            fi
        fi
    fi
    "$VENV_PY" -c "import cv2" 2>/dev/null || echo "[WARNING] OpenCV still cannot load - Jelibox will not start until that is fixed."
fi

# ──────────────────────────────────────────
# CREATE DESKTOP ENTRY
# ──────────────────────────────────────────
LAUNCHER_PATH="$APP_PATH/Jelibox-launcher.sh"
DESKTOP_FILE="$APP_PATH/Jelibox.desktop"

cat <<EOF > "$LAUNCHER_PATH"
#!/bin/bash
cd "$APP_PATH"
exec "$VENV_DIR/bin/python" "$APP_PATH/utils/open_web.py"
EOF

chmod +x "$LAUNCHER_PATH"

cat <<EOF > "$DESKTOP_FILE"
[Desktop Entry]
Name=Jelibox
Comment=Annotate datasets with Jelibox (opens in your browser)
Exec=$LAUNCHER_PATH
Icon=$APP_PATH/assets/jelibox.png
Type=Application
Path=$APP_PATH
Terminal=false
Categories=Development;
EOF

chmod +x "$DESKTOP_FILE"

USER_APP_DIR="$HOME/.local/share/applications"
mkdir -p "$USER_APP_DIR"
cp "$DESKTOP_FILE" "$USER_APP_DIR/Jelibox.desktop"

if command -v update-desktop-database &> /dev/null; then
    update-desktop-database "$USER_APP_DIR" 2>/dev/null || true
fi
echo "[OK] Jelibox added to your Application Menu (App Drawer)."

DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
if [[ -n "$DESKTOP_DIR" && -d "$DESKTOP_DIR" ]]; then
    cp "$DESKTOP_FILE" "$DESKTOP_DIR/Jelibox.desktop"
    chmod +x "$DESKTOP_DIR/Jelibox.desktop"
    if command -v gio &> /dev/null; then
        gio set "$DESKTOP_DIR/Jelibox.desktop" metadata::trusted true 2>/dev/null || true
    fi
    echo "[OK] Desktop shortcut created at $DESKTOP_DIR/Jelibox.desktop"
fi

# ──────────────────────────────────────────
# WEB SERVER AT BOOT
# tools/web_service.sh writes a systemd USER unit and starts the server now; "no" removes it again. It asks for sudo
# only if "linger" (start at boot before anybody signs in) cannot be turned on without. A server that does not
# start is a warning, not a failed install.
# ──────────────────────────────────────────
if [ "$WEB_CHOICE" = "no" ]; then
    bash "$SCRIPT_DIR/tools/web_service.sh" remove "$APP_PATH" || true
    WEB_BACK=1
elif [ "$WEB_STATUS" = "ok" ]; then
    echo "[*] Starting the Jelibox web server and adding it to your systemd user services..."
    bash "$SCRIPT_DIR/tools/web_service.sh" install "$APP_PATH" || WEB_STATUS="notstarted"
    WEB_BACK=1                       # install restarts the server with the new code; nothing left for bring_web_back
fi
printf '%s\n' "$WEB_CHOICE" > "$APP_PATH/.jelibox-web" 2>/dev/null || true

# ──────────────────────────────────────────
# DONE
# ──────────────────────────────────────────
# Tells the one-line installer (install.sh) that this install finished, so it can
# say "already up to date" next time instead of repeating the whole setup.
date > "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.jelibox-ready" 2>/dev/null || true

echo ""
echo "=========================================="
echo "      INSTALLATION COMPLETED!"
echo "=========================================="
echo "Open Jelibox from your Application Menu or the Desktop shortcut (it opens in your browser),"
echo "or go to http://localhost:8420  (sign in as admin / admin; you are asked for a new password)."
if [ "$WEB_STATUS" = "notstarted" ]; then
    echo "[WARNING] The web server did not start. Look at:  journalctl --user -u jelibox-web"
    echo "          Try again with:  bash tools/web_service.sh install"
fi
echo "=========================================="
