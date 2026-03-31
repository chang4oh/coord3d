#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── Check dependencies ──
echo "Checking dependencies..."

if ! pkg-config --exists sdl2 2>/dev/null; then
    echo "Installing SDL2..."
    sudo apt-get update -qq && sudo apt-get install -y -qq libsdl2-dev
fi

if [ ! -d "imgui" ]; then
    echo "Downloading Dear ImGui..."
    git clone --depth=1 https://github.com/ocornut/imgui.git
fi

# ── Compile ──
echo "Compiling..."

g++ -O2 -std=c++17 -o drone_show_app main.cpp \
    imgui/imgui.cpp \
    imgui/imgui_draw.cpp \
    imgui/imgui_tables.cpp \
    imgui/imgui_widgets.cpp \
    imgui/backends/imgui_impl_sdl2.cpp \
    imgui/backends/imgui_impl_sdlrenderer2.cpp \
    -Iimgui -Iimgui/backends \
    $(sdl2-config --cflags --libs) \
    -lm

echo ""
echo "══════════════════════════════════════════════════"
echo "  BUILD SUCCESSFUL"
echo "══════════════════════════════════════════════════"
echo ""
echo "  Run with:  ./drone_show_app"
echo ""
echo "  Controls:"
echo "    - Drag shapes in the viewport with mouse"
echo "    - Right panel: adjust all pipeline parameters"
echo "    - ESC to quit"
echo ""
