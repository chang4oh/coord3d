# Drone Light Show Pipeline — SDL2 + ImGui

Interactive real-time visualization of the full pipeline architecture with comprehensive parameter tuning.

## Quick Start

```bash
chmod +x build.sh
./build.sh       # installs SDL2, downloads ImGui, compiles
./drone_show_app # run
```

### Manual Build

```bash
# 1. Install SDL2
sudo apt install libsdl2-dev    # Debian/Ubuntu
brew install sdl2               # macOS

# 2. Get ImGui
git clone --depth=1 https://github.com/ocornut/imgui.git

# 3. Compile
g++ -O2 -std=c++17 -o drone_show_app main.cpp \
    imgui/imgui.cpp imgui/imgui_draw.cpp imgui/imgui_tables.cpp \
    imgui/imgui_widgets.cpp imgui/backends/imgui_impl_sdl2.cpp \
    imgui/backends/imgui_impl_sdlrenderer2.cpp \
    -Iimgui -Iimgui/backends $(sdl2-config --cflags --libs) -lm
```

## Controls

**Mouse:** Click and drag shapes in the viewport to trigger MOVING state.
**ESC:** Quit.

## Adjustable Features (49 controls)

### Playback
- Play/Pause, Step, Reset
- Playback speed (0.05x – 5x)
- Simulation rate (5 – 120 Hz)

### Point System
- Point spacing (3 – 60 px)
- Min points per region (2 – 20)
- Manual repopulate button

### Change Detection
- Static threshold (centroid movement tolerance)
- Shape static threshold (contour diff → STATIC)
- Shape moving threshold (contour diff → MOVING vs DEFORMING)

### Motion
- Smoothing alpha (0.01 = silk-smooth, 1.0 = instant response)
- Max velocity cap

### Constraints
- Min point distance (collision avoidance)
- Deform blend rate (how fast points snap to deformed contours)
- Max gap distance (triggers new point insertion)

### Per-Shape Controls (×6 shapes, each with):
- Enable/disable toggle
- Shape type (Rectangle, Circle, Triangle, Star, Polygon)
- Animation type (None, Translate, Wobble, Pulse, Rotate, Appear)
- Position X, Y
- Size
- Color (RGB picker)
- Polygon sides / Star inner ratio
- Animation speed, amplitude, direction
- Appear delay (for Appear animation)
- Add/Remove shape buttons

### Visualization
- Color mode: Shape Color | Region Coded | State Coded | Velocity Map
- Point rendering size
- Background brightness
- Show/hide: Contours, Fills, Centroids, Bounding boxes, Velocity vectors, Trajectory trails, Grid
- Fill alpha, velocity scale, trail length, trail alpha, grid spacing

### Statistics
- Real-time FPS
- Point/region counts
- State breakdown with color indicators (STATIC/MOVING/DEFORMING/NEW)
- Point count history graph
- Per-region detail panel (state, point count, area, shape diff)

## Demo Shapes

| Shape | Animation | Tests |
|---|---|---|
| Static Square | None | STATIC state — zero drift |
| Moving Circle | Translate | MOVING state — region transform |
| Wobble Triangle | Wobble | DEFORMING state — local recompute |
| Appearing Star | Appear | NEW state — point initialization |
| Rotating Hex | Rotate | MOVING with rotation |
| Pulsing Pentagon | Pulse | DEFORMING with scaling |

## Architecture (implemented in single file)

All 10 pipeline layers from the architecture spec, in order:

1. **Shape Generation** — Procedural contour computation with animation
2. **Region Building & Matching** — Shape→Region mapping, DISAPPEARING detection
3. **Change Detection** — Centroid + shape diff → state classification
4. **Motion Estimation** — Centroid-based region transform
5. **Point Propagation** — `p_i += Δ_region` with velocity smoothing
6. **Local Update** — DEFORMING regions: nearest-contour blending + gap filling
7. **Lifecycle** — NEW initialization, DISAPPEARING removal
8. **Constraint Enforcement** — Min distance, velocity clamping
9. **Attribute Mapping** — Color updates from shape definitions
10. **Rendering** — SDL2 viewport with trails, vectors, fills, contours

## File Structure

```
main.cpp    — 1512 lines, complete pipeline + UI
build.sh    — build script (installs deps, compiles)
```

## Requirements

- C++17 compiler (g++, clang++)
- SDL2 (libsdl2-dev)
- Dear ImGui (downloaded automatically by build.sh)
