// ═══════════════════════════════════════════════════════════════════════════════
//  DRONE LIGHT SHOW PIPELINE — SDL2 + ImGui Interactive Visualization
//
//  Architecture: Region-Locked, Change-Aware, Animation-Ready
//  Core Principles:
//    1. Persistent Points (identity never changes)
//    2. Region Ownership (points move with their region)
//    3. Region-Level Motion (not per-point)
//    4. Change-Driven Updates (static = do nothing)
//    5. Locality (no global recompute)
//
//  Build:
//    g++ -O2 -std=c++17 -o drone_show main.cpp \
//        imgui/imgui.cpp imgui/imgui_draw.cpp imgui/imgui_tables.cpp \
//        imgui/imgui_widgets.cpp imgui/backends/imgui_impl_sdl2.cpp \
//        imgui/backends/imgui_impl_sdlrenderer2.cpp \
//        -Iimgui -Iimgui/backends $(sdl2-config --cflags --libs) -lm
// ═══════════════════════════════════════════════════════════════════════════════

#include <SDL.h>
#include "imgui.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_sdlrenderer2.h"

#include <vector>
#include <unordered_map>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <string>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 1: MATH UTILITIES
// ═══════════════════════════════════════════════════════════════════════════════

struct Vec2 {
    float x = 0, y = 0;
    Vec2() = default;
    Vec2(float x_, float y_) : x(x_), y(y_) {}
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    float length() const { return sqrtf(x * x + y * y); }
    float length_sq() const { return x * x + y * y; }
};

float dist(const Vec2& a, const Vec2& b) { return (a - b).length(); }

struct Color3 {
    float r = 1, g = 1, b = 1;
    Color3() = default;
    Color3(float r_, float g_, float b_) : r(r_), g(g_), b(b_) {}
    Uint8 r8() const { return (Uint8)(r * 255); }
    Uint8 g8() const { return (Uint8)(g * 255); }
    Uint8 b8() const { return (Uint8)(b * 255); }
};

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 2: CORE DATA STRUCTURES
// ═══════════════════════════════════════════════════════════════════════════════

enum class RegionState { STATIC, MOVING, DEFORMING, NEW, DISAPPEARING };

const char* state_name(RegionState s) {
    switch (s) {
        case RegionState::STATIC:       return "STATIC";
        case RegionState::MOVING:       return "MOVING";
        case RegionState::DEFORMING:    return "DEFORMING";
        case RegionState::NEW:          return "NEW";
        case RegionState::DISAPPEARING: return "DISAPPEARING";
    }
    return "?";
}

ImVec4 state_color(RegionState s) {
    switch (s) {
        case RegionState::STATIC:       return {0.2f, 0.8f, 0.2f, 1.0f};
        case RegionState::MOVING:       return {0.3f, 0.5f, 1.0f, 1.0f};
        case RegionState::DEFORMING:    return {1.0f, 0.3f, 0.3f, 1.0f};
        case RegionState::NEW:          return {1.0f, 1.0f, 0.3f, 1.0f};
        case RegionState::DISAPPEARING: return {0.5f, 0.5f, 0.5f, 1.0f};
    }
    return {1,1,1,1};
}

struct PersistentPoint {
    int id = -1;
    int region_id = -1;
    Vec2 position;
    Vec2 velocity;
    Color3 color;
    int contour_index = 0;
    // Trajectory trail
    static constexpr int MAX_TRAIL = 120;
    Vec2 trail[MAX_TRAIL];
    int trail_count = 0;
    int trail_head = 0;

    void record() {
        trail[trail_head] = position;
        trail_head = (trail_head + 1) % MAX_TRAIL;
        if (trail_count < MAX_TRAIL) trail_count++;
    }
};

struct Region {
    int id = -1;
    int shape_index = -1; // which demo shape this corresponds to
    RegionState state = RegionState::NEW;
    std::vector<Vec2> contour;
    std::vector<Vec2> prev_contour;
    Vec2 centroid;
    Vec2 prev_centroid;
    float area = 0;
    Vec2 transform; // (dx, dy) region-level motion
    float shape_diff = 0; // metric: how much the shape changed
};

struct PipelineConfig {
    // Points
    float point_spacing       = 12.0f;
    int   min_points_per_rgn  = 4;

    // Change detection
    float static_threshold    = 0.5f;   // centroid movement below this → check shape
    float shape_static_thresh = 1.0f;   // shape diff below this → STATIC
    float shape_moving_thresh = 5.0f;   // shape diff below this → MOVING, above → DEFORMING

    // Motion
    float smoothing_alpha     = 0.4f;

    // Constraints
    float min_point_distance  = 4.0f;
    float max_velocity        = 80.0f;

    // Local update
    float deform_blend        = 0.35f;  // How fast points snap to new contour (0=never, 1=instant)
    float max_gap_distance    = 30.0f;  // Add new point if gap exceeds this

    // Viz
    float point_size          = 4.0f;
    bool  show_contours       = true;
    bool  show_fills          = false;
    float fill_alpha          = 0.15f;
    bool  show_centroids      = false;
    bool  show_velocity       = false;
    float velocity_scale      = 3.0f;
    bool  show_trails         = false;
    int   trail_length        = 30;
    float trail_alpha         = 0.4f;
    bool  show_grid           = false;
    float grid_spacing        = 50.0f;
    bool  show_bbox           = false;
    bool  show_point_ids      = false;
    float bg_brightness       = 0.08f;
    int   color_mode          = 0; // 0=shape, 1=region, 2=state, 3=velocity

    // Playback
    bool  playing             = true;
    float speed               = 1.0f;
    float sim_rate            = 30.0f; // steps per second
};

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 3: DEMO SCENE — Shape Definitions
// ═══════════════════════════════════════════════════════════════════════════════

struct DemoShape {
    enum Type   { RECT, CIRCLE, TRIANGLE, STAR, POLYGON };
    enum Anim   { ANIM_NONE, ANIM_TRANSLATE, ANIM_WOBBLE, ANIM_PULSE, ANIM_ROTATE, ANIM_APPEAR };

    char name[32]    = "";
    bool enabled     = true;
    Type type        = RECT;
    Anim anim        = ANIM_NONE;

    // Geometry
    float cx = 200, cy = 200;
    float size = 80;
    int   sides = 6;
    float inner_ratio = 0.45f; // for STAR

    // Color
    float color[3] = {1, 1, 1};

    // Animation
    float anim_speed     = 1.0f;
    float anim_amplitude = 100.0f;
    float anim_angle     = 0.0f;     // direction for TRANSLATE (degrees)
    float appear_after   = 0.0f;     // seconds before appearing

    // Drag
    float drag_offset_x = 0, drag_offset_y = 0;
};

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 4: GEOMETRY UTILITIES
// ═══════════════════════════════════════════════════════════════════════════════

float polygon_area(const std::vector<Vec2>& pts) {
    float a = 0;
    int n = (int)pts.size();
    for (int i = 0; i < n; i++) {
        int j = (i + 1) % n;
        a += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
    }
    return fabsf(a) * 0.5f;
}

Vec2 polygon_centroid(const std::vector<Vec2>& pts) {
    Vec2 c;
    for (auto& p : pts) { c.x += p.x; c.y += p.y; }
    if (!pts.empty()) { c.x /= pts.size(); c.y /= pts.size(); }
    return c;
}

std::vector<Vec2> resample_contour(const std::vector<Vec2>& contour, float spacing) {
    if (contour.size() < 2) return contour;

    // Close the contour
    std::vector<Vec2> closed = contour;
    closed.push_back(contour[0]);

    // Cumulative arclength
    std::vector<float> cum(closed.size());
    cum[0] = 0;
    for (size_t i = 1; i < closed.size(); i++)
        cum[i] = cum[i - 1] + dist(closed[i - 1], closed[i]);

    float total = cum.back();
    if (total < spacing * 0.5f) return contour;

    int n = std::max(3, (int)(total / spacing));
    std::vector<Vec2> result(n);

    for (int i = 0; i < n; i++) {
        float target = total * i / n;
        // Find segment
        auto it = std::upper_bound(cum.begin(), cum.end(), target);
        int idx = std::max(0, (int)(it - cum.begin()) - 1);
        idx = std::min(idx, (int)closed.size() - 2);

        float seg_len = cum[idx + 1] - cum[idx];
        float t = (seg_len > 1e-6f) ? (target - cum[idx]) / seg_len : 0.0f;
        result[i] = closed[idx] + (closed[idx + 1] - closed[idx]) * t;
    }
    return result;
}

float contour_shape_difference(const std::vector<Vec2>& a, const std::vector<Vec2>& b) {
    // Approximate Hausdorff-like metric: average nearest-neighbor distance
    if (a.empty() || b.empty()) return 1e6f;
    float total = 0;
    for (auto& pa : a) {
        float best = 1e9f;
        for (auto& pb : b) {
            float d = dist(pa, pb);
            if (d < best) best = d;
        }
        total += best;
    }
    return total / a.size();
}

// ── Shape Generators ──

std::vector<Vec2> make_rect(float cx, float cy, float w, float h) {
    float hw = w * 0.5f, hh = h * 0.5f;
    return {{cx - hw, cy - hh}, {cx + hw, cy - hh},
            {cx + hw, cy + hh}, {cx - hw, cy + hh}};
}

std::vector<Vec2> make_circle(float cx, float cy, float r, int n = 36) {
    std::vector<Vec2> pts(n);
    for (int i = 0; i < n; i++) {
        float a = 2.0f * (float)M_PI * i / n;
        pts[i] = {cx + r * cosf(a), cy + r * sinf(a)};
    }
    return pts;
}

std::vector<Vec2> make_polygon(float cx, float cy, float r, int sides, float rotation = 0) {
    std::vector<Vec2> pts(sides);
    for (int i = 0; i < sides; i++) {
        float a = 2.0f * (float)M_PI * i / sides - (float)M_PI / 2.0f + rotation;
        pts[i] = {cx + r * cosf(a), cy + r * sinf(a)};
    }
    return pts;
}

std::vector<Vec2> make_star(float cx, float cy, float outer_r, float inner_r, int n = 5) {
    std::vector<Vec2> pts(2 * n);
    for (int i = 0; i < 2 * n; i++) {
        float a = (float)M_PI * i / n - (float)M_PI / 2.0f;
        float r = (i % 2 == 0) ? outer_r : inner_r;
        pts[i] = {cx + r * cosf(a), cy + r * sinf(a)};
    }
    return pts;
}

std::vector<Vec2> generate_shape_contour(const DemoShape& s, float time) {
    float cx = s.cx + s.drag_offset_x;
    float cy = s.cy + s.drag_offset_y;
    float size = s.size;
    float t = time * s.anim_speed;

    // Apply animation offsets
    switch (s.anim) {
        case DemoShape::ANIM_NONE:
            break;
        case DemoShape::ANIM_TRANSLATE: {
            float angle_rad = s.anim_angle * (float)M_PI / 180.0f;
            float phase = sinf(t * 2.0f);
            cx += cosf(angle_rad) * s.anim_amplitude * phase;
            cy += sinf(angle_rad) * s.anim_amplitude * phase;
            break;
        }
        case DemoShape::ANIM_WOBBLE:
            // Wobble = translate vertices slightly
            break;
        case DemoShape::ANIM_PULSE:
            size *= 1.0f + 0.3f * sinf(t * 3.0f) * (s.anim_amplitude / 100.0f);
            break;
        case DemoShape::ANIM_ROTATE:
            // Rotation is passed to generators
            break;
        case DemoShape::ANIM_APPEAR:
            if (time < s.appear_after) return {}; // not yet visible
            break;
    }

    float rotation = (s.anim == DemoShape::ANIM_ROTATE)
        ? t * 1.5f : 0.0f;

    std::vector<Vec2> contour;
    switch (s.type) {
        case DemoShape::RECT:
            contour = make_rect(cx, cy, size, size);
            break;
        case DemoShape::CIRCLE:
            contour = make_circle(cx, cy, size * 0.5f);
            break;
        case DemoShape::TRIANGLE:
            contour = make_polygon(cx, cy, size * 0.5f, 3, rotation);
            break;
        case DemoShape::STAR:
            contour = make_star(cx, cy, size * 0.5f, size * 0.5f * s.inner_ratio, 5);
            break;
        case DemoShape::POLYGON:
            contour = make_polygon(cx, cy, size * 0.5f, s.sides, rotation);
            break;
    }

    // Apply wobble deformation after generation
    if (s.anim == DemoShape::ANIM_WOBBLE && !contour.empty()) {
        for (size_t i = 0; i < contour.size(); i++) {
            float phase = t * 3.0f + (float)i * 1.5f;
            float amp = s.anim_amplitude * 0.15f;
            contour[i].x += sinf(phase) * amp;
            contour[i].y += cosf(phase * 0.7f) * amp;
        }
    }

    return contour;
}

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 5: PIPELINE STATE
// ═══════════════════════════════════════════════════════════════════════════════

struct Pipeline {
    std::unordered_map<int, PersistentPoint> points;
    std::vector<Region> regions;
    std::vector<Region> prev_regions;
    int next_point_id  = 0;
    int next_region_id = 0;
    int frame_count    = 0;
    float sim_time     = 0;

    // Stats
    int stat_static = 0, stat_moving = 0, stat_deforming = 0, stat_new = 0, stat_disappearing = 0;

    int alloc_point_id()  { return next_point_id++; }
    int alloc_region_id() { return next_region_id++; }

    void reset() {
        points.clear();
        regions.clear();
        prev_regions.clear();
        next_point_id = 0;
        next_region_id = 0;
        frame_count = 0;
        sim_time = 0;
    }
};

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 6: PIPELINE LAYERS
// ═══════════════════════════════════════════════════════════════════════════════

// ── Layer 1: Point Initialization ──

void initialize_region_points(Pipeline& pipe, Region& region,
                               const DemoShape& shape, const PipelineConfig& cfg)
{
    auto resampled = resample_contour(region.contour, cfg.point_spacing);
    if ((int)resampled.size() < cfg.min_points_per_rgn && !region.contour.empty()) {
        // Force minimum count
        resampled = resample_contour(region.contour,
            polygon_area(region.contour) > 0 ?
            sqrtf(polygon_area(region.contour)) / cfg.min_points_per_rgn : cfg.point_spacing);
        if ((int)resampled.size() < cfg.min_points_per_rgn)
            resampled = region.contour; // fallback
    }

    Color3 col(shape.color[0], shape.color[1], shape.color[2]);

    for (int i = 0; i < (int)resampled.size(); i++) {
        PersistentPoint pt;
        pt.id = pipe.alloc_point_id();
        pt.region_id = region.id;
        pt.position = resampled[i];
        pt.velocity = {0, 0};
        pt.color = col;
        pt.contour_index = i;
        pt.record();
        pipe.points[pt.id] = pt;
    }
}

// ── Layer 2: Region Building & Matching ──

void build_regions_from_shapes(Pipeline& pipe, std::vector<DemoShape>& shapes,
                                const PipelineConfig& cfg)
{
    pipe.prev_regions = pipe.regions;
    pipe.regions.clear();

    for (int si = 0; si < (int)shapes.size(); si++) {
        if (!shapes[si].enabled) continue;

        auto contour = generate_shape_contour(shapes[si], pipe.sim_time);
        if (contour.empty()) continue;

        // Find matching previous region by shape_index
        Region reg;
        bool found_prev = false;
        for (auto& pr : pipe.prev_regions) {
            if (pr.shape_index == si) {
                reg.id = pr.id;
                reg.prev_contour = pr.contour;
                reg.prev_centroid = pr.centroid;
                found_prev = true;
                break;
            }
        }
        if (!found_prev) {
            reg.id = pipe.alloc_region_id();
            reg.state = RegionState::NEW;
        }

        reg.shape_index = si;
        reg.contour = contour;
        reg.centroid = polygon_centroid(contour);
        reg.area = polygon_area(contour);

        pipe.regions.push_back(reg);
    }

    // Detect DISAPPEARING: prev regions not matched to any current
    for (auto& pr : pipe.prev_regions) {
        bool matched = false;
        for (auto& cr : pipe.regions) {
            if (cr.id == pr.id) { matched = true; break; }
        }
        if (!matched) {
            Region gone = pr;
            gone.state = RegionState::DISAPPEARING;
            pipe.regions.push_back(gone);
        }
    }
}

// ── Layer 3: Change Detection & State Classification ──

void classify_region_states(Pipeline& pipe, const PipelineConfig& cfg) {
    for (auto& reg : pipe.regions) {
        if (reg.state == RegionState::NEW || reg.state == RegionState::DISAPPEARING)
            continue;

        if (reg.prev_contour.empty()) {
            reg.state = RegionState::NEW;
            continue;
        }

        float centroid_dist = dist(reg.centroid, reg.prev_centroid);
        float shape_diff = contour_shape_difference(reg.contour, reg.prev_contour);
        reg.shape_diff = shape_diff;

        // Subtract centroid motion from shape diff to isolate deformation
        float pure_shape = shape_diff - centroid_dist;
        if (pure_shape < 0) pure_shape = 0;

        if (centroid_dist < cfg.static_threshold && shape_diff < cfg.shape_static_thresh) {
            reg.state = RegionState::STATIC;
        } else if (pure_shape < cfg.shape_moving_thresh) {
            reg.state = RegionState::MOVING;
        } else {
            reg.state = RegionState::DEFORMING;
        }
    }

    // Count stats
    pipe.stat_static = pipe.stat_moving = pipe.stat_deforming = pipe.stat_new = pipe.stat_disappearing = 0;
    for (auto& r : pipe.regions) {
        switch (r.state) {
            case RegionState::STATIC:       pipe.stat_static++; break;
            case RegionState::MOVING:       pipe.stat_moving++; break;
            case RegionState::DEFORMING:    pipe.stat_deforming++; break;
            case RegionState::NEW:          pipe.stat_new++; break;
            case RegionState::DISAPPEARING: pipe.stat_disappearing++; break;
        }
    }
}

// ── Layer 4: Region Motion Estimation ──

void estimate_region_motion(Pipeline& pipe, const PipelineConfig& cfg) {
    for (auto& reg : pipe.regions) {
        if (reg.state == RegionState::STATIC) {
            reg.transform = {0, 0};
        } else if (reg.state == RegionState::MOVING || reg.state == RegionState::DEFORMING) {
            reg.transform = reg.centroid - reg.prev_centroid;
        } else {
            reg.transform = {0, 0};
        }
    }
}

// ── Layer 5: Point Propagation ──

void propagate_points(Pipeline& pipe, const PipelineConfig& cfg) {
    for (auto& [pid, pt] : pipe.points) {
        // Find this point's region
        Region* reg = nullptr;
        for (auto& r : pipe.regions) {
            if (r.id == pt.region_id) { reg = &r; break; }
        }
        if (!reg) continue;

        switch (reg->state) {
            case RegionState::STATIC:
                // EXACT LOCK. Zero velocity.
                pt.velocity = {0, 0};
                break;

            case RegionState::MOVING:
            case RegionState::DEFORMING: {
                // Apply region transform with velocity smoothing
                float a = cfg.smoothing_alpha;
                pt.velocity = pt.velocity * (1.0f - a) + reg->transform * a;
                pt.position += pt.velocity;
                break;
            }

            case RegionState::NEW:
            case RegionState::DISAPPEARING:
                break;
        }

        pt.record();
    }
}

// ── Layer 6: Local Update (DEFORMING regions only) ──

void apply_local_updates(Pipeline& pipe, std::vector<DemoShape>& shapes,
                          const PipelineConfig& cfg)
{
    for (auto& reg : pipe.regions) {
        if (reg.state != RegionState::DEFORMING) continue;
        if (reg.contour.empty()) continue;

        // Resample new contour
        auto new_pts = resample_contour(reg.contour, cfg.point_spacing);
        if (new_pts.empty()) continue;

        // Gather this region's existing points
        std::vector<int> region_pids;
        for (auto& [pid, pt] : pipe.points) {
            if (pt.region_id == reg.id) region_pids.push_back(pid);
        }

        // Move each existing point toward nearest new contour position
        for (int pid : region_pids) {
            auto& pt = pipe.points[pid];
            float best_d = 1e9f;
            Vec2 best_pos = pt.position;
            for (auto& np : new_pts) {
                float d = dist(pt.position, np);
                if (d < best_d) { best_d = d; best_pos = np; }
            }
            // Blend toward target
            float blend = cfg.deform_blend;
            pt.position = pt.position * (1.0f - blend) + best_pos * blend;
        }

        // Add points for large gaps
        if (reg.shape_index >= 0 && reg.shape_index < (int)shapes.size()) {
            auto& shape = shapes[reg.shape_index];
            Color3 col(shape.color[0], shape.color[1], shape.color[2]);

            // Check coverage: are there new contour positions far from any point?
            for (auto& np : new_pts) {
                float best_d = 1e9f;
                for (int pid : region_pids) {
                    float d = dist(pipe.points[pid].position, np);
                    if (d < best_d) best_d = d;
                }
                for (auto& [pid, pt] : pipe.points) {
                    if (pt.region_id == reg.id) {
                        float d = dist(pt.position, np);
                        if (d < best_d) best_d = d;
                    }
                }
                if (best_d > cfg.max_gap_distance) {
                    PersistentPoint pt;
                    pt.id = pipe.alloc_point_id();
                    pt.region_id = reg.id;
                    pt.position = np;
                    pt.velocity = {0, 0};
                    pt.color = col;
                    pt.record();
                    pipe.points[pt.id] = pt;
                }
            }
        }
    }
}

// ── Layer 7: Handle NEW and DISAPPEARING ──

void handle_lifecycle(Pipeline& pipe, std::vector<DemoShape>& shapes,
                       const PipelineConfig& cfg)
{
    // Initialize points for NEW regions
    for (auto& reg : pipe.regions) {
        if (reg.state != RegionState::NEW) continue;
        if (reg.shape_index >= 0 && reg.shape_index < (int)shapes.size()) {
            initialize_region_points(pipe, reg, shapes[reg.shape_index], cfg);
        }
    }

    // Remove points for DISAPPEARING regions
    std::vector<int> to_remove;
    for (auto& [pid, pt] : pipe.points) {
        for (auto& reg : pipe.regions) {
            if (reg.id == pt.region_id && reg.state == RegionState::DISAPPEARING) {
                to_remove.push_back(pid);
                break;
            }
        }
    }
    for (int pid : to_remove) pipe.points.erase(pid);

    // Remove DISAPPEARING regions
    pipe.regions.erase(
        std::remove_if(pipe.regions.begin(), pipe.regions.end(),
            [](const Region& r) { return r.state == RegionState::DISAPPEARING; }),
        pipe.regions.end()
    );
}

// ── Layer 8: Constraint Enforcement ──

void enforce_constraints(Pipeline& pipe, const PipelineConfig& cfg) {
    // Velocity clamping
    for (auto& [pid, pt] : pipe.points) {
        float speed = pt.velocity.length();
        if (speed > cfg.max_velocity) {
            pt.velocity = pt.velocity * (cfg.max_velocity / speed);
        }
    }

    // Min distance enforcement (within same region)
    // Collect points by region for efficiency
    std::unordered_map<int, std::vector<int>> by_region;
    for (auto& [pid, pt] : pipe.points) {
        by_region[pt.region_id].push_back(pid);
    }

    float min_d = cfg.min_point_distance;
    for (auto& [rid, pids] : by_region) {
        for (size_t i = 0; i < pids.size(); i++) {
            for (size_t j = i + 1; j < pids.size(); j++) {
                auto& a = pipe.points[pids[i]];
                auto& b = pipe.points[pids[j]];
                float d = dist(a.position, b.position);
                if (d < min_d && d > 0.001f) {
                    Vec2 dir = b.position - a.position;
                    dir = dir * (1.0f / d);
                    float push = (min_d - d) * 0.5f;
                    a.position += dir * (-push);
                    b.position += dir * push;
                }
            }
        }
    }
}

// ── Layer 9: Update Colors ──

void update_colors(Pipeline& pipe, std::vector<DemoShape>& shapes) {
    for (auto& [pid, pt] : pipe.points) {
        for (auto& reg : pipe.regions) {
            if (reg.id == pt.region_id && reg.shape_index >= 0 &&
                reg.shape_index < (int)shapes.size())
            {
                auto& s = shapes[reg.shape_index];
                pt.color = Color3(s.color[0], s.color[1], s.color[2]);
                break;
            }
        }
    }
}

// ── FULL PIPELINE STEP ──

void pipeline_step(Pipeline& pipe, std::vector<DemoShape>& shapes,
                    const PipelineConfig& cfg, float dt)
{
    pipe.sim_time += dt;
    pipe.frame_count++;

    // Layer 1-2: Build regions from current shape state
    build_regions_from_shapes(pipe, shapes, cfg);

    // Layer 3: Classify states
    classify_region_states(pipe, cfg);

    // Layer 4: Estimate motion
    estimate_region_motion(pipe, cfg);

    // Layer 5: Propagate points
    propagate_points(pipe, cfg);

    // Layer 6: Local updates for DEFORMING
    apply_local_updates(pipe, shapes, cfg);

    // Layer 7: Lifecycle (NEW / DISAPPEARING)
    handle_lifecycle(pipe, shapes, cfg);

    // Layer 8: Constraints
    enforce_constraints(pipe, cfg);

    // Layer 9: Colors
    update_colors(pipe, shapes);
}

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 7: SDL RENDERING
// ═══════════════════════════════════════════════════════════════════════════════

void SDL_RenderFillCircle(SDL_Renderer* r, int cx, int cy, int radius) {
    for (int dy = -radius; dy <= radius; dy++) {
        int dx = (int)sqrtf((float)(radius * radius - dy * dy));
        SDL_RenderDrawLine(r, cx - dx, cy + dy, cx + dx, cy + dy);
    }
}

void SDL_RenderDrawCircle(SDL_Renderer* r, int cx, int cy, int radius) {
    int x = radius, y = 0;
    int p = 1 - radius;
    while (x >= y) {
        SDL_RenderDrawPoint(r, cx + x, cy + y); SDL_RenderDrawPoint(r, cx - x, cy + y);
        SDL_RenderDrawPoint(r, cx + x, cy - y); SDL_RenderDrawPoint(r, cx - x, cy - y);
        SDL_RenderDrawPoint(r, cx + y, cy + x); SDL_RenderDrawPoint(r, cx - y, cy + x);
        SDL_RenderDrawPoint(r, cx + y, cy - x); SDL_RenderDrawPoint(r, cx - y, cy - x);
        y++;
        if (p <= 0) { p += 2 * y + 1; }
        else { x--; p += 2 * y - 2 * x + 1; }
    }
}

Color3 get_point_display_color(const PersistentPoint& pt, const Pipeline& pipe,
                                 const PipelineConfig& cfg)
{
    switch (cfg.color_mode) {
        case 0: // Shape color
            return pt.color;
        case 1: { // Region-coded
            int h = (pt.region_id * 67 + 13) % 360;
            float s = 0.8f, v = 0.9f;
            // HSV to RGB
            float c = v * s, x = c * (1.0f - fabsf(fmodf(h / 60.0f, 2.0f) - 1.0f));
            float m = v - c;
            float r1, g1, b1;
            if      (h < 60)  { r1 = c; g1 = x; b1 = 0; }
            else if (h < 120) { r1 = x; g1 = c; b1 = 0; }
            else if (h < 180) { r1 = 0; g1 = c; b1 = x; }
            else if (h < 240) { r1 = 0; g1 = x; b1 = c; }
            else if (h < 300) { r1 = x; g1 = 0; b1 = c; }
            else              { r1 = c; g1 = 0; b1 = x; }
            return {r1 + m, g1 + m, b1 + m};
        }
        case 2: { // State-coded
            for (auto& r : pipe.regions) {
                if (r.id == pt.region_id) {
                    auto c = state_color(r.state);
                    return {c.x, c.y, c.z};
                }
            }
            return {1, 1, 1};
        }
        case 3: { // Velocity-mapped
            float speed = pt.velocity.length();
            float t = std::min(speed / 20.0f, 1.0f);
            // Blue (slow) → Red (fast)
            return {t, 0.3f, 1.0f - t};
        }
    }
    return pt.color;
}

void render_viewport(SDL_Renderer* renderer, const Pipeline& pipe,
                      const PipelineConfig& cfg, const std::vector<DemoShape>& shapes,
                      int vp_x, int vp_y, int vp_w, int vp_h)
{
    // Background
    Uint8 bg = (Uint8)(cfg.bg_brightness * 255);
    SDL_SetRenderDrawColor(renderer, bg, bg, bg, 255);
    SDL_Rect vp_rect = {vp_x, vp_y, vp_w, vp_h};
    SDL_RenderFillRect(renderer, &vp_rect);

    // Set clip
    SDL_RenderSetClipRect(renderer, &vp_rect);

    // Grid
    if (cfg.show_grid) {
        SDL_SetRenderDrawColor(renderer, bg + 20, bg + 20, bg + 20, 255);
        for (float gx = 0; gx < vp_w; gx += cfg.grid_spacing)
            SDL_RenderDrawLine(renderer, vp_x + (int)gx, vp_y, vp_x + (int)gx, vp_y + vp_h);
        for (float gy = 0; gy < vp_h; gy += cfg.grid_spacing)
            SDL_RenderDrawLine(renderer, vp_x, vp_y + (int)gy, vp_x + vp_w, vp_y + (int)gy);
    }

    // Region contour fills
    if (cfg.show_fills) {
        // Simplified: draw filled polygon as triangle fan from centroid
        // (This is approximate but fast for convex shapes)
        for (auto& reg : pipe.regions) {
            if (reg.contour.size() < 3) continue;
            int si = reg.shape_index;
            if (si < 0 || si >= (int)shapes.size()) continue;
            Uint8 fr = (Uint8)(shapes[si].color[0] * 255 * cfg.fill_alpha);
            Uint8 fg = (Uint8)(shapes[si].color[1] * 255 * cfg.fill_alpha);
            Uint8 fb = (Uint8)(shapes[si].color[2] * 255 * cfg.fill_alpha);
            SDL_SetRenderDrawColor(renderer, fr, fg, fb, (Uint8)(cfg.fill_alpha * 255));

            // Draw filled scanlines (simple approach)
            float min_y = 1e9f, max_y = -1e9f;
            for (auto& p : reg.contour) {
                if (p.y < min_y) min_y = p.y;
                if (p.y > max_y) max_y = p.y;
            }
            for (int sy = (int)min_y; sy <= (int)max_y; sy++) {
                float min_x = 1e9f, max_x = -1e9f;
                int n = (int)reg.contour.size();
                for (int i = 0; i < n; i++) {
                    int j = (i + 1) % n;
                    float y1 = reg.contour[i].y, y2 = reg.contour[j].y;
                    if ((y1 <= sy && y2 > sy) || (y2 <= sy && y1 > sy)) {
                        float t = (sy - y1) / (y2 - y1);
                        float ix = reg.contour[i].x + t * (reg.contour[j].x - reg.contour[i].x);
                        if (ix < min_x) min_x = ix;
                        if (ix > max_x) max_x = ix;
                    }
                }
                if (min_x < max_x)
                    SDL_RenderDrawLine(renderer, vp_x + (int)min_x, vp_y + sy,
                                                  vp_x + (int)max_x, vp_y + sy);
            }
        }
    }

    // Region contours
    if (cfg.show_contours) {
        for (auto& reg : pipe.regions) {
            if (reg.contour.size() < 2) continue;
            int si = reg.shape_index;
            if (si >= 0 && si < (int)shapes.size()) {
                Uint8 cr = (Uint8)(shapes[si].color[0] * 180);
                Uint8 cg = (Uint8)(shapes[si].color[1] * 180);
                Uint8 cb = (Uint8)(shapes[si].color[2] * 180);
                SDL_SetRenderDrawColor(renderer, cr, cg, cb, 180);
            } else {
                SDL_SetRenderDrawColor(renderer, 100, 100, 100, 180);
            }

            for (size_t i = 0; i < reg.contour.size(); i++) {
                size_t j = (i + 1) % reg.contour.size();
                SDL_RenderDrawLine(renderer,
                    vp_x + (int)reg.contour[i].x, vp_y + (int)reg.contour[i].y,
                    vp_x + (int)reg.contour[j].x, vp_y + (int)reg.contour[j].y);
            }
        }
    }

    // Bounding boxes
    if (cfg.show_bbox) {
        SDL_SetRenderDrawColor(renderer, 80, 80, 80, 120);
        for (auto& reg : pipe.regions) {
            if (reg.contour.empty()) continue;
            float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
            for (auto& p : reg.contour) {
                if (p.x < minx) minx = p.x; if (p.x > maxx) maxx = p.x;
                if (p.y < miny) miny = p.y; if (p.y > maxy) maxy = p.y;
            }
            SDL_Rect bb = {vp_x + (int)minx - 2, vp_y + (int)miny - 2,
                           (int)(maxx - minx) + 4, (int)(maxy - miny) + 4};
            SDL_RenderDrawRect(renderer, &bb);
        }
    }

    // Centroids
    if (cfg.show_centroids) {
        SDL_SetRenderDrawColor(renderer, 255, 255, 0, 200);
        for (auto& reg : pipe.regions) {
            int cx = vp_x + (int)reg.centroid.x;
            int cy = vp_y + (int)reg.centroid.y;
            SDL_RenderDrawLine(renderer, cx - 5, cy, cx + 5, cy);
            SDL_RenderDrawLine(renderer, cx, cy - 5, cx, cy + 5);
        }
    }

    // Trajectory trails
    if (cfg.show_trails) {
        for (auto& [pid, pt] : pipe.points) {
            Color3 col = get_point_display_color(pt, pipe, cfg);
            int len = std::min(pt.trail_count, cfg.trail_length);
            for (int i = 1; i < len; i++) {
                int idx0 = (pt.trail_head - i - 1 + PersistentPoint::MAX_TRAIL) % PersistentPoint::MAX_TRAIL;
                int idx1 = (pt.trail_head - i + PersistentPoint::MAX_TRAIL) % PersistentPoint::MAX_TRAIL;
                float alpha = cfg.trail_alpha * (1.0f - (float)i / len);
                SDL_SetRenderDrawColor(renderer,
                    (Uint8)(col.r * 255), (Uint8)(col.g * 255), (Uint8)(col.b * 255),
                    (Uint8)(alpha * 255));
                SDL_RenderDrawLine(renderer,
                    vp_x + (int)pt.trail[idx1].x, vp_y + (int)pt.trail[idx1].y,
                    vp_x + (int)pt.trail[idx0].x, vp_y + (int)pt.trail[idx0].y);
            }
        }
    }

    // Points (main render)
    int radius = std::max(1, (int)(cfg.point_size * 0.5f));
    for (auto& [pid, pt] : pipe.points) {
        Color3 col = get_point_display_color(pt, pipe, cfg);
        SDL_SetRenderDrawColor(renderer, col.r8(), col.g8(), col.b8(), 255);
        int px = vp_x + (int)pt.position.x;
        int py = vp_y + (int)pt.position.y;
        if (radius <= 2) {
            SDL_Rect r = {px - radius, py - radius, radius * 2 + 1, radius * 2 + 1};
            SDL_RenderFillRect(renderer, &r);
        } else {
            SDL_RenderFillCircle(renderer, px, py, radius);
        }
    }

    // Velocity vectors
    if (cfg.show_velocity) {
        for (auto& [pid, pt] : pipe.points) {
            if (pt.velocity.length_sq() < 0.01f) continue;
            SDL_SetRenderDrawColor(renderer, 255, 200, 50, 150);
            int px = vp_x + (int)pt.position.x;
            int py = vp_y + (int)pt.position.y;
            int ex = px + (int)(pt.velocity.x * cfg.velocity_scale);
            int ey = py + (int)(pt.velocity.y * cfg.velocity_scale);
            SDL_RenderDrawLine(renderer, px, py, ex, ey);
        }
    }

    SDL_RenderSetClipRect(renderer, nullptr);
}

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 8: IMGUI INTERFACE
// ═══════════════════════════════════════════════════════════════════════════════

void render_ui(PipelineConfig& cfg, Pipeline& pipe, std::vector<DemoShape>& shapes,
               bool& force_reinit, int vp_w, int vp_h,
               float fps, float* point_history, int history_offset)
{
    // ── Playback ──
    if (ImGui::CollapsingHeader("Playback", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Playing", &cfg.playing);
        ImGui::SameLine();
        if (ImGui::Button("Step")) {
            cfg.playing = false;
            pipeline_step(pipe, shapes, cfg, 1.0f / cfg.sim_rate);
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset")) {
            pipe.reset();
            force_reinit = true;
        }

        ImGui::SliderFloat("Speed", &cfg.speed, 0.05f, 5.0f, "%.2fx");
        ImGui::SliderFloat("Sim Rate", &cfg.sim_rate, 5.0f, 120.0f, "%.0f Hz");
        ImGui::Text("Frame: %d   Time: %.1fs", pipe.frame_count, pipe.sim_time);
    }

    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();

    // ── Point System ──
    if (ImGui::CollapsingHeader("Point System", ImGuiTreeNodeFlags_DefaultOpen)) {
        float old_spacing = cfg.point_spacing;
        ImGui::SliderFloat("Spacing", &cfg.point_spacing, 3.0f, 60.0f, "%.1f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Distance between drone points on contours");

        ImGui::SliderInt("Min Pts/Region", &cfg.min_points_per_rgn, 2, 20);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Minimum number of points per region");

        if (fabsf(old_spacing - cfg.point_spacing) > 0.5f) force_reinit = true;

        if (ImGui::Button("Repopulate Points")) force_reinit = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Reinitialize all points from current contours");

        ImGui::Text("Total Points: %d", (int)pipe.points.size());
    }

    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();

    // ── Change Detection ──
    if (ImGui::CollapsingHeader("Change Detection")) {
        ImGui::SliderFloat("Static Threshold", &cfg.static_threshold, 0.01f, 5.0f, "%.2f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Centroid movement below this = consider static");

        ImGui::SliderFloat("Shape Static", &cfg.shape_static_thresh, 0.1f, 10.0f, "%.1f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Shape difference below this = STATIC");

        ImGui::SliderFloat("Shape Moving", &cfg.shape_moving_thresh, 1.0f, 30.0f, "%.1f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Shape diff below this = MOVING, above = DEFORMING");
    }

    // ── Motion ──
    if (ImGui::CollapsingHeader("Motion")) {
        ImGui::SliderFloat("Smoothing Alpha", &cfg.smoothing_alpha, 0.01f, 1.0f, "%.2f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Velocity smoothing (1.0 = instant, 0.01 = very smooth)");

        ImGui::SliderFloat("Max Velocity", &cfg.max_velocity, 5.0f, 200.0f, "%.0f px/step");
    }

    // ── Constraints ──
    if (ImGui::CollapsingHeader("Constraints")) {
        ImGui::SliderFloat("Min Distance", &cfg.min_point_distance, 1.0f, 20.0f, "%.1f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Minimum distance between drone points");

        ImGui::SliderFloat("Deform Blend", &cfg.deform_blend, 0.01f, 1.0f, "%.2f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("How fast points snap to deformed contours");

        ImGui::SliderFloat("Max Gap", &cfg.max_gap_distance, 10.0f, 80.0f, "%.0f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Insert new point if gap exceeds this");
    }

    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();

    // ── Demo Shapes ──
    if (ImGui::CollapsingHeader("Demo Shapes", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* type_names[]  = {"Rectangle", "Circle", "Triangle", "Star", "Polygon"};
        const char* anim_names[]  = {"None", "Translate", "Wobble", "Pulse", "Rotate", "Appear"};

        for (int i = 0; i < (int)shapes.size(); i++) {
            auto& s = shapes[i];
            ImGui::PushID(i);

            bool open = ImGui::TreeNode(s.name);
            ImGui::SameLine(ImGui::GetContentRegionAvail().x - 30);
            ImGui::Checkbox("##en", &s.enabled);

            if (open) {
                ImGui::Combo("Type", (int*)&s.type, type_names, 5);
                ImGui::Combo("Animation", (int*)&s.anim, anim_names, 6);

                ImGui::SliderFloat("X", &s.cx, 20.0f, (float)vp_w - 20.0f, "%.0f");
                ImGui::SliderFloat("Y", &s.cy, 20.0f, (float)vp_h - 20.0f, "%.0f");
                ImGui::SliderFloat("Size", &s.size, 20.0f, 300.0f, "%.0f");
                ImGui::ColorEdit3("Color", s.color);

                if (s.type == DemoShape::POLYGON)
                    ImGui::SliderInt("Sides", &s.sides, 3, 12);
                if (s.type == DemoShape::STAR)
                    ImGui::SliderFloat("Inner Ratio", &s.inner_ratio, 0.1f, 0.9f, "%.2f");

                if (s.anim != DemoShape::ANIM_NONE) {
                    ImGui::SliderFloat("Anim Speed", &s.anim_speed, 0.1f, 5.0f, "%.1f");
                    ImGui::SliderFloat("Amplitude", &s.anim_amplitude, 5.0f, 250.0f, "%.0f");
                }
                if (s.anim == DemoShape::ANIM_TRANSLATE)
                    ImGui::SliderFloat("Direction", &s.anim_angle, 0.0f, 360.0f, "%.0f deg");
                if (s.anim == DemoShape::ANIM_APPEAR)
                    ImGui::SliderFloat("Appear After", &s.appear_after, 0.0f, 10.0f, "%.1fs");

                ImGui::TreePop();
            }
            ImGui::PopID();
        }

        ImGui::Spacing();
        if (ImGui::Button("Add Shape") && shapes.size() < 20) {
            DemoShape ns;
            snprintf(ns.name, sizeof(ns.name), "Shape %d", (int)shapes.size() + 1);
            ns.cx = 400; ns.cy = 300; ns.size = 60;
            ns.type = DemoShape::POLYGON; ns.sides = 5;
            ns.anim = DemoShape::ANIM_NONE;
            ns.color[0] = 0.7f; ns.color[1] = 0.7f; ns.color[2] = 0.7f;
            shapes.push_back(ns);
        }
        if (shapes.size() > 1) {
            ImGui::SameLine();
            if (ImGui::Button("Remove Last")) {
                // Remove points belonging to last shape
                int last_si = (int)shapes.size() - 1;
                for (auto& r : pipe.regions) {
                    if (r.shape_index == last_si) {
                        std::vector<int> to_del;
                        for (auto& [pid, pt] : pipe.points)
                            if (pt.region_id == r.id) to_del.push_back(pid);
                        for (int pid : to_del) pipe.points.erase(pid);
                    }
                }
                shapes.pop_back();
            }
        }
    }

    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();

    // ── Visualization ──
    if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* color_modes[] = {"Shape Color", "Region Coded", "State Coded", "Velocity Map"};
        ImGui::Combo("Color Mode", &cfg.color_mode, color_modes, 4);
        ImGui::SliderFloat("Point Size", &cfg.point_size, 1.0f, 16.0f, "%.1f");
        ImGui::SliderFloat("Background", &cfg.bg_brightness, 0.0f, 0.3f, "%.2f");
        ImGui::Spacing();
        ImGui::Checkbox("Contours", &cfg.show_contours);
        ImGui::SameLine();
        ImGui::Checkbox("Fills", &cfg.show_fills);
        if (cfg.show_fills)
            ImGui::SliderFloat("Fill Alpha", &cfg.fill_alpha, 0.02f, 0.5f, "%.2f");
        ImGui::Checkbox("Centroids", &cfg.show_centroids);
        ImGui::SameLine();
        ImGui::Checkbox("BBoxes", &cfg.show_bbox);
        ImGui::Checkbox("Velocity", &cfg.show_velocity);
        if (cfg.show_velocity)
            ImGui::SliderFloat("Vel Scale", &cfg.velocity_scale, 0.5f, 10.0f, "%.1f");
        ImGui::Checkbox("Trails", &cfg.show_trails);
        if (cfg.show_trails) {
            ImGui::SliderInt("Trail Len", &cfg.trail_length, 2, PersistentPoint::MAX_TRAIL);
            ImGui::SliderFloat("Trail Alpha", &cfg.trail_alpha, 0.05f, 1.0f, "%.2f");
        }
        ImGui::Checkbox("Grid", &cfg.show_grid);
        if (cfg.show_grid)
            ImGui::SliderFloat("Grid Size", &cfg.grid_spacing, 10.0f, 100.0f, "%.0f");
    }

    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();

    // ── Statistics ──
    if (ImGui::CollapsingHeader("Statistics", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("FPS: %.1f", fps);
        ImGui::Text("Points: %d   Regions: %d", (int)pipe.points.size(), (int)pipe.regions.size());

        // State breakdown with colored indicators
        auto draw_stat = [](const char* label, int count, ImVec4 col) {
            ImGui::TextColored(col, "%s", "\xe2\x96\x88"); // Unicode block character
            ImGui::SameLine();
            ImGui::Text("%s: %d", label, count);
        };
        draw_stat("STATIC",       pipe.stat_static,       state_color(RegionState::STATIC));
        ImGui::SameLine(0, 15);
        draw_stat("MOVING",       pipe.stat_moving,       state_color(RegionState::MOVING));
        draw_stat("DEFORMING",    pipe.stat_deforming,    state_color(RegionState::DEFORMING));
        ImGui::SameLine(0, 15);
        draw_stat("NEW",          pipe.stat_new,          state_color(RegionState::NEW));

        // Point count history graph
        ImGui::Spacing();
        ImGui::PlotLines("##pts", point_history, 120, history_offset, "Point Count",
                          0, (float)(pipe.next_point_id + 50),
                          ImVec2(ImGui::GetContentRegionAvail().x, 50));

        // Per-region details
        if (ImGui::TreeNode("Region Details")) {
            for (auto& reg : pipe.regions) {
                int pt_count = 0;
                for (auto& [pid, pt] : pipe.points)
                    if (pt.region_id == reg.id) pt_count++;
                ImGui::TextColored(state_color(reg.state),
                    "R%d [%s] pts:%d area:%.0f diff:%.2f",
                    reg.id, state_name(reg.state), pt_count, reg.area, reg.shape_diff);
            }
            ImGui::TreePop();
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 9: MOUSE INTERACTION
// ═══════════════════════════════════════════════════════════════════════════════

struct MouseDrag {
    bool active = false;
    int shape_idx = -1;
    float offset_x = 0, offset_y = 0;
};

int find_nearest_shape(const std::vector<DemoShape>& shapes, float mx, float my, float max_dist) {
    int best = -1;
    float best_d = max_dist;
    for (int i = 0; i < (int)shapes.size(); i++) {
        if (!shapes[i].enabled) continue;
        float dx = mx - (shapes[i].cx + shapes[i].drag_offset_x);
        float dy = my - (shapes[i].cy + shapes[i].drag_offset_y);
        float d = sqrtf(dx * dx + dy * dy);
        if (d < best_d) { best_d = d; best = i; }
    }
    return best;
}

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION 10: MAIN
// ═══════════════════════════════════════════════════════════════════════════════

int main(int, char**) {
    // ── SDL Init ──
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        printf("SDL_Init Error: %s\n", SDL_GetError());
        return 1;
    }

    int WINDOW_W = 1400, WINDOW_H = 800;
    int PANEL_W = 380;

    SDL_Window* window = SDL_CreateWindow(
        "Drone Light Show Pipeline",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        WINDOW_W, WINDOW_H,
        SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE
    );
    if (!window) {
        printf("SDL_CreateWindow Error: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    SDL_Renderer* renderer = SDL_CreateRenderer(window, -1,
        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!renderer) {
        printf("SDL_CreateRenderer Error: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);

    // ── ImGui Init ──
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 0.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 2.0f;
    style.FramePadding = ImVec2(6, 3);
    style.ItemSpacing = ImVec2(6, 4);
    style.ScrollbarSize = 12;

    ImGui_ImplSDL2_InitForSDLRenderer(window, renderer);
    ImGui_ImplSDLRenderer2_Init(renderer);

    // ── Pipeline & Config ──
    PipelineConfig cfg;
    Pipeline pipe;

    // ── Demo Shapes ──
    std::vector<DemoShape> shapes;

    {
        DemoShape s; memset(&s, 0, sizeof(s));
        strcpy(s.name, "Static Square");
        s.enabled = true; s.type = DemoShape::RECT; s.anim = DemoShape::ANIM_NONE;
        s.cx = 130; s.cy = 180; s.size = 110;
        s.color[0] = 1.0f; s.color[1] = 0.65f; s.color[2] = 0.15f;
        shapes.push_back(s);
    }
    {
        DemoShape s; memset(&s, 0, sizeof(s));
        strcpy(s.name, "Moving Circle");
        s.enabled = true; s.type = DemoShape::CIRCLE; s.anim = DemoShape::ANIM_TRANSLATE;
        s.cx = 500; s.cy = 350; s.size = 120;
        s.color[0] = 0.2f; s.color[1] = 0.75f; s.color[2] = 1.0f;
        s.anim_speed = 0.8f; s.anim_amplitude = 150.0f; s.anim_angle = 0.0f;
        shapes.push_back(s);
    }
    {
        DemoShape s; memset(&s, 0, sizeof(s));
        strcpy(s.name, "Wobble Triangle");
        s.enabled = true; s.type = DemoShape::TRIANGLE; s.anim = DemoShape::ANIM_WOBBLE;
        s.cx = 400; s.cy = 140; s.size = 120;
        s.color[0] = 0.2f; s.color[1] = 1.0f; s.color[2] = 0.45f;
        s.anim_speed = 1.2f; s.anim_amplitude = 60.0f;
        shapes.push_back(s);
    }
    {
        DemoShape s; memset(&s, 0, sizeof(s));
        strcpy(s.name, "Appearing Star");
        s.enabled = true; s.type = DemoShape::STAR; s.anim = DemoShape::ANIM_APPEAR;
        s.cx = 750; s.cy = 200; s.size = 90;
        s.color[0] = 1.0f; s.color[1] = 0.9f; s.color[2] = 0.2f;
        s.inner_ratio = 0.45f;
        s.appear_after = 2.0f;
        shapes.push_back(s);
    }
    {
        DemoShape s; memset(&s, 0, sizeof(s));
        strcpy(s.name, "Rotating Hex");
        s.enabled = true; s.type = DemoShape::POLYGON; s.anim = DemoShape::ANIM_ROTATE;
        s.cx = 700; s.cy = 450; s.size = 100;
        s.color[0] = 0.7f; s.color[1] = 0.35f; s.color[2] = 1.0f;
        s.sides = 6; s.anim_speed = 0.6f;
        shapes.push_back(s);
    }
    {
        DemoShape s; memset(&s, 0, sizeof(s));
        strcpy(s.name, "Pulsing Pentagon");
        s.enabled = true; s.type = DemoShape::POLYGON; s.anim = DemoShape::ANIM_PULSE;
        s.cx = 250; s.cy = 450; s.size = 80;
        s.color[0] = 1.0f; s.color[1] = 0.35f; s.color[2] = 0.65f;
        s.sides = 5; s.anim_speed = 1.0f; s.anim_amplitude = 80.0f;
        shapes.push_back(s);
    }

    // ── Timing ──
    Uint64 freq = SDL_GetPerformanceFrequency();
    Uint64 last_time = SDL_GetPerformanceCounter();
    float time_accum = 0;
    float fps = 60.0f;
    float fps_accum = 0;
    int fps_frames = 0;

    // Stats history
    float point_history[120] = {};
    int history_offset = 0;

    // Mouse
    MouseDrag mouse_drag;

    // ── Main Loop ──
    bool running = true;
    bool force_reinit = true; // Initialize on first frame

    while (running) {
        // ── Timing ──
        Uint64 now = SDL_GetPerformanceCounter();
        float dt = (float)(now - last_time) / (float)freq;
        last_time = now;
        dt = std::min(dt, 0.1f); // clamp delta

        fps_accum += dt;
        fps_frames++;
        if (fps_accum >= 0.5f) {
            fps = fps_frames / fps_accum;
            fps_accum = 0;
            fps_frames = 0;
        }

        // ── Events ──
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            ImGui_ImplSDL2_ProcessEvent(&event);
            if (event.type == SDL_QUIT) running = false;
            if (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_ESCAPE) running = false;

            // Mouse interaction on viewport (if ImGui doesn't want it)
            if (!io.WantCaptureMouse) {
                int vp_w = WINDOW_W - PANEL_W;
                if (event.type == SDL_MOUSEBUTTONDOWN && event.button.button == SDL_BUTTON_LEFT) {
                    int mx = event.button.x, my = event.button.y;
                    if (mx < vp_w) {
                        int si = find_nearest_shape(shapes, (float)mx, (float)my, 100.0f);
                        if (si >= 0) {
                            mouse_drag.active = true;
                            mouse_drag.shape_idx = si;
                            mouse_drag.offset_x = (float)mx - (shapes[si].cx + shapes[si].drag_offset_x);
                            mouse_drag.offset_y = (float)my - (shapes[si].cy + shapes[si].drag_offset_y);
                        }
                    }
                }
                if (event.type == SDL_MOUSEBUTTONUP && event.button.button == SDL_BUTTON_LEFT) {
                    mouse_drag.active = false;
                }
                if (event.type == SDL_MOUSEMOTION && mouse_drag.active) {
                    int si = mouse_drag.shape_idx;
                    if (si >= 0 && si < (int)shapes.size()) {
                        shapes[si].drag_offset_x = (float)event.motion.x - shapes[si].cx - mouse_drag.offset_x;
                        shapes[si].drag_offset_y = (float)event.motion.y - shapes[si].cy - mouse_drag.offset_y;
                    }
                }
            }
        }

        // ── Window size ──
        SDL_GetWindowSize(window, &WINDOW_W, &WINDOW_H);
        int vp_w = WINDOW_W - PANEL_W;
        int vp_h = WINDOW_H;

        // ── Force reinitialize ──
        if (force_reinit) {
            pipe.reset();
            force_reinit = false;
            // Run one step to initialize
            pipeline_step(pipe, shapes, cfg, 0.0f);
        }

        // ── Simulation ──
        if (cfg.playing) {
            float sim_dt = 1.0f / cfg.sim_rate;
            time_accum += dt * cfg.speed;
            int max_steps = 4; // prevent spiral of death
            while (time_accum >= sim_dt && max_steps > 0) {
                pipeline_step(pipe, shapes, cfg, sim_dt);
                time_accum -= sim_dt;
                max_steps--;
            }
            if (max_steps == 0) time_accum = 0; // drop remaining
        }

        // Update stats history
        point_history[history_offset] = (float)pipe.points.size();
        history_offset = (history_offset + 1) % 120;

        // ── Render ──
        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);

        // ImGui frame
        ImGui_ImplSDLRenderer2_NewFrame();
        ImGui_ImplSDL2_NewFrame();
        ImGui::NewFrame();

        // Panel
        ImGui::SetNextWindowPos(ImVec2((float)vp_w, 0));
        ImGui::SetNextWindowSize(ImVec2((float)PANEL_W, (float)WINDOW_H));
        ImGui::Begin("Controls", nullptr,
            ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar);

        ImGui::TextColored(ImVec4(0.6f, 0.8f, 1.0f, 1.0f), "DRONE LIGHT SHOW");
        ImGui::SameLine();
        ImGui::TextDisabled("(?)");
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            ImGui::Text("Region-locked, change-aware pipeline.");
            ImGui::Text("Drag shapes in the viewport with the mouse.");
            ImGui::Text("All parameters are adjustable in real time.");
            ImGui::EndTooltip();
        }
        ImGui::Separator();
        ImGui::Spacing();

        render_ui(cfg, pipe, shapes, force_reinit, vp_w, vp_h,
                  fps, point_history, history_offset);

        ImGui::End();

        // Viewport rendering
        render_viewport(renderer, pipe, cfg, shapes, 0, 0, vp_w, vp_h);

        // Viewport border
        SDL_SetRenderDrawColor(renderer, 50, 50, 50, 255);
        SDL_RenderDrawLine(renderer, vp_w, 0, vp_w, WINDOW_H);

        // ImGui render
        ImGui::Render();
        ImGui_ImplSDLRenderer2_RenderDrawData(ImGui::GetDrawData(), renderer);

        SDL_RenderPresent(renderer);
    }

    // ── Cleanup ──
    ImGui_ImplSDLRenderer2_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();

    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
