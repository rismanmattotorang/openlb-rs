// SPDX-License-Identifier: GPL-3.0-or-later
// Volume, surfaces and lines. The volume follows `olb_view::cast` step by step.

struct View {
    matrix: mat4x4f,
    eye: vec4f,
    forward: vec4f,
    right: vec4f,
    up: vec4f,
    low: vec4f,      // shown part of the box
    high: vec4f,
    half: vec4f,     // half the edges of the box; w: distance of two points
    texels: vec4f,   // size of the texture; w: points per texel
    data: vec4f,     // value at 0 in the texture, width; first colour, 1 / width of the colours
    shade: vec4f,    // density, samples per distance, aspect, width of lines in pixels
    size: vec4f,     // width and height of the picture
    table: array<vec4f, 256>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var field: texture_3d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(1) @binding(0) var distances: texture_2d<f32>;

const REST = 0.01;
const NEAR = 0.01;
const FAR = 1e9;

// x: value, y: 1 in the fluid and 0 in solids and outside
fn sample_field(p: vec3f) -> vec2f {
    let r = (p + view.half.xyz) / view.half.w;
    let s = textureSampleLevel(field, linear, (r / view.texels.w + 0.5) / view.texels.xyz, 0.0).rg;
    if s.g < 0.5 {
        return vec2f(0.0);
    }
    return vec2f(s.r / s.g * view.data.y + view.data.x, 1.0);
}

fn entry(v: f32, first: f32, per: f32) -> u32 {
    return min(u32(clamp((v - first) * per, 0.0, 1.0) * 256.0), 255u);
}

// The bytes leave the GPU as blue, green, red.
fn pixel(color: vec3f, alpha: f32) -> vec4f {
    return vec4f(color.bgr, alpha);
}

struct Solid {
    @location(0) color: vec4f,
    @location(1) distance: f32,
}

// ---- volume ----------------------------------------------------------------------------------

struct Screen {
    @builtin(position) position: vec4f,
    @location(0) at: vec2f,
}

@vertex
fn screen(@builtin(vertex_index) k: u32) -> Screen {
    let at = vec2f(f32(k & 1u) * 4.0 - 1.0, f32(k >> 1u) * 4.0 - 1.0);
    return Screen(vec4f(at, 0.0, 1.0), at);
}

@fragment
fn volume(in: Screen) -> @location(0) vec4f {
    let ray = normalize(
        view.forward.xyz + in.at.x * view.shade.z * view.right.xyz + in.at.y * view.up.xyz
    );
    let eye = view.eye.xyz;
    let safe = select(ray, vec3f(1e-9), abs(ray) < vec3f(1e-9));
    let a = (view.low.xyz - eye) / safe;
    let b = (view.high.xyz - eye) / safe;
    let near = min(a, b);
    let far = max(a, b);
    let t0 = max(max(near.x, near.y), max(near.z, 0.0));
    let front = textureLoad(distances, vec2i(in.position.xy), 0).r;
    let t1 = min(min(min(far.x, far.y), far.z), front);
    if t1 <= t0 {
        return vec4f(0.0);
    }
    let n = max(ceil((t1 - t0) / view.half.w * view.shade.y), 1.0);
    let step = (t1 - t0) / n;
    var color = vec3f(0.0);
    var through = 1.0;
    for (var k = 0u; k < min(u32(n), 16384u); k++) {
        let s = sample_field(eye + (t0 + (f32(k) + 0.5) * step) * ray);
        if s.y == 0.0 {
            continue;
        }
        let c = view.table[entry(s.x, view.data.z, view.data.w)];
        let alpha = 1.0 - pow(1.0 - min(c.a * view.shade.x, 0.999), step / view.half.w);
        color += through * alpha * c.rgb;
        through *= 1.0 - alpha;
        if through < REST {
            break;
        }
    }
    return pixel(color, 1.0 - through);
}

// ---- surfaces --------------------------------------------------------------------------------

struct Surface {
    @builtin(position) position: vec4f,
    @location(0) place: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec3f,
}

fn is_clipped(p: vec3f) -> bool {
    return any(p < view.low.xyz - 1e-4) || any(p > view.high.xyz + 1e-4);
}

@vertex
fn surface_corner(
    @location(0) place: vec3f, @location(1) normal: vec3f, @location(2) color: vec3f,
) -> Surface {
    return Surface(view.matrix * vec4f(place, 1.0), place, normal, color);
}

@fragment
fn surface(in: Surface) -> Solid {
    if is_clipped(in.place) {
        discard;
    }
    let to = in.place - view.eye.xyz;
    var light = 1.0;
    if dot(in.normal, in.normal) > 1e-6 {
        // lit from the camera, on both sides
        light = 0.25 + 0.75 * abs(dot(normalize(in.normal), normalize(to)));
    }
    return Solid(pixel(in.color * light, 1.0), length(to));
}

fn corner(k: u32) -> vec2f {
    return vec2f(f32(k == 1u || k == 2u || k == 4u), f32(k == 2u || k == 4u || k == 5u));
}

// ---- lines -----------------------------------------------------------------------------------

struct Line {
    @builtin(position) position: vec4f,
    @location(0) place: vec3f,
    @location(1) color: vec3f,
}

@vertex
fn line_corner(
    @builtin(vertex_index) k: u32,
    @location(0) start: vec3f, @location(1) start_color: vec3f,
    @location(2) to: vec3f, @location(3) to_color: vec3f,
) -> Line {
    let c = corner(k);
    var ends = array(start, to);
    var colors = array(start_color, to_color);
    var clip = array(view.matrix * vec4f(start, 1.0), view.matrix * vec4f(to, 1.0));
    if clip[0].w < NEAR && clip[1].w < NEAR {
        return Line(vec4f(0.0, 0.0, -1.0, 1.0), vec3f(0.0), vec3f(0.0));
    }
    // a piece that goes behind the camera ends in front of it
    for (var e = 0u; e < 2u; e++) {
        if clip[e].w < NEAR {
            let t = (NEAR - clip[e].w) / (clip[1u - e].w - clip[e].w);
            clip[e] = mix(clip[e], clip[1u - e], t);
            ends[e] = mix(ends[e], ends[1u - e], t);
            colors[e] = mix(colors[e], colors[1u - e], t);
        }
    }
    let size = view.size.xy;
    let along = (clip[1].xy / clip[1].w - clip[0].xy / clip[0].w) * size;
    let l = length(along);
    let side = select(vec2f(0.0, 1.0), vec2f(-along.y, along.x) / l, l > 1e-6);
    let e = u32(c.x);
    var position = clip[e];
    position += vec4f(side * (2.0 * c.y - 1.0) * view.shade.w / size * position.w, 0.0, 0.0);
    return Line(position, ends[e], colors[e]);
}

@fragment
fn line(in: Line) -> Solid {
    if is_clipped(in.place) {
        discard;
    }
    return Solid(pixel(in.color, 1.0), length(in.place - view.eye.xyz));
}
