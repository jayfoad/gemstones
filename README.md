# gemstones

A standalone real-time Vulkan ray tracing demo: cut gemstones on a dark stone table, lit by
studio spotlights and softboxes. It runs by itself, with the camera, the lights and the stones
all moving slowly; there is nothing to control.

![Screenshot](screenshot.png)

## What it shows

- **Dispersion ("fire")**: each camera ray entering a gem is split into wavelength bands, each
  refracted by its own index of refraction and followed through the stone's internal
  reflections.
- **Spectral caustics**: about 0.9 million photons per frame are traced from the lights through
  the gems onto the table, where they form coloured patterns of light inside the shadows.
- **Light in the air**: the photons that draw the caustics also record their flight in a 3D
  grid, which is ray-marched for every pixel. A narrow beam of white light plays over the
  centre diamond, and a thin haze shows where it goes: reflected off the facets, and refracted
  out of the stone as faint fans of colour. A layer of fog lying on the table, like the smoke
  from dry ice, catches the light the other stones throw down around themselves. The beam
  fades out for a while every minute or so.
- **Coloured absorption** in the body of each stone, including a pleochroic one whose colour
  depends on the direction of view.
- **Reflections** of the gems in the polished table and gold, soft ray-traced shadows, a subtle
  depth of field, bloom and star glare on the brightest glints.

- **Exact curved surfaces**: the gold rings, the pedestal under the centre diamond and the rim
  of the table are not tessellated. The acceleration structure holds only boxes around pieces
  of them, and an intersection shader finds where a ray meets the true surface inside, in
  closed form: quadratics for the rings and the rim, quartics for the pedestal, whose halo is
  a torus and whose bent, tapering legs are pieces of Dupin cyclides. Their outlines and
  reflections stay smooth however closely the camera looks.

Everything is generated procedurally at start-up. The gems (round brilliant, emerald, Asscher,
cushion, trillion, marquise and radiant cuts) and the flat top of the table are triangles, which
is exactly what they are.

## Requirements

- A GPU and driver with `VK_KHR_ray_tracing_pipeline`, `VK_KHR_acceleration_structure` and
  `VK_KHR_ray_query` (Vulkan 1.3)
- CMake 3.20 or later, a C++20 compiler, Ninja (or another CMake generator)
- Vulkan headers and loader, GLFW 3, GLM, and `glslc` to compile the shaders

Developed and tuned on an AMD Radeon RX 9070 XT under Linux, where it holds 60 FPS.

## Build and run

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
./build/gemstones
```

Press Esc or Q to quit.

| Option | Effect |
| --- | --- |
| `--fullscreen` | Borderless fullscreen on the primary monitor |
| `--width W`, `--height H` | Window size (default 1600x900) |
| `--render-scale S` | Internal resolution scale, 0.1 to 1 (default: automatic) |
| `--no-vsync` | Render as fast as possible instead of at the display rate |
| `--profile` | Print the average GPU time per pass on exit |
| `--frames N` | Exit after N frames |
| `--time-offset T` | Start the scene at T seconds |
| `--freeze` | Hold the scene still at the start time |
| `--screenshot PATH` | Save the last frame as a PPM image |
| `--validation` | Enable the Vulkan validation layers |
| `-v`, `--verbose` | Print the GPU, scene and frame statistics |

The scene is ray traced at up to 1600x900 and upscaled to larger windows, so that fullscreen on
a 4K display keeps the same frame rate. Use `--render-scale 1` to trace at full resolution.

## Layout

- `src/` – application, Vulkan setup, renderer, scene animation and gem geometry
- `shaders/` – path tracer (`raygen.rgen`), the curved surfaces (`analytic.glsl`,
  `intersection.rint`), photon tracing and caustic map (`caustic_trace.comp`,
  `caustic_resolve.comp`), temporal accumulation, bloom and tone mapping
