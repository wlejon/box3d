# box3d: Agent Instructions

## Role & Boundaries

`box3d` (`wlejon/box3d`) is the `bro` ecosystem fork of Erin Catto's C17 3D rigid-body physics engine. It is consumed directly by `bro` (`src/dynamics/`) via `box3d::box3d`.

- **Minimal upstream divergence**: keep diffs against upstream `erincatto/box3d` narrow, clean, and upstreamable.
- **No JS bindings here**: JavaScript bindings live in `bro`, not in `box3d`.
- **Leave upstream docs alone**: do not rewrite or reformat upstream `README.md`, `CONTRIBUTING.md`, or the Doxygen manual under `docs/`.

## Fork Additions

- **Differentiable physics** (`include/box3d/diff.h`, `src/diff.c`, `src/diff_backward.c`, `src/diff_state.c`, `test/test_diff_state.c`): active-set implicit KKT/LCP step capture (`b3DiffCaptureStep`), reverse-mode adjoint (`b3DiffBackwardStep`), dense analytical step Jacobian (`b3DiffStepJacobian`), and body motion-state save/restore (`b3DiffSaveWorldState`, `b3DiffRestoreWorldState`).
- **Joint spring caps**: `b3PrismaticJoint_SetMaxSpringForce` (`src/prismatic_joint.c`) and `b3SphericalJoint_SetMaxSpringTorque` (`src/spherical_joint.c`), with recording/replay support.
- **Input and replay hardening**: topology and bounds validation across hulls, GJK, broadphase, meshes, heightfields, snapshots, and replays (`test/test_adversarial.c`).
- **CI**: per-push triggers are disabled in `.github/workflows/build.yml` (`pull_request` and `workflow_dispatch` only).

## Build & Test

Requires CMake 3.22+, a C17 compiler for the library and unit tests, and a C++20 compiler if building `samples`. Pass `-DBOX3D_SAMPLES=OFF` for headless builds (samples require X11/OpenGL/GTK3 on Linux).

Unit tests are **not** registered with CTest; run the `test` binary directly. Static linkage (`-DBUILD_SHARED_LIBS=OFF`) is required for unit tests because they test internal headers under `src/`.

```bash
# Linux / macOS (Ninja, headless)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBOX3D_SAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build
./build/bin/test

# Windows (MSVC, headless)
cmake -B build -DBOX3D_SAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build --config RelWithDebInfo
.\build\bin\RelWithDebInfo\test.exe
```

## CMake Options & Targets

| Option / Target | Default / Type | Purpose |
|---|---|---|
| `BOX3D_SAMPLES` | `ON` (top-level) | Builds interactive sokol/ImGui `samples` app (`OFF` for headless) |
| `BOX3D_UNIT_TESTS` | `ON` (top-level) | Builds `test` executable (skipped if `BUILD_SHARED_LIBS=ON`) |
| `BOX3D_BENCHMARKS` | `OFF` (top-level) | Builds `benchmark` executable |
| `BOX3D_DOCS` | `OFF` (top-level) | Builds Doxygen manual under `docs/` |
| `BOX3D_VALIDATE` | `ON` (top-level) | Heavy runtime validation in Debug builds |
| `BOX3D_PROFILE` | `OFF` (top-level) | Enables Tracy profiling |
| `BOX3D_DOUBLE_PRECISION` | `OFF` | Enables double-precision coordinates (`PUBLIC` ABI define) |
| `BOX3D_DISABLE_SIMD` | `OFF` | Forces scalar math fallback |
| `BOX3D_SANITIZE` | `OFF` | Enables sanitizer (`BOX3D_SANITIZER_TYPE`: address/thread/undefined/memory) |
| `BOX3D_COMPILE_WARNING_AS_ERROR` | `OFF` | Treats compiler warnings as errors |
| `box3d` (`box3d::box3d`) | Static/Shared C17 lib | Core physics library (only depends on C runtime and `libm` on Unix) |
| `test` | C17 executable | Unit and determinism test suite (`./build/bin/test`) |

## Repository Layout

```
include/box3d/     Public C17 API headers (box3d.h, collision.h, types.h, math_functions.h, diff.h, ...)
src/               Core C17 implementation, SIMD backends (SSE2/AVX2/NEON/scalar), solver, diff
test/              Unit, adversarial, diff, and determinism tests (outputs to build/bin/test)
shared/            Shared helpers for tests, samples, and benchmarks
samples/           Interactive visual samples (sokol + ImGui)
benchmark/         Performance benchmarks
docs/              Upstream Doxygen manual (leave untouched)
```

## Load-Bearing Invariants

- **Cross-platform determinism**: preserve `-ffp-contract=off` (and `/clang:-ffp-contract=off` for `clang-cl`) and run `./build/bin/test` (including `test_determinism`) in both Debug and optimized (`RelWithDebInfo`) builds whenever touching solver, math, or collision code.
- **Public ABI symmetry**: `BOX3D_DOUBLE_PRECISION` and `BOX3D_DLL` are `PUBLIC` defines and mirrored in `src/box3d.pc.in`; keep CMake and pkg-config flags aligned.
- **File size & decomposition**: keep new bro-side files under 1,000 lines; avoid unnecessary refactoring of upstream files.
- **Ecosystem workflow**: edit sibling repos in `../<name>`, never under a consumer's `_deps/<name>-src/`. Ecosystem consumers track `main` via `cmake/bro_deps.cmake` (release tags lock commits via `cmake/bro_lock.cmake`).
