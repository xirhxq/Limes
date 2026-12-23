# Third-Party Notices

Una's original source code, documentation, research prose, benchmarks, and associated files are licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`)**; see [`LICENSE`](LICENSE).

`MITNC-1.0` does **not** alter, supersede, or restrict any upstream license covering the third-party software components or audio assets listed below. All upstream copyright notices, license texts, modification notices, and attributions remain in full force.

## Summary

| Component | Path in Repository | Version / Commit | License | Upstream |
| --- | --- | --- | --- | --- |
| QOCO | `cpp/third_party/qoco/` | `v0.3.2` (`598de4e1aeaa9c522b3bc5bb1a56f3d7287dc14f`) | BSD-3-Clause | <https://github.com/qoco-org/qoco> |
| QDLDL (bundled in QOCO) | `cpp/third_party/qoco/lib/qdldl/` | `0.1.7` | Apache-2.0 (modified) | <https://github.com/osqp/qdldl> |
| SuiteSparse AMD (bundled in QOCO) | `cpp/third_party/qoco/lib/amd/` | `3.3.2` | BSD-3-Clause | <https://github.com/DrTimothyAldenDavis/SuiteSparse> |
| SuiteSparse_config (bundled in QOCO) | `cpp/third_party/qoco/lib/amd/` | `7.7.0` | BSD-3-Clause | <https://github.com/DrTimothyAldenDavis/SuiteSparse> |
| VSCO 2 Community Edition (audio samples) | `film/v2/assets/orchestra.flac`, `film/v2/assets/orchestra.json` | commit `440300901dfe9275fd84e0b7763af1f8443ae62e` | CC0-1.0 | <https://github.com/sgossner/VSCO-2-CE> |

---

## 1. QOCO (Quadratic Objective Conic Optimizer)

- **Repository path:** `cpp/third_party/qoco/` (sparse checkout, statically linked as `qocostatic`)
- **Upstream:** <https://github.com/qoco-org/qoco>
- **Version / commit:** `v0.3.2`, commit `598de4e1aeaa9c522b3bc5bb1a56f3d7287dc14f` (2026-06-11)
- **Copyright:** `Copyright (c) 2024, Govind Chari` (`LICENSE`); individual source headers list `Copyright (c) 2024` or `2025, Govind M. Chari`.
- **License:** BSD 3-Clause License (`BSD-3-Clause`)
- **License text:** [`cpp/third_party/qoco/LICENSE`](cpp/third_party/qoco/LICENSE)
- **Notes:** Includes bundled `QDLDL` and `SuiteSparse AMD` / `SuiteSparse_config` listed below. Upstream README requests citing Chari & Açıkmeşe (2026), *Mathematical Programming Computation*, doi:10.1007/s12532-026-00311-8 (see [`cpp/third_party/qoco/README.md`](cpp/third_party/qoco/README.md)).

## 2. QDLDL (bundled within QOCO)

- **Repository path:** `cpp/third_party/qoco/lib/qdldl/`
- **Upstream:** <https://github.com/osqp/qdldl>
- **Version:** `0.1.7` (2023-04-04, per `cpp/third_party/qoco/lib/qdldl/CMakeLists.txt` and `CHANGELOG.md`)
- **Copyright:**
  - `include/qdldl.h`: `Copyright 2018, Paul Goulart, Bartolomeo Stellato, Goran Banjac, Ian McInerney, The OSQP developers`
  - `src/qdldl.c`: `Copyright 2018, Paul Goulart, Bartolomeo Stellato, Goran Banjac, The OSQP developers`
- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **License text:** [`cpp/third_party/qoco/lib/qdldl/LICENSE`](cpp/third_party/qoco/lib/qdldl/LICENSE)
- **Modification notice (Apache-2.0 §4(b)):** Both `cpp/third_party/qoco/lib/qdldl/include/qdldl.h` and `cpp/third_party/qoco/lib/qdldl/src/qdldl.c` carry the upstream vendor notice:
  > `/* MODIFIED BY GOVIND CHARI. DYNAMIC REGULARIZATION ADDED. */`

## 3. SuiteSparse AMD and SuiteSparse_config (bundled within QOCO)

- **Repository path:** `cpp/third_party/qoco/lib/amd/`
- **Upstream:** SuiteSparse (`AMD` and `SuiteSparse_config`, as bundled in QOCO `v0.3.2`)
- **Versions (from headers):**
  - `AMD` `3.3.2` (`cpp/third_party/qoco/lib/amd/amd.h`, lines 345–347)
  - `SuiteSparse_config` `7.7.0` (`cpp/third_party/qoco/lib/amd/SuiteSparse_config.h`, lines 411–413)
- **Copyright:**
  - `AMD`: `Copyright (c) 1996-2024, Timothy A. Davis, Patrick R. Amestoy, and Iain S. Duff` (`amd.h`; implementation/internal files carry `1996-2022` or `1996-2023`). `amd_2.c` additionally states `Copyright (C) 2004 by Timothy A. Davis, Patrick Amestoy, Iain S. Duff, John K. Reid`.
  - `SuiteSparse_config`: `Copyright (c) 2012-2023, Timothy A. Davis` (`SuiteSparse_config.h`, `SuiteSparse_config.c`).
- **License:** BSD 3-Clause License (`SPDX-License-Identifier: BSD-3-clause` in every source/header file under `cpp/third_party/qoco/lib/amd/`).
- **Notice paths:** Header notices in `cpp/third_party/qoco/lib/amd/*.h` and `cpp/third_party/qoco/lib/amd/*.c`. QOCO's vendored `lib/amd/` snapshot does not ship a separate standalone `LICENSE` file; see upstream SuiteSparse for the full license file.

## 4. VSCO 2 Community Edition (Film Audio Samples)

- **Repository paths:** `film/v2/assets/orchestra.flac` and `film/v2/assets/orchestra.json` (shared by `film/v2/` and `film/una/`)
- **Upstream:** <https://github.com/sgossner/VSCO-2-CE/tree/440300901dfe9275fd84e0b7763af1f8443ae62e>
- **Commit:** `440300901dfe9275fd84e0b7763af1f8443ae62e` (2020-08-05)
- **Attribution:** Sam Gossner and Simon Dalzell; sample editing contributions by Elan Hickler / Soundemote (per [`film/v2/README.md`](film/v2/README.md) and [`film/una/README.md`](film/una/README.md)).
- **License:** Creative Commons Zero v1.0 Universal (`CC0-1.0`)
- **License text:** <https://github.com/sgossner/VSCO-2-CE/blob/440300901dfe9275fd84e0b7763af1f8443ae62e/LICENSE>
- **Asset provenance:** `film/v2/assets/orchestra.flac` (44.1 kHz, stereo, 16,646,215 frames, SHA-256 `6f1605adad7e996e37258245c125eb71d0c8ff9f5d0ff4fd0aa91a82f62d80e0`) stores 73 trimmed solo samples with trailing silence removed. Per-sample upstream paths, offsets, lengths, and Git blob SHAs are indexed in `film/v2/assets/orchestra.json` (`decoded_s32le`: `f613e3041fa279229e4b4807916a305487456facfad74041eed4c8b02e5c6257`).

## 5. External Build and Rendering Tools (Not Vendored)

The repository does not redistribute the following external tools or system assets, which are required only if rebuilding the standalone films in `film/v2/` or `film/una/`:

- macOS `libdispatch` and system font `/System/Library/Fonts/SFNS.ttf`
- Embree 4 (`libembree4.dylib`, e.g., as bundled with Blender 4.0.2)
- FFmpeg (`ffmpeg` / `ffprobe`), CMake, C/C++ compiler, Python, NumPy, SciPy, and Pillow
