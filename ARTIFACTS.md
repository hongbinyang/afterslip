# Artifact register

Every external artifact the project uses (code, checkpoint, dataset, robot model, scene asset) is recorded here with its source, exact version or content hash, license as stated by its own source, use and redistribution, and the date checked (requirements FR-ART-02, NFR-LIC-01, FR-FR3-01). An artifact whose license or access cannot be verified is not used. Checked by test-plan T0.3.

**Status (2026-12-07): complete with approved deviations; T0.3 passed.** Every artifact in use is recorded. The gaps in §5 are closed: G1, G3 and G4 by deviations the project lead approved on 2026-12-07, G2 by accepted use conditions. Each deviation keeps its condition; in particular, the 5 Panda mesh files of G3 are traced before any redistribution of scene files. A gap is closed by verification, by replacing the artifact, or by a deviation that the project lead approves and that is then recorded here.

**Redistribution by this project:** the repository (MIT, [LICENSE](LICENSE)) contains only the project's own code and documents and currently redistributes none of the artifacts below; packages are installed by each user from PyPI, models and data are downloaded from their sources. This describes how the artifacts are used; it does not replace verifying each one. Any future redistribution (e.g. intervention-state banks, fine-tuned checkpoints) is checked against these terms first.

**Content hashes:** Python packages are pinned by version and by the sha256 hashes of their release files in `requirements-macos.lock` and `requirements-linux.lock`; the installer verifies these hashes on every install (`make setup`, `make sync`). Files outside the locks (checkpoints, datasets, models) get their own sha256 here.

**Keeping it current:** every package in the pip locks must appear in Appendix A at its locked version; `tests/unit/test_artifacts_register.py` fails otherwise, so a lock change and its register update land in the same commit.

## 1. Simulation, learning and recording code (in use)

The direct dependencies, with license evidence beyond the package metadata where needed. Every locked package, direct or transitive, is listed in Appendix A.

| Artifact | Source | Version / hash | License (as stated by source) | Use and redistribution | Checked |
|---|---|---|---|---|---|
| robosuite | [ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite), PyPI | 1.4.1; hashes in the pip locks | MIT (`LICENSE` at tag `v1.4.1`; the PyPI metadata states no license) | Benchmark environment `PickPlaceCan`, Panda robot, OSC controller; installed, not redistributed | 2026-11-19 |
| robomimic | [ARISE-Initiative/robomimic](https://github.com/ARISE-Initiative/robomimic), git | v0.4.0, commit `7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9`, pinned in the pip locks (installed from git by commit; not on PyPI) | MIT (`LICENSE` at tag `v0.4.0`) | Robosuite environment wrapper used by the upstream code; installed, not redistributed | 2026-11-19 |
| MuJoCo Python bindings | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco), PyPI | 3.2.3; hashes in the pip locks | Apache-2.0 | Physics engine (FR-ENV-01); installed, not redistributed | 2026-11-19 |
| egl-probe | [StanfordVL/egl_probe](https://github.com/StanfordVL/egl_probe), PyPI (source only) | 1.0.2; hash in the Linux pip lock | MIT (repository `LICENSE`; no PyPI license metadata) | robomimic dependency, Linux only; built from source at install; not redistributed | 2026-11-19 |
| PyTorch, torchvision | [pytorch.org](https://pytorch.org/), PyPI | torch 2.4.1, torchvision 0.19.1; hashes in the pip locks | BSD-3 (torch), BSD (torchvision), package metadata. On Linux, torch pulls in 12 NVIDIA CUDA library packages under NVIDIA's proprietary license (§4, gap G2) | Learning; installed, not redistributed | 2026-11-19 |
| imageio, imageio-ffmpeg | [imageio](https://github.com/imageio), PyPI | 2.35.1, 0.5.1; hashes in the pip locks | BSD-2-Clause (both, package metadata). The FFmpeg program that does the encoding is a separate artifact with its own license (§4) | MP4 writing for observer videos; FFmpeg runs as a separate program; not redistributed | 2026-12-07 |

## 2. Robot models and scene assets

| Artifact | Source | Version / hash | License (as stated by source) | Use and redistribution | Status | Checked |
|---|---|---|---|---|---|---|
| Panda robot, Panda gripper, mount, bins arena, can and other object meshes and textures of the `PickPlaceCan` scene | Bundled in robosuite, `robosuite/models/assets/` | robosuite 1.4.1 | Repository-level MIT `LICENSE` at `v1.4.1`. **File level:** the scene loads 80 asset files (STL, OBJ, MSH, PNG) from `robots/panda/`, `grippers/meshes/panda_gripper/`, `mounts/meshes/rethink_mount/`, `objects/meshes/` and `textures/`; a scan of all 80 files and the 6 MJCF sources for license or copyright text found no license (the only matches: an empty `Copyright` field in `textures/steel-brushed.png`, and the copyright line of the embedded Adobe color profile in `textures/ceramic.png`, which concerns the profile, not the image). The assets tree has no license, notice or readme files. **Panda mesh origin:** 8 of the 13 loaded Panda STL files (`robots/panda/meshes/link0,2–7.stl`, `grippers/meshes/panda_gripper/hand.stl`) are byte-identical (same git blob hash) to the collision meshes in [frankaemika/franka_ros](https://github.com/frankaemika/franka_ros) `franka_description/meshes/collision/`, licensed Apache-2.0 (repository `LICENSE`); `link1.stl`, `finger.stl`, `finger_longer.stl`, the `*_vis.stl` files and the 50 `obj_meshes` files differ from those files and robosuite states no separate origin for them (gap G3) | Core task scene; used through robosuite, not redistributed. Rendered videos show the scene but do not contain the mesh files | **In use** | 2026-11-19 |
| Franka Research 3 model (`franka_fr3`) | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) | commit `370c43965323c0944b433b202aac5058b5f907a9` | Apache-2.0 (`franka_fr3/LICENSE`, per model; the repository has no single license) | Feasibility spike only (setup.md §7); arm only, no gripper | **Not in use**; FR3 track, F0 | 2026-11-19 |

## 3. Upstream code, checkpoints and datasets

Files downloaded for inspection only are listed with their hash; each entry is completed before first use.

| Artifact | Source | Version / hash | License (as stated by source) | Use and redistribution | Status | Checked |
|---|---|---|---|---|---|---|
| ReinFlow reference code | [ReinFlow/ReinFlow](https://github.com/ReinFlow/ReinFlow), git submodule `third_party/ReinFlow` | branch `release`, commit `e722e151bed767f3ffef47527cf697f2358af55d` (2026-04-24; no release tags) | MIT (repository `LICENSE`; file headers MIT, some derived from DPPO, MIT) | Flow-policy pretraining, RL fine-tuning and evaluation code; installed editable without its dependencies (setup.md §2.2); not redistributed (the repository records only the submodule commit) | **In use** (0.2a) | 2026-11-19 |
| Released Can 1-ReFlow checkpoint | [ReinFlow-data-checkpoints-logs](https://huggingface.co/datasets/ReinFlow/ReinFlow-data-checkpoints-logs), `log/log_robomimic_pretrained/can/ReFlow/state_2000.pt` | 17,098,482 bytes, sha256 `2e519dee3592b5eea2f95da868daac18d429908ae231e6d71132a984d9fbd88c` | MIT (dataset card) | Inspected without loading (pickle opcodes listed, nothing executed): ViT image encoder (`network.backbone.vit.*`), `network.compress`, flow MLP; loaded by upstream's image config (RGB 96×96 + 9 proprioceptive inputs). **Image-based**, so it does not fit decision D-2 | **Not in use** | 2026-11-19 |
| Robomimic Can demonstrations, proficient-human, low-dimensional | [robomimic/robomimic_datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets), `v1.5/can/ph/low_dim_v15.hdf5` | 46,889,752 bytes, sha256 `3f2eb92e0a5025d0095e866ac16cc8092d6a762abe27dec90dbaff9027282962` (pinned in `afterslip/data/can_demos.py`; checked on every download) | MIT (dataset card) | Path 2 pretraining (FR-POL-03): recorded states and actions only, observations regenerated in robosuite 1.4.1; 200 demos, robomimic's `train`/`valid` masks (180/20). Downloaded to the git-ignored `outputs/`; not redistributed. Recorded with robosuite 1.5.1: compatibility evidence is kept separately (`scripts/demo_replay/README.md`, design.md §10) | **In use** (0.2b) | 2026-11-19 |

## 4. System components outside the locks

Not installed by the project's pip locks; recorded with the evidence for their terms.

| Component | Source | Version | License (as stated by source) | Use | Checked |
|---|---|---|---|---|---|
| FFmpeg, Linux x86-64 | Executable `imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2` taken from the official imageio-ffmpeg 0.6.0 wheel `manylinux2014_x86_64` on PyPI (wheel sha256 `c7e46fce…5282`); the package itself is not installed (it requires Python ≥ 3.9). `make ffmpeg` (part of `make setup`, `scripts/install_ffmpeg.py`) downloads the wheel, checks its hash, extracts the executable, checks its hash and installs it as `<env>/bin/ffmpeg`; `afterslip.ffmpeg` points imageio at it | 7.0.2 static build (johnvansickle.com); executable sha256 `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99` | GPL-3.0-or-later: the executable's own `-L` output; includes libx264. imageio-ffmpeg package: BSD-2-Clause (`LICENSE` in the wheel) | Video encoding as a separate program; not redistributed | 2026-12-07 |
| FFmpeg, macOS arm64 | Executable `imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1` from the official imageio-ffmpeg 0.6.0 wheel `macosx_11_0_arm64` on PyPI (wheel sha256 `b1ae3173…a742`); installed the same way as on Linux. Homebrew FFmpeg is no longer needed | 7.1; executable sha256 `6d175a4743ca50256e89a8cdd731100f9cee33bd79aeea46894d209410dc6617` | GPL-2.0-or-later: the executable's own `-L` output; built with `--enable-gpl`, includes libx264. imageio-ffmpeg package: BSD-2-Clause | Video encoding as a separate program; not redistributed | 2026-12-07 |
| NVIDIA CUDA libraries (`nvidia-*-cu12`, 12 packages, Linux) | PyPI, installed as torch 2.4.1 dependencies; pinned and hash-verified in the Linux pip lock | versions in Appendix A | "NVIDIA Proprietary Software" (PyPI metadata). The NVIDIA End User License Agreement in the wheel (read in `nvidia-nvtx-cu12` 12.1.105, `License.txt`, wheel sha256 `dc21cf30…09e5`, matching the lock) grants a non-exclusive license to install and use the SDK; it forbids redistribution except for portions identified as distributable and incorporated into an application, forbids distribution as a stand-alone product, and excludes safety-critical use without an agreement with NVIDIA. The other 11 packages state the same license on PyPI; their bundled texts were not read one by one (gap G2) | GPU computation for torch; installed on every Linux setup, also CPU-only machines; not redistributed | 2026-11-19 |
| Mesa with OSMesa (`mesalib`), Linux | conda-forge, [Mesa](https://gitlab.freedesktop.org/mesa/mesa); pinned in `conda-lock.yml` (Linux only) | 25.0.5, held: Mesa 25.1 removed OSMesa (§5, G4); build hash in the lock | MIT (conda-forge metadata; Mesa project license) | Headless CPU rendering on Linux (`MUJOCO_GL=osmesa`) | 2026-12-07 |
| GLib (`libglib`) and libglvnd (`libgl`, `libglvnd`, `libglx`), Linux | conda-forge; [GLib](https://gitlab.gnome.org/GNOME/glib/), [libglvnd](https://gitlab.freedesktop.org/glvnd/libglvnd); pinned in `conda-lock.yml` (Linux only) | GLib 2.90.2, libglvnd 1.7.0; build hashes in the lock | GLib: LGPL-2.1-or-later (conda-forge metadata). libglvnd: `LicenseRef-libglvnd` (conda-forge metadata); the license text in the libglvnd README is a permissive MIT-style notice (use, copy, modify, distribute with the notice kept) | Runtime libraries of OpenCV, which robosuite imports (`libGL.so.1`, GLib) | 2026-12-07 |
| C toolchain and CMake (`build-essential`, `cmake`) | Ubuntu 22.04 archive | archive version at install time; **not pinned**, recorded in each run manifest (gap G4) | GPL (GCC) and BSD-3-Clause (CMake); build tools only, nothing of them is linked into project code | Building egl-probe at install | 2026-11-19 |

## 5. Open gaps

| # | Gap | Evidence so far | Recommendation | Needs |
|---|---|---|---|---|
| G1 | FFmpeg was unpinned on macOS (Homebrew) and differed between platforms (Linux 4.2.2, macOS 7.1.1) | Earlier attempts (2026-11-19): conda-forge `ffmpeg` broke `llvmlite` on macOS through `libcxx`; PyAV conflicts with OpenCV's bundled FFmpeg on macOS; imageio-ffmpeg 0.6.0 cannot be installed on Python 3.8. **Spike 2026-12-07:** the executables inside the 0.6.0 wheels do not depend on the Python version. Both wheel hashes match PyPI; the executables are hashed (§4); the recorder and run tests pass on macOS with only the pinned executable available (Homebrew removed from `PATH`); on Linux (Ubuntu 22.04 container) the executable encodes and decodes H.264. Both include libx264. **Final check 2026-12-07 on the commit that adds the pinning:** clean macOS env with no FFmpeg on `PATH`, and clean Ubuntu 22.04 container (emulated x86-64) with no system FFmpeg: `make setup` installs the executable and checks both hashes; full test suite 135 passed, 1 expected failure, 0 skipped on each, recorder tests included; the run manifest reports the executable as verified (content hash, §4). Not verified: native Linux (CI runs on the first push), GPU/EGL rendering. **Not met:** the two platforms bundle different versions (macOS 7.1, Linux 7.0.2), so videos are not expected to be identical across platforms | Pin per platform by hash (in place on this branch): no system FFmpeg on either platform; the version is recorded in each video's metadata (`encoder`) and each run manifest | **Closed 2026-12-07 by approved deviation:** the project lead accepted "pinned on both platforms, same major version" in place of "same version" |
| G2 | NVIDIA CUDA libraries are proprietary | EULA read for one package (§4): install and use are granted; redistribution is restricted | **Decided 2026-11-19 by the project lead:** use accepted under the EULA (no redistribution, no safety-critical use); the CUDA build stays, since GPU training is planned. Linux usage notes in setup.md §6.2. Before any release that bundles the environment (e.g. a Docker image at M5), the distribution terms are checked | Closed for use; re-check before redistribution |
| G3 | Panda meshes that are not byte-identical to franka_ros (link1, fingers, visual meshes) have no stated origin or terms of their own | 8 of 13 loaded STL files traced to franka_ros (Apache-2.0); the rest are covered only by robosuite's repository-level MIT license | Accept robosuite's MIT license as the stated terms for use; trace the remaining files before any redistribution of scene files | **Closed 2026-12-07 by approved deviation:** the project lead accepted robosuite's repository MIT license as the stated terms for present use, with the origin of these 5 files untraced. Condition: trace them before any redistribution of scene files |
| G4 | System packages (Ubuntu archive, Homebrew) were not pinned | Every run manifest (`afterslip.runs`) records a `system` section: FFmpeg path, version and whether its content matches the pinned build (`verified`), `MUJOCO_GL`, `PYOPENGL_PLATFORM`; on Linux the versions of the remaining system packages (`dpkg-query`); on macOS the macOS version. **Spike 2026-12-07:** the Linux rendering libraries come from the conda lock instead of the Ubuntu archive (§4). Current Mesa has no OSMesa (removed in 25.1), so Mesa is held at 25.0.5; OpenCV also needs `libGL.so.1`, from conda-forge `libgl`. In a clean Ubuntu 22.04 container with no system GL, OSMesa or GLib packages, the spike's run passed the full suite except for 2 tests whose demonstration file was not copied in. The macOS conda lock gains no packages. **Final check 2026-12-07 on the commit that adds the hold:** clean Ubuntu 22.04 container (emulated x86-64) with only `build-essential` and `cmake` from the archive, environment built from the locks, demonstration data prepared (`make data-can`): full test suite 135 passed, 1 expected failure, 0 skipped, with OSMesa rendering; clean macOS env from the locks: same result. Not verified: native Linux (CI runs on the first push), GPU/EGL rendering | Linux system packages reduced to `build-essential` and `cmake` (to build `egl-probe`); macOS needs none. **Risk:** the held Mesa 25.0.5 receives no updates. **Exit plan:** evaluate Mesa's software EGL rendering instead of OSMesa at the Python upgrade (D-1, after M0), or earlier if the pinned set stops resolving | **Closed 2026-12-07 by approved deviation:** the project lead accepted the Mesa 25.0.5 hold with the exit plan above, provided native Linux CI passes on the first push |

## Appendix A. Every locked Python package

All packages pinned in `requirements-linux.lock` and `requirements-macos.lock` (by version, or by git commit where a package is installed from its repository), with the license as stated in the package's own PyPI metadata (SPDX expression, license field, or license classifier, in that order of preference), or by its repository where the metadata states none. Source: `https://pypi.org/project/<name>/<version>/`; hashes in the lock files. Checked 2026-11-19. None is redistributed by this project.

| Package | Version | Platforms | License (as stated by source) | Note |
|---|---|---|---|---|
| absl-py | 2.3.1 | Linux, macOS | Apache-2.0 |  |
| antlr4-python3-runtime | 4.9.3 | Linux, macOS | BSD |  |
| attrs | 25.3.0 | Linux, macOS | MIT |  |
| beautifulsoup4 | 4.15.0 | Linux, macOS | MIT License | gdown dependency |
| certifi | 2026.10.23 | Linux, macOS | MPL-2.0 |  |
| cffi | 1.17.1 | Linux, macOS | MIT |  |
| charset-normalizer | 3.5.2 | Linux, macOS | MIT |  |
| click | 8.1.8 | Linux, macOS | BSD License (classifier) | wandb dependency |
| cloudpickle | 3.1.3 | Linux, macOS | BSD-3-Clause |  |
| contourpy | 1.1.1 | Linux, macOS | BSD License (classifier) |  |
| cryptography | 47.0.0 | Linux, macOS | Apache-2.0 OR BSD-3-Clause |  |
| cycler | 0.12.1 | Linux, macOS | BSD License (classifier) |  |
| docker-pycreds | 0.4.0 | Linux, macOS | Apache License 2.0 | wandb dependency |
| egl-probe | 1.0.2 | Linux | MIT (repository LICENSE; no PyPI license metadata) |  |
| einops | 0.8.0 | Linux, macOS | MIT |  |
| etils | 1.3.0 | Linux, macOS | Apache Software License (classifier) |  |
| evdev | 1.9.2 | Linux | BSD License (classifier) |  |
| exceptiongroup | 1.3.1 | Linux, macOS | MIT License (classifier) |  |
| filelock | 3.16.1 | Linux, macOS | The Unlicense (Unlicense) (classifier) |  |
| fonttools | 4.57.0 | Linux, macOS | MIT |  |
| fsspec | 2025.3.0 | Linux, macOS | BSD 3-Clause License |  |
| gdown | 5.2.0 | Linux, macOS | MIT | upstream ReinFlow import |
| gitdb | 4.0.12 | Linux, macOS | BSD License | wandb dependency |
| gitpython | 3.2.1 | Linux, macOS | BSD-3-Clause | wandb dependency |
| glfw | 2.11.0 | Linux, macOS | MIT |  |
| google-auth | 2.50.0 | Linux, macOS | Apache 2.0 |  |
| google-auth-oauthlib | 1.0.0 | Linux, macOS | Apache 2.0 |  |
| grpcio | 1.70.0 | Linux, macOS | Apache License 2.0 |  |
| gym | 0.22.0 | Linux, macOS | MIT |  |
| gym-notices | 0.1.0 | Linux, macOS | MIT License (classifier) |  |
| h5py | 3.11.0 | Linux, macOS | BSD-3-Clause |  |
| hf-xet | 1.8.0 | Linux, macOS | Apache-2.0 | robomimic dependency |
| huggingface-hub | 0.36.2 | Linux, macOS | Apache | robomimic dependency |
| hydra-core | 1.3.2 | Linux, macOS | MIT |  |
| hypothesis | 6.113.0 | Linux, macOS | MPL-2.0 |  |
| idna | 3.15 | Linux, macOS | BSD-3-Clause |  |
| imageio | 2.35.1 | Linux, macOS | BSD-2-Clause |  |
| imageio-ffmpeg | 0.5.1 | Linux, macOS | BSD-2-Clause |  |
| importlib-metadata | 8.5.0 | Linux, macOS | Apache Software License (classifier) |  |
| importlib-resources | 6.4.5 | Linux, macOS | Apache Software License (classifier) |  |
| iniconfig | 2.1.0 | Linux, macOS | MIT |  |
| jinja2 | 3.1.6 | Linux, macOS | BSD License (classifier) |  |
| kiwisolver | 1.4.7 | Linux, macOS | BSD License (classifier) |  |
| llvmlite | 0.41.1 | Linux, macOS | BSD |  |
| markdown | 3.7 | Linux, macOS | BSD License (classifier) |  |
| markupsafe | 2.1.5 | Linux, macOS | BSD-3-Clause |  |
| matplotlib | 3.7.5 | Linux, macOS | PSF |  |
| mpmath | 1.3.0 | Linux, macOS | BSD |  |
| mujoco | 3.2.3 | Linux, macOS | Apache License 2.0 |  |
| mypy | 1.14.1 | Linux, macOS | MIT |  |
| mypy-extensions | 1.1.0 | Linux, macOS | MIT (repository LICENSE; no PyPI license metadata) |  |
| networkx | 3.1 | Linux, macOS | BSD License (classifier) |  |
| numba | 0.58.1 | Linux, macOS | BSD |  |
| numpy | 1.24.4 | Linux, macOS | BSD-3-Clause |  |
| nvidia-cublas-cu12 | 12.1.3.1 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-cuda-cupti-cu12 | 12.1.105 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-cuda-nvrtc-cu12 | 12.1.105 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-cuda-runtime-cu12 | 12.1.105 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-cudnn-cu12 | 9.1.0.70 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-cufft-cu12 | 11.0.2.54 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-curand-cu12 | 10.3.2.106 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-cusolver-cu12 | 11.4.5.107 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-cusparse-cu12 | 12.1.0.106 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-nccl-cu12 | 2.20.5 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-nvjitlink-cu12 | 12.9.86 | Linux | LicenseRef-NVIDIA-Proprietary | CUDA runtime pulled in by torch on Linux; proprietary; same license named in PyPI metadata, bundled text not read; use accepted by the G2 decision (§4, §5) |
| nvidia-nvtx-cu12 | 12.1.105 | Linux | NVIDIA Proprietary Software | CUDA runtime pulled in by torch on Linux; proprietary; EULA text read in this wheel (§4); use accepted by the G2 decision |
| oauthlib | 3.3.1 | Linux, macOS | BSD-3-Clause |  |
| omegaconf | 2.3.0 | Linux, macOS | BSD License (classifier) |  |
| opencv-python | 5.1.0.95 | Linux, macOS | Apache 2.0 |  |
| packaging | 26.2 | Linux, macOS | Apache-2.0 OR BSD-2-Clause |  |
| pillow | 10.4.0 | Linux, macOS | HPND |  |
| platformdirs | 4.3.6 | Linux, macOS | MIT License (classifier) | wandb dependency |
| pluggy | 1.5.0 | Linux, macOS | MIT |  |
| protobuf | 5.29.6 | Linux, macOS | 3-Clause BSD License |  |
| psutil | 7.2.2 | Linux, macOS | BSD-3-Clause |  |
| pyasn1 | 0.6.5 | Linux, macOS | BSD-2-Clause |  |
| pyasn1-modules | 0.4.2 | Linux, macOS | BSD |  |
| pycparser | 2.23 | Linux, macOS | BSD-3-Clause |  |
| pynput | 1.8.2 | Linux, macOS | LGPLv3 | LGPL; used as an unmodified installed library |
| pyobjc-core | 10.3.2 | macOS | MIT License |  |
| pyobjc-framework-applicationservices | 10.3.2 | macOS | MIT License |  |
| pyobjc-framework-cocoa | 10.3.2 | macOS | MIT License |  |
| pyobjc-framework-coretext | 10.3.2 | macOS | MIT License |  |
| pyobjc-framework-quartz | 10.3.2 | macOS | MIT License |  |
| pyopengl | 3.1.10 | Linux, macOS | BSD License (classifier) |  |
| pyparsing | 3.1.4 | Linux, macOS | MIT License (classifier) |  |
| pysocks | 1.7.1 | Linux, macOS | BSD | gdown dependency |
| pytest | 8.3.5 | Linux, macOS | MIT |  |
| pytest-timeout | 2.4.0 | Linux, macOS | MIT |  |
| python-dateutil | 3.0.0 | Linux, macOS | Dual License |  |
| python-xlib | 0.33 | Linux | LGPLv2+ | LGPL; used as an unmodified installed library |
| pyyaml | 6.0.3 | Linux, macOS | MIT |  |
| requests | 2.32.4 | Linux, macOS | Apache-2.0 |  |
| requests-oauthlib | 2.0.0 | Linux, macOS | ISC |  |
| robomimic | 7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9 | Linux, macOS | MIT (repository LICENSE at tag v0.4.0; installed from git by commit, not PyPI) | tag v0.4.0 |
| robosuite | 1.4.1 | Linux, macOS | MIT (repository LICENSE at v1.4.1; no PyPI license metadata) |  |
| ruff | 0.17.5 | Linux, macOS | MIT |  |
| scipy | 1.10.1 | Linux, macOS | BSD License (classifier) |  |
| sentry-sdk | 2.75.0 | Linux, macOS | MIT | wandb dependency; wandb error reporting is switched off (`afterslip.upstream`) |
| setproctitle | 1.3.8 | Linux, macOS | BSD-3-Clause | wandb dependency |
| setuptools | 75.3.4 | Linux, macOS | MIT License (classifier) |  |
| six | 1.17.0 | Linux, macOS | MIT |  |
| smmap | 5.0.3 | Linux, macOS | BSD-3-Clause | wandb dependency |
| sortedcontainers | 2.4.0 | Linux, macOS | Apache 2.0 |  |
| soupsieve | 2.7 | Linux, macOS | MIT | gdown dependency |
| sympy | 1.13.3 | Linux, macOS | BSD |  |
| tensorboard | 2.14.0 | Linux, macOS | Apache 2.0 |  |
| tensorboard-data-server | 0.7.2 | Linux, macOS | Apache 2.0 |  |
| tensorboardx | 2.6.2.2 | Linux, macOS | MIT license |  |
| termcolor | 2.4.0 | Linux, macOS | MIT |  |
| tomli | 2.5.0 | Linux, macOS | MIT |  |
| torch | 2.4.1 | Linux, macOS | BSD-3 |  |
| torchvision | 0.19.1 | Linux, macOS | BSD |  |
| tqdm | 4.66.5 | Linux, macOS | MPL-2.0 AND MIT | upstream ReinFlow pin |
| triton | 3.0.0 | Linux | MIT License (classifier) |  |
| typing-extensions | 4.13.2 | Linux, macOS | PSF-2.0 |  |
| tzdata | 2026.6 | Linux, macOS | Apache-2.0 |  |
| urllib3 | 2.2.3 | Linux, macOS | MIT License (classifier) |  |
| wandb | 0.17.7 | Linux, macOS | MIT License (license field) | upstream ReinFlow import; logging switched off by default |
| werkzeug | 3.0.6 | Linux, macOS | BSD License (classifier) |  |
| wheel | 0.45.1 | Linux, macOS | MIT License (classifier) |  |
| zipp | 3.20.2 | Linux, macOS | MIT License (classifier) |  |

## Appendix B. Every package in the conda lock

All packages pinned in `conda-lock.yml` (interpreter and native libraries; build hashes in the lock), with the license as stated in the package's conda-forge record (anaconda.org), checked 2026-12-07. The Linux-only rendering libraries (Mesa, libglvnd, GLib and their dependencies) are discussed in §4 and §5 (G4). None is redistributed by this project. `tests/unit/test_artifacts_register.py` fails if this table and the lock disagree.

| Package | Version | Platforms | License (as stated by source) | Note |
|---|---|---|---|---|
| _openmp_mutex | 4.5 | Linux | BSD-3-Clause |  |
| bzip2 | 1.0.8 | Linux, macOS | bzip2-1.0.6 |  |
| ca-certificates | 2026.11.20 | Linux, macOS | ISC |  |
| ld_impl_linux-64 | 2.46.1 | Linux | GPL-3.0-only |  |
| libdrm | 2.4.134 | Linux | MIT |  |
| libexpat | 2.11.0 | Linux | MIT |  |
| libffi | 3.7.0 | Linux, macOS | MIT |  |
| libgcc | 16.2.0 | Linux | GPL-3.0-only WITH GCC-exception-3.1 |  |
| libgl | 1.7.0 | Linux | LicenseRef-libglvnd | permissive MIT-style notice in the libglvnd README (§4) |
| libglib | 2.90.2 | Linux | LGPL-2.1-or-later |  |
| libglvnd | 1.7.0 | Linux | LicenseRef-libglvnd |  |
| libglx | 1.7.0 | Linux | LicenseRef-libglvnd |  |
| libgomp | 16.2.0 | Linux | GPL-3.0-only WITH GCC-exception-3.1 |  |
| libiconv | 1.18 | Linux | LGPL-2.1-only |  |
| libllvm20 | 20.1.8 | Linux | Apache-2.0 WITH LLVM-exception |  |
| liblzma | 5.8.5 | Linux, macOS | 0BSD |  |
| liblzma-devel | 5.8.5 | Linux, macOS | 0BSD |  |
| libnsl | 2.0.1 | Linux | LGPL-2.1-only |  |
| libpciaccess | 0.19 | Linux | MIT |  |
| libsqlite | 3.54.1 | Linux, macOS | blessing |  |
| libstdcxx | 16.2.0 | Linux | GPL-3.0-only WITH GCC-exception-3.1 |  |
| libuuid | 2.42.4 | Linux | BSD-3-Clause |  |
| libxcb | 1.17.0 | Linux | MIT |  |
| libxcrypt | 4.4.38 | Linux | LGPL-2.1-or-later |  |
| libxml2 | 2.15.4 | Linux | MIT |  |
| libxml2-16 | 2.15.4 | Linux | MIT |  |
| libzlib | 1.3.2 | Linux, macOS | Zlib |  |
| mesalib | 25.0.5 | Linux | MIT | held at 25.0.5 (§5, G4) |
| ncurses | 6.6 | Linux, macOS | X11 AND BSD-3-Clause |  |
| openssl | 3.6.5 | Linux, macOS | Apache-2.0 |  |
| pcre2 | 10.49 | Linux | BSD-3-Clause |  |
| pip | 24.3.1 | Linux, macOS | MIT |  |
| pthread-stubs | 0.4 | Linux | MIT |  |
| python | 3.8.20 | Linux, macOS | Python-2.0 |  |
| readline | 8.3 | Linux, macOS | GPL-3.0-only |  |
| setuptools | 75.3.0 | Linux, macOS | MIT |  |
| spirv-tools | 2025.5 | Linux | Apache-2.0 |  |
| tk | 8.6.13 | Linux, macOS | TCL |  |
| wheel | 0.45.1 | Linux, macOS | MIT |  |
| xorg-libx11 | 1.8.14 | Linux | MIT |  |
| xorg-libxau | 1.0.12 | Linux | MIT |  |
| xorg-libxdmcp | 1.1.5 | Linux | MIT |  |
| xorg-libxext | 1.3.7 | Linux | MIT |  |
| xorg-libxrandr | 1.5.5 | Linux | MIT |  |
| xorg-libxrender | 0.9.13 | Linux | MIT |  |
| xorg-libxshmfence | 1.3.3 | Linux | MIT |  |
| xz | 5.8.5 | Linux, macOS | 0BSD AND LGPL-2.1-or-later AND GPL-2.0-or-later |  |
| xz-gpl-tools | 5.8.5 | Linux, macOS | 0BSD AND LGPL-2.1-or-later AND GPL-2.0-or-later |  |
| xz-tools | 5.8.5 | Linux, macOS | 0BSD AND LGPL-2.1-or-later |  |
| zstd | 1.5.7 | Linux | BSD-3-Clause |  |
