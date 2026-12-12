# VIctory AMD (Series S · 1080p Fork)

An AMD Radeon-focused fork of the VIctory Xbox Series compatibility layer, tuned for stable frame pacing, low-stutter long sessions, and a one-click launcher.

> **Maintenance scope:** This fork actively maintains and optimizes **only the Xbox Series S (1080p, Ray Tracing OFF)** profile (`1280×720 → 1920×1080` via PC AMD FidelityFX FSR 4.1.2 ML + optional Direct FSR 4.0.2 ML Frame Generation 2×). Series X / 4K and software ray tracing are not actively maintained or benchmarked here.

This repository and its releases contain no game content. You supply the files yourself.

## Benchmark (Series S · 1080p · RT OFF)

Measured on a continuous **117.9-minute** gameplay session (**101.3 min** active 3D, `0` errors, `0` OOMs, `0` TDRs, `0` in-game PSO compilation hitches, no late-session frame-rate decay):

- **Test machine:** AMD Ryzen 7 5700X (8C/16T) · 64 GB DDR4-3600 · AMD Radeon RX 9070 XT 16 GB · Windows 11 + D3D12 Agility SDK 1.620.2
- **Profile & settings:** Series S (`1080p`, RT OFF), PC FSR 4.1.2 ML (`720p → 1080p`), Direct FSR 4.0.2 ML Frame Generation (`-FrameGen 4`, 2×), uncapped (`-NoFrameCap`)

| Workload (`1080p`, RT OFF) | Native FPS (Rendered) | Displayed FPS (FSR FG 2×) | Notes |
|---|---:|---:|---|
| **All active 3D** (`draws >= 1000`, 101.3 min) | **25.1 FPS** *(p50 24.5 / p90 31.8)* | **49.1 FPS** | Whole-session average; `60–90 min` steady late session reached **27.8 Native FPS** |
| **Open roads / light scenes** (`draws 1000..2200`) | **34.4 FPS** *(p50 30.5 / p90 53.6)* | **59.8 FPS** | Low-density traversal |
| **Standard heavy city** (`draws 4500..6500`, `io 10–40 MB/s`) | **23.4 FPS** *(calm `io < 10`: 24.2)* | **47.4 FPS** *(calm `io < 10`: 48.9)* | `60–90 min` late-session steady city: **24.1 Native / 48.7 Displayed FG 2×** |
| **Heavy world streaming** (`io >= 40 MB/s`, `draws 4000..7000`) | **20.1 FPS** | **40.4 FPS** | Sustained high-speed streaming (`64.5 MB/s` avg disk read) |

*Native rendered FPS and Frame Generation displayed FPS are always reported separately.*

## Requirements

| | Minimum | Recommended |
|---|---|---|
| GPU | AMD RDNA2 (RX 6000) with mesh shaders | RDNA3 (RX 7000) or RDNA4 (RX 9000) |
| VRAM | 8 GB | 16 GB or more |
| RAM | 16 GB, pagefile on an SSD | 32 GB |
| OS | Windows 10 (64-bit) | Windows 11 |
| Driver | Current AMD Adrenalin | Current AMD Adrenalin |

NVIDIA and Intel GPUs are not supported.

## Quick start

1. Download the latest zip from [Releases](../../releases) and extract it to a folder on an SSD.
2. Run `VIctory Launcher.cmd`.
3. Click `...` next to **Game folder** and pick the folder of your own copy of the game: the one with `your_executable.exe` and `MicrosoftGame.config` in it.
4. Click **Warm Shaders** once and let it finish, then click **PLAY**.

The launcher detects your GPU generation, VRAM, RAM and CPU threads and picks settings to match. Settings are saved to `victory.ini` next to the launcher.

## Launcher options

| Option | Choices | Notes |
|---|---|---|
| Quality | Auto, High, Medium, Low | Auto: High on 16 GB+ VRAM, Medium on 12 GB, Low below |
| Resolution | Auto (1080p Series S) | Only the Series S 1080p target (FSR from 720p) is actively maintained in this fork |
| Console profile | Series S (maintained) | This fork maintains **Series S (1080p)** only; Series X is unsupported/unmaintained here |
| Frame rate | Locked 30, Locked 30 + Frame Gen, Uncapped | Frame Gen uses AMD FidelityFX (Direct FSR 4.0.2 ML recommended on RDNA4) |
| Ray tracing | Off (maintained) | Software ray tracing is unmaintained in this fork and strongly discouraged for performance |
| Window | Borderless, Windowed | |
| F3 overlay at start | Off, On | F3 toggles it in game either way |
| Mouse and keyboard | On, Off | |
| Ultrawide | Off, On | Auto: on a monitor wider than 16:9 the free VI-Ultrawide mod is downloaded once (hash-checked) for the right resolution, FOV and HUD |
| Advanced switches | `VICTORY_...=value` or `MIMALLOC_...=value` pairs | `;` separated (values may contain spaces); for testing only |

| Button | What it does |
|---|---|
| PLAY | Starts the game with the settings above |
| Warm Shaders | Builds the shader cache ahead of time (run once, and after updates) |
| Fix Shaders | Moves the shader cache aside so it is rebuilt; run Warm Shaders next |
| Import Save | Imports a save from a zip |
| Logs | Opens the `logs` folder (one run log and settings file per launch) |
| Updates | Checks this repository's GitHub releases for a newer version |

## Controls

Keyboard and mouse work when the launcher's **Mouse and keyboard** is On (the default). Click in the game window to turn mouse look on.

| Key | Action | Controller |
|---|---|---|
| W A S D | Move | Left stick |
| Mouse | Look (F2 or `~` toggles mouse look; Esc frees the cursor) | Right stick |
| Left mouse | Shoot / attack | RT |
| Right mouse | Aim | LT |
| Middle mouse, C, Caps Lock | Look behind / special | R3 |
| Mouse wheel | Weapon wheel (move the mouse to pick) | LB held |
| Tab | Weapon wheel | LB |
| Shift | Sprint | A |
| Space | Jump / climb / vault | X |
| R | Reload / melee | B |
| F | Enter / exit vehicle | Y |
| Q | Take cover / handbrake | RB |
| Ctrl | Crouch / stealth / horn | L3 |
| E, Right arrow | Interact / talk | D-pad right |
| M, Up arrow | Phone | D-pad up |
| Z, Down arrow | Minimap / character wheel | D-pad down |
| G, Left arrow | Throw / context | D-pad left |
| V | Change camera | View |
| Esc, P | Pause / map | Menu |
| Enter / Backspace | Confirm / back in menus | A / B |
| I J K L | Look (keys) | Right stick |
| F3 | FPS / stats overlay | |
| F11 or Alt+Enter | Borderless fullscreen on/off | |

**In a vehicle** (after F): W / S are gas and brake / reverse, hold right mouse to aim, left mouse shoots, Q is the handbrake. F again to get out.

A controller works as well (Xbox-type; PlayStation controllers through DS4Windows' Xbox emulation).

## Advanced switches

The launcher's **Advanced switches** box takes `KEY=value` pairs separated by `;` (example: `VICTORY_MOUSE_SENS=3;VICTORY_HELPER_PRIORITY=0`). They override what the launcher sets. Useful ones:

| Switch | What it does |
|---|---|
| `VICTORY_MOUSE_SENS=2` | Mouse look speed (2 is the default) |
| `VICTORY_CAR_AIM=RB`, `VICTORY_CAR_FIRE=RT` | Buttons the mouse uses to aim and fire in a vehicle (LB, RB, LT, RT, A, B, X, Y) |
| `VICTORY_HELPER_PRIORITY=0` | Lower priority for the emulator's helper threads (may help audio stutter on 6-8 core CPUs) |
| `VICTORY_CARD_WINDOW_IDLE_MS=30000` | How long unused GPU copies of game memory are kept (lower: less VRAM) |
| `VICTORY_TEXTURE_KEEP_PERCENT=70` | Keep fewer textures in VRAM (40-95) |
| `VICTORY_TEXTURE_MAX=512` | Texture size cap (512 or 1024) |
| `VICTORY_FIDELITYFX_FRAMEGEN=0` / `1` / `4` | Frame generation off / FSR 3 / FSR 4 |
| `VICTORY_FSR_VERSION=3` | FSR 3 instead of FSR 4 |

## Troubleshooting

- **Black screen or crash at start:** update the AMD driver and install the Visual C++ 2015-2022 x64 runtime. Check the newest `logs\run-*.log`.
- **Stutter in new areas:** run **Warm Shaders** again. If visuals are broken after an update, use **Fix Shaders** and then **Warm Shaders**.
- **Out of memory / exits mid-game:** set Console profile to Series S and Quality to Low, and make sure the pagefile is on an SSD and system managed.
- **Textures load late or look wrong:** lower Quality one step; close other GPU-heavy apps.
- **PlayStation controller does nothing:** only Xbox-type (XInput) controllers are read. Use DS4Windows with its Xbox controller emulation.
- **Reporting a bug:** attach the `run-*.log` and `settings-*.txt` from the same launch (Logs button).

## Credits

Built on [Marvisak/VIctory](https://github.com/Marvisak/VIctory) and the community forks [RAZDA4A-XEN](https://github.com/crossducking/RAZDA4A-XEN), hazza, LibsMQG/hle-d3d12-amd, VIctory-RX7600 and OP-lite. See [THIRD-PARTY.md](THIRD-PARTY.md).

## License

GPL-3.0, see [LICENSE](LICENSE). Bundled third-party binaries keep their own licenses (see [THIRD-PARTY.md](THIRD-PARTY.md)). Not affiliated with or endorsed by Microsoft or AMD.
