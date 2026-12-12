# Starts the title with the settings this fork is played with (README.md, "How to run it").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe           without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing     the title's own ray-traced indirect light: lit interiors, about a third slower
# -Console        console profile: series-x (4K quality, default) or series-s (1080p, nearly 2x FPS on 8-core CPUs)
# -Fsr4K          PC FidelityFX at 3840x2160 (quality, balanced or performance; series-x only): FSR 4.1.2 where offered, FSR 3.1 otherwise
# -FsrPc          PC FidelityFX 超分（不改 4K 分辨率）：auto（检测到 DLL 即自动启用，默认）、1/on（强制启用）、0/off（显式关闭）
# -FrameGen       FidelityFX frame generation (0=off, 1/3=FSR 3 analytical FG, 4=FSR 4 ML FG; enables Direct FG by default)
# -ProxyFrameGen  use the legacy proxy swapchain FG path instead of Direct FG when -FrameGen is active
# -Panel          enable the translucent blended on-screen stats panel (VICTORY_PANEL=1)
# -NoFrameCap     unlock the title's 30/60 fps frame interval cap (VICTORY_FRAME_INTERVAL_MS=0)
# -HdrClamp       clamp bright pixel outputs to console HDR range (VICTORY_HDR_CLAMP=1; re-translates shaders on first start)
# -KeepShown      keep previous textures in waiting slots even under VRAM pressure (VICTORY_KEEP_SHOWN=3)
# -SkipIntro      fast-forward startup Bink intro videos (VICTORY_SKIP_INTRO=1)
# -Kbm            enable PC keyboard + mouse stand-in controls (VICTORY_KBM_PC=1)
# -Build          target\diag (the default, the build all measurements are of) or target\release
#                 Light DRED is requested by default for diag and requires --features diagnostics.
# -More           other settings: -More @{VICTORY_PANEL_POS='top-left'}
# Run `.\scripts\warm.ps1` once before playing so shaders & pipelines match `VICTORY_PORT_CBV=1`.
# Run `cargo xtask agility` before building so `D3D12\D3D12Core.dll` (1.620.2) enables tight texture alignment.
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('series-x', 'series-s')][string]$Console = 'series-x',
    [ValidateSet('quality', 'balanced', 'performance')][string]$Fsr4K,
    [ValidateSet('auto', '1', '0', 'on', 'off')][string]$FsrPc = 'auto',
    [ValidateSet('0', '1', '3', '4')][string]$FrameGen,
    [switch]$ProxyFrameGen,
    [switch]$Panel,
    [switch]$NoFrameCap,
    [switch]$HdrClamp,
    [switch]$KeepShown,
    [switch]$SkipIntro,
    [switch]$Kbm,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{}
)
# 多核大内存机（>= 12 逻辑线程且 > 32 GiB RAM，与 residency::limited_host_ram() 对齐）默认启用 4 条管线编译线程；
# 16–32 GiB 内存机保持 3 条以守住主机内存余量。
$hostRamBytes = [uint64]0
try {
    $osMem = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction SilentlyContinue
    if ($osMem -and $osMem.TotalVisibleMemorySize) {
        $hostRamBytes = [uint64]$osMem.TotalVisibleMemorySize * 1024
    }
} catch {}
$limitedHostRam = ($env:VICTORY_RESIDENCY_LIMITED -eq '1') -or ($hostRamBytes -le [uint64]32GB)
$pipelineWorkers = if ([Environment]::ProcessorCount -ge 12 -and -not $limitedHostRam) { '4' } else { '3' }

$settings = @{
    VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_RELAY = '2'; VICTORY_WIDE_BACK = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    VICTORY_JOIN_COPIES = '1'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_RELAY_COPY = '1'; VICTORY_CARD_STEPS = '2'
    VICTORY_INDIRECT_BATCH = '2'; VICTORY_TITLE_PRIORITIES = '0'; VICTORY_CARD_AWAKE = '1'
    VICTORY_SHOW_AFTER = '1'; VICTORY_AMBIENT = '0.8'; VICTORY_AMBIENT_ALPHA = '1'; VICTORY_AMBIENT_REFLECT = '1.0'; VICTORY_AMBIENT_AIR = '1.5'
    VICTORY_FILE_PHYSICAL = '0'; VICTORY_RESIDENCY = '1'; VICTORY_SEGMENT_TIGHT = '92'
    VICTORY_SWEEP_ASYNC = '1'; VICTORY_LIBRARY = '1'; VICTORY_LIBRARY_STORE_LATER = '1'; VICTORY_LIBRARY_SAVE_S = '60'
    # Skip RDNA4 driver compiler null-pointer crash shaders (240cb516c1af0bc3, c1eee35dbc50a9ef).
    VICTORY_SKIP_PIPELINES = '240cb516c1af0bc3,c1eee35dbc50a9ef'
    # Keep compute wait at 5000ms (400ms late) so character/skinning compute pipelines never time out; use 4 workers on >=12T & >32GB RAM hosts, else 3.
    VICTORY_PIPELINE_WORKERS = $pipelineWorkers; VICTORY_SCREEN_WAIT_MS = '500'; VICTORY_COMPUTE_WAIT_MS = '5000'; VICTORY_COMPUTE_LATE_WAIT_MS = '400'
    # Cap regular graphics pipeline wait budget to 40ms/frame (leaves SCREEN=500ms and COMPUTE=5000ms/400ms untouched).
    VICTORY_PIPELINE_WAIT_MS = '40'
    # Keep MakeResident/mapped waits on textures & texture heaps while exempting plain buffers (avoids buffer residency stalls).
    VICTORY_WAIT_RESIDENT = 'textures'
    # Keep kernel section pool commit off by default (Win11 + RX 9070 XT leaks SharedCommittedPages on OpenExistingHeapFromFileMapping).
    VICTORY_POOL_COMMIT = '0'
    # Enable 4 KiB small-texture fallback whenever Agility SDK tight alignment is unavailable (tight alignment runs automatically when present).
    VICTORY_POOL_SMALL = '1'
    # Allow tearing swapchain without VSync stalls (benefits native present and Direct FrameGen) and keep HUD-less FG active.
    VICTORY_ALLOW_TEARING = '1'; VICTORY_VSYNC = '0'; VICTORY_FRAMEGEN_HUDLESS = '1'
}
if ($Build -eq 'diag') { $settings.VICTORY_D3D12_DRED = 'light' }
if ($Safe) {
    $settings.VICTORY_UNDER_WIDE = '0'; $settings.VICTORY_LAND_ECHO = '0'
    $settings.VICTORY_PORT_CONSTANTS = '0'; $settings.VICTORY_PORT_ALL = '0'; $settings.VICTORY_PORT_DESCRIPTORS = '0'
    $settings.VICTORY_PORT_CBV = '0'; $settings.VICTORY_PORT_CBV_SHADOW = '0'; $settings.VICTORY_PORT_GUARD = '0'; $settings.VICTORY_PORT_JOURNAL = '0'
    $settings.VICTORY_WC_NO_BACK = '0'; $settings.VICTORY_WC_KEEP_STORES = '0'
    $settings.VICTORY_CLOSED_PLAN = '0'
    $settings.VICTORY_THIN = '0'; $settings.VICTORY_UPLOAD_AHEAD = '0'; $settings.VICTORY_HELPER_PRIORITY = '0'
    $settings.VICTORY_PICKED_WRITES = '0'; $settings.VICTORY_PLACED_ORDER = '0'; $settings.VICTORY_POOL_SMALL = '0'
    $settings.VICTORY_MAP_THREADS = '1'
} else {
    # High-perf AMD RDNA4 ports + RX 9070 XT & 8C/16T (Ryzen 7 5700X/5800X) tuned defaults
    # Keep 1 map thread: xmem.rs now runs GROUP=64 batching + map_same_skip() inline without spawning 7 ABOVE_NORMAL threads
    # that preempt title/thin/behind threads and contend on the Windows VAD lock (reduces tex_ref_kern and title_stall p90).
    $settings.VICTORY_MAP_THREADS = '1'
    $settings.VICTORY_PORT_CONSTANTS = '1'; $settings.VICTORY_PORT_ALL = '1'; $settings.VICTORY_PORT_DESCRIPTORS = '1'
    $settings.VICTORY_PORT_CBV = '1'; $settings.VICTORY_PORT_CBV_SHADOW = '2'; $settings.VICTORY_PORT_GUARD = '1'; $settings.VICTORY_PORT_JOURNAL = '1'
    $settings.VICTORY_WC_NO_BACK = '1'; $settings.VICTORY_WC_KEEP_STORES = '1'
    $settings.VICTORY_CLOSED_PLAN = '1'
    $settings.VICTORY_JOIN_BARRIERS = '1'; $settings.VICTORY_UP_QUEUE = '1'; $settings.VICTORY_LAND_SKIP = '1'
    # 仅 >= 24 逻辑线程且 > 32 GiB RAM 主机默认 5 条薄列表翻译线程；其余主机（含 8C/16T）保持 4 条以避免 SMT 争核。
    $thinThreads = if ([Environment]::ProcessorCount -ge 24 -and -not $limitedHostRam) { '5' } else { '4' }
    $settings.VICTORY_THIN = '1'; $settings.VICTORY_THIN_THREADS = $thinThreads; $settings.VICTORY_LAND_THREADS = '3'
    $settings.VICTORY_UPLOAD_AHEAD = '1'; $settings.VICTORY_JOIN_PARTS = '4'; $settings.VICTORY_HELPER_PRIORITY = '1'
    # Cap card buffers & loose windows so WDDM ~12.7 GB live budgets still leave ample headroom for the texture pool.
    $settings.VICTORY_CARD_BUFFERS_MIN_KB = '256'; $settings.VICTORY_CARD_BUFFERS_MB = '1536'
    $settings.VICTORY_WINDOWS_BAR_MB = '512'; $settings.VICTORY_CARD_WINDOWS_MB = '1024'
    $settings.VICTORY_PICKED_WRITES = '1'; $settings.VICTORY_PLACED_ORDER = '1'
}
if ($RayTracing) { $settings.VICTORY_BVH_BUILDER = '1' }
if ($Fsr4K) {
    if ($Console -eq 'series-x') {
        $settings.VICTORY_FSR_4K = $Fsr4K.ToLowerInvariant()
    } else {
        Write-Host "Note: -Fsr4K only applies to -Console series-x; ignoring -Fsr4K for $Console."
    }
}
if ($PSBoundParameters.ContainsKey('FrameGen')) {
    # fidelityfx.rs accepts '1' (FSR 3 analytical FG) and '4' (FSR 4 ML FG); map '3' alias to '1'.
    $fgMode = if ($FrameGen -eq '3') { '1' } else { $FrameGen }
    $settings.VICTORY_FIDELITYFX_FRAMEGEN = $fgMode
    if ($fgMode -ne '0') {
        if (-not $settings.ContainsKey('VICTORY_FSR_4K')) { $settings.VICTORY_FSR_PC = '1' }
        $settings.VICTORY_FIDELITYFX_FRAMEGEN_DIRECT = if ($ProxyFrameGen) { '0' } else { '1' }
    }
}
# 未启用 -Fsr4K 时，按 -FsrPc 策略决定是否启用 PC FidelityFX 超分（避免 1080p 无帧生成退回主机超分）。
if (-not $settings.ContainsKey('VICTORY_FSR_4K')) {
    $fsrPcMode = $FsrPc.ToLowerInvariant()
    if ($fsrPcMode -eq '1' -or $fsrPcMode -eq 'on') {
        $settings.VICTORY_FSR_PC = '1'
    } elseif ($fsrPcMode -eq '0' -or $fsrPcMode -eq 'off') {
        $settings.VICTORY_FSR_PC = '0'
        if ($settings.ContainsKey('VICTORY_FIDELITYFX_FRAMEGEN') -and $settings.VICTORY_FIDELITYFX_FRAMEGEN -ne '0') {
            Write-Host "Note: -FsrPc $FsrPc explicitly disabled VICTORY_FSR_PC while -FrameGen is active."
        }
    } elseif (-not $settings.ContainsKey('VICTORY_FSR_PC')) {
        # auto 模式：与 victory-core/src/config.rs 保持同优先级解析 FidelityFX 目录并探测超分 DLL。
        $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
        $ffxDir = $null
        $fromLocalFallback = $false
        if ($env:VICTORY_FIDELITYFX_DIR) {
            $ffxDir = $env:VICTORY_FIDELITYFX_DIR
        } else {
            $cfgPath = if ($env:VICTORY_CONFIG) { $env:VICTORY_CONFIG } else { Join-Path $repoRoot 'victory.toml' }
            if (Test-Path $cfgPath -PathType Leaf) {
                foreach ($line in (Get-Content -Path $cfgPath -ErrorAction SilentlyContinue)) {
                    if ($line -match '^\s*fidelityfx_dir\s*=\s*([''"])(.+?)\1') {
                        $rawDir = $Matches[2]
                        if ($Matches[1] -eq '"') { $rawDir = $rawDir -replace '\\\\', '\' }
                        $ffxDir = if ([System.IO.Path]::IsPathRooted($rawDir)) { $rawDir } else { Join-Path $repoRoot $rawDir }
                        break
                    }
                }
            }
            if (-not $ffxDir) {
                $localFfx = Join-Path $repoRoot 'fidelityfx'
                if (Test-Path (Join-Path $localFfx 'amd_fidelityfx_upscaler_dx12.dll') -PathType Leaf) {
                    $ffxDir = $localFfx
                    $fromLocalFallback = $true
                }
            }
        }
        if ($ffxDir -and (Test-Path (Join-Path $ffxDir 'amd_fidelityfx_upscaler_dx12.dll') -PathType Leaf)) {
            $settings.VICTORY_FSR_PC = '1'
            if ($fromLocalFallback) { $settings.VICTORY_FIDELITYFX_DIR = $ffxDir }
        }
    }
}
if ($Panel) { $settings.VICTORY_PANEL = '1' }
if ($NoFrameCap) { $settings.VICTORY_FRAME_INTERVAL_MS = '0' }
if ($HdrClamp) { $settings.VICTORY_HDR_CLAMP = '1' }
if ($KeepShown) { $settings.VICTORY_KEEP_SHOWN = '3' }
if ($SkipIntro) { $settings.VICTORY_SKIP_INTRO = '1' }
if ($Kbm) { $settings.VICTORY_KBM_PC = '1' }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$targetRoot = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $PSScriptRoot '..\target' }
$victory = Join-Path $targetRoot "$Build\victory.exe"
if (-not (Test-Path $victory)) {
    $fallback = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
    if (Test-Path $fallback) {
        $victory = $fallback
    } else {
        $checked = if ($victory -ne $fallback) { "$victory, $fallback" } else { $victory }
        Write-Host "No victory.exe found (checked: $checked). Build it first (README.md)."
        exit 1
    }
}
$agilityDll = Join-Path (Split-Path $victory -Parent) 'D3D12\D3D12Core.dll'
if (-not (Test-Path $agilityDll)) {
    Write-Host "Note: $agilityDll not found; run 'cargo xtask agility' and rebuild to enable Agility SDK tight alignment."
}
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; exit 1 }
# (Other settings left over in this window go; where your files are stays.)
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_FIDELITYFX_DIR'
$inherited = @(Get-ChildItem Env:VICTORY_* | Where-Object { $_.Name -notin $paths })
foreach ($entry in $inherited) { Remove-Item "Env:$($entry.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$discarded = $inherited | Where-Object {
    $_.Name -notin $More.Keys -and -not $_.Value.Equals([Environment]::GetEnvironmentVariable($_.Name))
} | Sort-Object Name
if ($discarded) {
    Write-Host "Discarded inherited values for $($discarded.Name -join ', '). Use -More to pass them explicitly."
}
$Exe = (Resolve-Path $Exe).Path
Push-Location (Join-Path $PSScriptRoot '..')   # victory.toml is looked for here
try { & $victory run $Exe --execute --console $Console } finally { Pop-Location }
