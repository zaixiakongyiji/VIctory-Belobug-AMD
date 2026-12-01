# VIctory launcher: detects the PC, picks settings for a steady 30 fps, runs the game.
# Settings live in victory.ini beside this file; every run writes logs\run-<time>.log and settings-<time>.txt.
param([switch]$NoGui, [switch]$Warm)
$ErrorActionPreference = 'Stop'
# The .cmd starts PowerShell in a visible console with -NoExit, so that if anything fails before the
# window opens the error stays on screen. Once this script runs, hide that console.
Add-Type -Namespace VIctoryLauncher -Name Con -MemberDefinition '[DllImport("kernel32.dll")] public static extern System.IntPtr GetConsoleWindow(); [DllImport("user32.dll")] public static extern bool ShowWindow(System.IntPtr h, int c);'
if (-not $NoGui -and -not $Warm) { [void][VIctoryLauncher.Con]::ShowWindow([VIctoryLauncher.Con]::GetConsoleWindow(), 0) }
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$Root = $PSScriptRoot
$ExeCandidates = @((Join-Path $Root 'victory.exe'))
if ($env:CARGO_TARGET_DIR) { $ExeCandidates += (Join-Path $env:CARGO_TARGET_DIR 'release\victory.exe') }
$ExeCandidates += (Join-Path (Split-Path $Root) 'target\release\victory.exe')
$Exe = $ExeCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $Exe) { $Exe = $ExeCandidates[0] }
$Ini = Join-Path $Root 'victory.ini'
$Repo = 'eikkapine/victory-amd'
$GameExeName = 'game_scarlett_master.exe'
$TitleId = '7952987A'
$Version = if (Test-Path "$Root\version.txt") { (Get-Content "$Root\version.txt" -Raw).Trim() } else { '' }

function Show-Msg($text, $buttons = 'OK', $icon = 'Information') { [Windows.Forms.MessageBox]::Show($text, 'VIctory', $buttons, $icon) }

# ---------- hardware ----------
function Get-Hardware {
    $gpus = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'AMD|Radeon' -and $_.Name -notmatch 'Graphics$' }
    if (-not $gpus) { $gpus = Get-CimInstance Win32_VideoController }
    $gpu = $gpus | Select-Object -First 1
    $name = $gpu.Name
    # Real VRAM size: Win32_VideoController caps at 4 GB, the driver key has the 64-bit value.
    # Only the driver key of the chosen GPU counts (another card may be bigger).
    $vram = 0
    Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' -ErrorAction SilentlyContinue | ForEach-Object {
        $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
        $v = $p.'HardwareInformation.qwMemorySize'
        if ($p.DriverDesc -eq $name -and $v -and [uint64]$v -gt $vram) { $vram = [uint64]$v }
    }
    $warn = @()
    if (-not $vram -and $gpu.AdapterRAM) { $vram = [uint64]$gpu.AdapterRAM; $warn += 'VRAM read from WMI, may show max 4 GB' }
    if (-not $vram) { $warn += 'VRAM unknown, Auto uses Low' }
    $gen = switch -Regex ($name) {
        'RX\s*9\d{3}' { 'RDNA4' } 'RX\s*7\d{3}' { 'RDNA3' } 'RX\s*6\d{3}' { 'RDNA2' } default { 'Unknown' }
    }
    if ($gen -eq 'Unknown') { $warn += 'GPU not recognized (needs AMD RX 6000 or newer)' }
    [pscustomobject]@{
        Gpu = $name; Gen = $gen
        VramGB = [math]::Round($vram / 1GB)
        RamGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
        Threads = [Environment]::ProcessorCount
        Cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
        Warning = $warn -join '; '
    }
}

# ---------- settings ----------
$Defaults = [ordered]@{
    GameDir = ''; Quality = 'Auto'; Resolution = 'Auto'; Console = 'Auto'; FrameRate = 'Locked 30'; RayTracing = 'Off'
    Window = 'Borderless'; Overlay = 'Off'; Mouse = 'On'; Performance = 'Off'; Upscaler = 'Auto'; UpscaleQuality = 'Performance'; FrameGen = 'Off'; Precompile = 'On'; Ultrawide = 'Off'; SkipIntro = 'Off'; Extra = ''
}
function Load-Settings {
    $s = [ordered]@{}; foreach ($k in $Defaults.Keys) { $s[$k] = $Defaults[$k] }
    if (Test-Path $Ini) { Get-Content $Ini | Where-Object { $_ -match '^(\w+)=(.*)$' } | ForEach-Object { $s[$Matches[1]] = $Matches[2] } }
    if (-not $s.GameDir) {
        foreach ($d in @((Split-Path $Root), $Root)) { if (Test-Path -LiteralPath (Join-Path $d $GameExeName)) { $s.GameDir = $d; break } }
    }
    $s
}
function Save-Settings($s) { $s.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" } | Set-Content $Ini -Encoding UTF8 }

# Proven base (RAZDA4A-XEN balanced profile): every tier starts here.
$Base = [ordered]@{
    VICTORY_FSR_PC = 1; VICTORY_AMBIENT = 0.75; VICTORY_AMBIENT_AIR = 1.5; VICTORY_AMBIENT_REFLECT = 1.0; VICTORY_SCALAR_SPLITS = 0
    VICTORY_FRAMEGEN_AHEAD = 1; VICTORY_FRAMEGEN_HUDLESS = 1; VICTORY_COMPUTE_WAIT_MS = 5000; VICTORY_COMPUTE_LATE_WAIT_MS = 400
    VICTORY_HELPER_PRIORITY = 1; VICTORY_SUBMIT_FRAMES = 2; VICTORY_CARD_STEPS = 2; VICTORY_PLACED_ORDER = 1; VICTORY_FETCH_CHECK = 1
    VICTORY_TEXTURE_NO_WAIT = 1; VICTORY_TEXTURE_LOOK_MS = 350; VICTORY_RELAY = 2; VICTORY_WIDE_BACK = 1; VICTORY_WIDE_SPIN = 100
    VICTORY_CARD_REHASH_RUNS = 1; VICTORY_JOIN_COPIES = 1; VICTORY_JOIN_BARRIERS = 1; VICTORY_UP_QUEUE = 1; VICTORY_INDIRECT_WINDOW = 0
    VICTORY_RELAY_COPY = 1; VICTORY_INDIRECT_BATCH = 1; VICTORY_MAP_THREADS = 1; VICTORY_CARD_AWAKE = 1; VICTORY_SHOW_AFTER = 1
    VICTORY_KEEP_SHOWN = 2; VICTORY_TEXTURE_AWAY_MS = 10000; VICTORY_THIN = 1; VICTORY_THIN_THREADS = 4; VICTORY_LAND_THREADS = 3
    VICTORY_LAND_SKIP = 1; VICTORY_JOIN_PARTS = 16; VICTORY_UPLOAD_AHEAD = 1; VICTORY_HOLES_ONCE = 30; VICTORY_FILE_CACHE = 1
    # GPU writes stay on the card (fast); the CPU's own stores go up dword by dword so they never
    # overwrite what shaders wrote beside them (corrupted meshes otherwise). A larger minimum size
    # also avoids that, but its copy-backs are much slower.
    VICTORY_WC_NO_BACK = 1; VICTORY_WC_KEEP_STORES = 1
    VICTORY_CLOSED_PLAN = 1; VICTORY_PORT_JOURNAL = 1; VICTORY_PORT_GUARD = 1; VICTORY_PORT_DESCRIPTORS = 1
    VICTORY_SWEEP_ASYNC = 1; VICTORY_LIBRARY = 1; VICTORY_LIBRARY_STORE_LATER = 1; VICTORY_LIBRARY_SAVE_S = 60; VICTORY_PIPELINE_BOOK = 1
    VICTORY_PIPELINE_WORKERS = 4; VICTORY_RESIDENCY = 1; VICTORY_SEGMENT_TIGHT = 92; VICTORY_STAGING_IDLE_MS = 1500
    VICTORY_WINDOW_IDLE_MS = 2500; VICTORY_SCRATCH_SPARE_MB = 128; VICTORY_READ_KEEP_MB = 16; VICTORY_WAIT_RESIDENT = 'textures'
    VICTORY_KEEP_FREED = 0; VICTORY_LIST_IDLE_MOST = 1024; VICTORY_LIST_IDLE_TRIM_S = 60; VICTORY_LATE_WAIT_LISTS = 160
    VICTORY_BURY_LAG = 4; VICTORY_SNAPSHOT_POOL = 32; VICTORY_MEMORY_MAP = 0; VICTORY_FILE_PHYSICAL = 'auto'
    VICTORY_STAGING_BAR = 0; VICTORY_SEND_BAR = 0
    VICTORY_VIEW_HEAP_BITS = 22          # hazza: larger descriptor heap so dense scenes never refuse draws
    VICTORY_SKIP_PIPELINES = '240cb516c1af0bc3'   # RDNA4 driver crash in one hair-shadow shader
    VICTORY_KBM_PC = 1; VICTORY_PANEL = 1
    # Game buffers used in place on the card instead of copied back every frame (far less copy
    # time per frame), FSR 4 Performance, title-thread fill.
    VICTORY_PORT_CONSTANTS = 1; VICTORY_PORT_ALL = 1; VICTORY_CARD_BUFFERS_MIN_MB = 1; VICTORY_WINDOW_KB = 512
    # Constant views read in place, not copied into each list's scratch (less shared memory).
    VICTORY_PORT_CBV = 1
    VICTORY_FSR_4K = 'performance'; VICTORY_FILL_TITLE = 2
    # mimalloc gives freed memory back at once instead of holding it: steadier frames, lower peak RAM.
    MIMALLOC_PURGE_DELAY = 0; MIMALLOC_ARENA_EAGER_COMMIT = 0
    # Windows in CPU-mapped card memory: the default policy lets them grow until the GPU slows down; capped.
    VICTORY_WINDOWS_BAR_MB = 1024; VICTORY_CARD_WINDOWS_MB = 2560
    # Keep kernel section pool commit off by default (Win11 + RX 9070 XT leaks SharedCommittedPages on OpenExistingHeapFromFileMapping).
    VICTORY_POOL_COMMIT = 0
}

# Tier: what this PC gets. Returns env overrides and a one-line summary.
function Get-Tier($hw, $s, [bool]$NoMod = $false) {
    $e = [ordered]@{}
    $q = $s.Quality
    if ($q -eq 'Auto') { $q = if ($hw.VramGB -ge 16) { 'High' } elseif ($hw.VramGB -ge 12) { 'Medium' } else { 'Low' } }
    switch ($q) {
        # Leave headroom under the VRAM budget: Windows can shrink the budget during play, and what
        # does not fit spills into system RAM, where the GPU reads it slowly over PCIe (textures load
        # late or stay black). Texture room/keep and window caps below the base's policy corrupted textures.
        'High'   { $e.VICTORY_TEXTURE_MAX = 1024; $e.VICTORY_CARD_BUFFERS_MB = 512 }
        'Medium' { $e.VICTORY_TEXTURE_MAX = 1024; $e.VICTORY_TEXTURE_ROOM_PERCENT = 75; $e.VICTORY_TEXTURE_KEEP_PERCENT = 60
                   $e.VICTORY_CARD_BUFFERS_MB = 1024; $e.VICTORY_CARD_WINDOWS_MB = 768; $e.VICTORY_CARD_WINDOWS_PERCENT = 70
                   $e.VICTORY_CARD_ROOM_FOR_TARGETS_MB = 2560 }
        'Low'    { # fits 8 GB cards (RX 7600 / RX 6600)
                   $e.VICTORY_TEXTURE_MAX = 512; $e.VICTORY_TEXTURE_KEEP_PERCENT = 40; $e.VICTORY_TEXTURE_ROOM_PERCENT = 65
                   $e.VICTORY_TEXTURE_STAGE_MB = 64; $e.VICTORY_CARD_BUFFERS_MIN_KB = 128; $e.VICTORY_CARD_BUFFERS_MB = 768
                   $e.VICTORY_CARD_ROOM_FOR_TARGETS_MB = 2048; $e.VICTORY_SEGMENT_TIGHT = 85; $e.VICTORY_WINDOW_BUDGET_MB = 96
                   $e.VICTORY_CARD_WINDOWS_MB = 384; $e.VICTORY_CARD_WINDOWS_PERCENT = 65 }
    }
    # RAM: every PC gets the lean pools. The game's own memory is backed by a file on the SSD only on
    # PCs under 24 GB (less commit, at the cost of disk reads): on 32 GB it went out to disk and came
    # back while the world streamed in, frames of 200+ ms while moving.
    if ($hw.RamGB -lt 24) { $e.VICTORY_FILE_PHYSICAL = 1 } else { $e.VICTORY_FILE_PHYSICAL = 0 }
    $e.VICTORY_LIST_IDLE_MOST = 128; $e.VICTORY_LIST_IDLE_TRIM_S = 30
    $e.VICTORY_LATE_WAIT_LISTS = 128; $e.VICTORY_SNAPSHOT_POOL = 24; $e.VICTORY_STAGING_MAX_MB = 96
    $e.VICTORY_STAGING_IDLE_MS = 1000; $e.VICTORY_WINDOW_IDLE_MS = 2000
    # Copies of title memory in the card's memory nothing read for 30 s go (they were kept ten minutes): beach
    # save, RX 9070 XT, VRAM 11.7-11.8 -> 11.1 GB and 0.3 GB less RAM, fps the same (2 runs).
    $e.VICTORY_CARD_WINDOW_IDLE_MS = 30000
    $e.VICTORY_READ_KEEP_MB = 8
    # Upload spares stay 128 MB: at 8/24 MB every frame made its upload memory anew (~330 buffers a
    # second, GBs zeroed), which cost p10 fps and slow frames and raised peak RAM, not lowered it.
    $e.VICTORY_SEND_SPARE_MB = 128; $e.VICTORY_SCRATCH_SPARE_MB = 128
    # CPU: worker threads by core count (6-core parts keep 2 pipeline workers, the game needs the rest).
    $t = $hw.Threads
    $e.VICTORY_PIPELINE_WORKERS = [math]::Max(2, [math]::Min(6, [int]($t / 4)))
    # List translation: more threads on big CPUs (4 cannot keep up there), fewer on smaller ones.
    if ($t -ge 16) { $e.VICTORY_THIN_THREADS = 8; $e.VICTORY_LAND_THREADS = 4 }
    elseif ($t -ge 12) { $e.VICTORY_THIN_THREADS = 6 }
    if ($t -lt 12) { $e.VICTORY_THIN_THREADS = 4; $e.VICTORY_LAND_THREADS = 2; $e.VICTORY_JOIN_PARTS = 12 }
    if ($t -le 12) { $e.VICTORY_HELPER_PRIORITY = 0; $e.VICTORY_SUBMIT_FRAMES = 1 }

    # Console profile: Series X (less flicker, fuller LODs) needs 32 GB RAM and a 16 GB card;
    # Series S makes the title itself use less memory (16 GB RAM PCs).
    $cp = $s.Console -replace ' \(.*$', ''
    # Auto is Series S: Series X halves fps while driving (same build: 16.5 vs 30.0 median); pick it by hand.
    if ($cp -eq 'Auto') { $cp = 'Series S' }
    $console = if ($cp -eq 'Series X') { 'series-x' } else { 'series-s' }
    # FSR 4K swaps in a Series X frontend: with Series S the title exits at start.
    if ($console -eq 'series-s') { $e.VICTORY_FSR_4K = '0' }
    # Output size. Each profile has its own: Series S 1080p (PC FSR from 720p), Series X 4K (PC FSR to 4K); the
    # title ignores the size DXGI reports. Another size, or an ultrawide monitor, is made by the VI-Ultrawide mod
    # (Get-ResolutionMod): the game renders at it and lays out its HUD for it, with its own upscaler (its FSR only
    # has tables for the profile's own size, so the PC FSR and frame generation are not used then).
    $natural = if ($console -eq 'series-x') { '4K' } else { '1080p' }
    $pick = $s.Resolution
    $size = $null
    if (-not $NoMod) {
        # (A saved 'Auto' from v2026.11.30.3-.6 counts as Off: the mod can break the pause map.)
        if ($s.Ultrawide -eq 'On' -and (Test-WideScreen)) {
            $pb = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
            $size = "$($pb.Width)x$($pb.Height)"
        } elseif ($pick -in '1080p', '1440p', '4K' -and $pick -ne $natural) {
            $size = switch ($pick) { '4K' { '3840x2160' } '1440p' { '2560x1440' } default { '1920x1080' } }
        }
    }
    $custom = [bool]$size
    # Series X: the PC FSR (and frame generation) upscale to the mod's size too (victory.exe selects FidelityFX
    # after the mod patched). Series S: its FSR only knows 1080p, so the game's own upscaler runs there.
    $ownUp = $custom -and $console -ne 'series-x'
    if ($custom) {
        $e.VICTORY_DISPLAY_MODE = $size
        $e.VICTORY_ULTRAWIDE_DLL = $UwDll
        if ($ownUp) { $e.VICTORY_FSR_4K = '0' }
        $res = "$size $cp"
    } else {
        # (What DXGI reports, for the window: 1440p on 16 GB+ cards with Auto, as before.)
        $dm = if ($pick -eq 'Auto') { if ($hw.VramGB -ge 16) { '1440p' } else { '1080p' } } else { $pick }
        $e.VICTORY_DISPLAY_MODE = switch ($dm) { '4K' { '3840x2160' } '1440p' { '2560x1440' } default { '1920x1080' } }
        $res = "$natural $cp"
    }

    # Upscaler: FSR 4 (RDNA4 / RX 9000) or FSR 3.1 (any card) at the chosen quality; Off = the game's own.
    $up = ($s.Upscaler -replace ' \(.*$', '')
    if ($up -eq 'Auto') { $up = if ($hw.Gen -in 'RDNA4', 'RDNA3', 'RDNA2') { 'FSR 4' } else { 'FSR 3' } }
    # FSR 4: RX 9000 always; RX 7000 / RX 6000 with a 2026 driver (AMD's INT8 FSR 4.1). The runtime asks the
    # driver and falls back to FSR 3.1 by itself when the card is not offered FSR 4 (said in the log).
    if ($up -eq 'FSR 4' -and $hw.Gen -notin 'RDNA4', 'RDNA3', 'RDNA2') { $up = 'FSR 3' }
    if ($up -eq 'Off') { $e.VICTORY_FSR_4K = '0'; $e.VICTORY_FSR_PC = 0 }
    else {
        if ($up -eq 'FSR 3') { $e.VICTORY_FSR_VERSION = 3 }
        if ($e.VICTORY_FSR_4K -ne '0') { $e.VICTORY_FSR_4K = $s.UpscaleQuality.ToLower() }
    }
    # Frame generation needs the PC upscaler. FG 4 (ML) on RDNA2-4: the game falls back to FG 3 itself when the driver lacks it.
    $fg = ($s.FrameGen -replace ' \(.*$', '')
    # FG 4 (ML) is the driver's, RX 9000 only: on RX 6000/7000 it is refused and the game uses FG 3 itself.
    if ($fg -eq 'Auto') { $fg = if ($hw.Gen -eq 'RDNA4') { 'FSR 4 FG' } else { 'FSR 3 FG' } }
    if ($s.FrameRate -eq 'Locked 30 + Frame Gen' -and $fg -eq 'Off') { $fg = 'FSR 3 FG' }
    if ($fg -eq 'FSR 4 FG' -and $hw.Gen -notin 'RDNA4', 'RDNA3', 'RDNA2') { $fg = 'FSR 3 FG' }
    if ($up -eq 'Off') { $fg = 'Off' }
    if ($ownUp) {
        # The game's own upscaler at this size (see the output size above): no PC FSR, no frame generation.
        $fg = 'Off'; $e.VICTORY_FIDELITYFX_FRAMEGEN = 0
        $up = "game's own upscaler (PC FSR at this size: Series X)"
    }
    $res = "$res, $up"
    if ($fg -ne 'Off') { $res = "$res + $fg" }
    switch ($s.FrameRate) {
        'Locked 30'              { $e.VICTORY_FRAME_INTERVAL_MS = 33.333; $e.VICTORY_FIDELITYFX_FRAMEGEN = 0; $e.VICTORY_VSYNC = 0; $e.VICTORY_ALLOW_TEARING = 1 }
        'Locked 30 + Frame Gen'  { $e.VICTORY_FRAME_INTERVAL_MS = 33.333; $e.VICTORY_FIDELITYFX_FRAMEGEN = 1; $e.VICTORY_VSYNC = 0; $e.VICTORY_ALLOW_TEARING = 1 }
        'Uncapped (unstable)'    { $e.VICTORY_FRAME_INTERVAL_MS = 16.667; $e.VICTORY_FIDELITYFX_FRAMEGEN = 0; $e.VICTORY_VSYNC = 0; $e.VICTORY_ALLOW_TEARING = 1 }
    }
    $e.VICTORY_FIDELITYFX_FRAMEGEN = switch ($fg) { 'FSR 3 FG' { 1 } 'FSR 4 FG' { 4 } default { 0 } }
    switch ($s.RayTracing) { 'Software' { $e.VICTORY_BVH_BUILDER = 1 } }
    $e.VICTORY_WINDOW_MODE = if ($s.Window -eq 'Borderless') { 'borderless' } else { 'windowed' }
    if ($s.Mouse -eq 'Off') { $e.VICTORY_KBM_PC = 0 }
    if ($s.Overlay -eq 'Off') { $e.VICTORY_PANEL = 0 }
    # Performance mode: less memory (RAM, VRAM, shared GPU memory) and steadier frames for some picture:
    # smaller textures, native output instead of FSR to 4K, tight pools.
    if ($s.Performance -eq 'On') {
        $e.VICTORY_TEXTURE_MAX = 512; $e.VICTORY_FSR_4K = '0'
        $e.VICTORY_STAGING_MAX_MB = 96
        $e.VICTORY_READ_KEEP_MB = 8; $e.VICTORY_LIST_IDLE_MOST = 128
        # On Series X the PC upscaler only runs as FSR to 4K, so with it off there is no FSR and no frame gen.
        if ($console -eq 'series-x' -and $up -ne 'Off') {
            $e.VICTORY_FIDELITYFX_FRAMEGEN = 0
            $res = "$cp, native (performance mode turns FSR and frame gen off on Series X)"
        }
        $res = "$res, performance mode"
    }   # F3 still shows it
    # Opt-in startup video skipping, using the runtime's existing Bink fast-forward support.
    $e.VICTORY_SKIP_INTRO = if ($s.SkipIntro -eq 'On') { 1 } else { 0 }
    # Advanced switches: KEY=value pairs separated by ';' (values may contain spaces).
    foreach ($kv in ($s.Extra -split ';')) { if ($kv.Trim() -match '^((?:VICTORY|MIMALLOC)_\w+)=(.*)$') { $e[$Matches[1]] = $Matches[2].Trim() } }
    [pscustomobject]@{ Env = $e; Console = $console; Summary = "$q quality, $res, $($s.FrameRate)" }
}

function Set-GameEnv($s, $tier) {
    Get-ChildItem env: | Where-Object Name -match '^(VICTORY|MIMALLOC)_' | ForEach-Object { Remove-Item "env:$($_.Name)" }
    $env:VICTORY_GAME_DIR = $s.GameDir
    $env:VICTORY_CACHE_DIR = "$Root\cache"; $env:VICTORY_DATA_DIR = "$Root\data"; $env:VICTORY_FIDELITYFX_DIR = "$Root\fidelityfx"
    $env:VICTORY_LOG = 'info'
    foreach ($m in @($Base, $tier.Env)) { foreach ($k in $m.Keys) { Set-Item "env:$k" ([string]$m[$k]) } }
}

# Checks shared by Play and Warm Shaders; says why when something is missing.
function Test-Ready($s) {
    if (-not (Test-Path -LiteralPath $Exe)) { Show-Msg "victory.exe is missing (checked: $($ExeCandidates -join ', ')).`nExtract the release zip again (some antivirus tools quarantine it), or build release." 'OK' 'Error' | Out-Null; return $false }
    if (-not $s.GameDir -or -not (Test-Path -LiteralPath (Join-Path $s.GameDir $GameExeName))) { Show-Msg "Pick the game folder first (the one with $GameExeName)." 'OK' 'Warning' | Out-Null; return $false }
    $running = @(Get-Process victory -ErrorAction SilentlyContinue)
    if ($running) {
        # A first launch can sit without a window for minutes while shaders compile, or hang; offer a way out.
        if ((Show-Msg "The game is already running (it may still be starting, or be stuck with no window).`n`nEnd it and start again?" 'YesNo' 'Question') -ne 'Yes') { return $false }
        $running | Stop-Process -Force -ErrorAction SilentlyContinue
        $running | Wait-Process -Timeout 10 -ErrorAction SilentlyContinue
    }
    $true
}

# A new release unpacked into a new folder starts with no saves: offer the newest saves found in a
# sibling folder (an older VIctory release next to this one). Copies, never moves.
function Copy-OldSaves {
    $rel = "data\$TitleId\saves"
    if (Test-Path -LiteralPath (Join-Path $Root $rel)) { return }
    $old = Get-ChildItem -LiteralPath (Split-Path $Root) -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -ne $Root -and (Test-Path -LiteralPath (Join-Path $_.FullName $rel)) } |
        Sort-Object { (Get-Item -LiteralPath (Join-Path $_.FullName $rel)).LastWriteTime } -Descending | Select-Object -First 1
    if (-not $old) { return }
    if ((Show-Msg "No saves in this folder yet. Copy your saves from`n$($old.FullName)?" 'YesNo' 'Question') -ne 'Yes') { return }
    New-Item -ItemType Directory -Force (Join-Path $Root "data\$TitleId") | Out-Null
    Copy-Item -LiteralPath (Join-Path $old.FullName $rel) (Join-Path $Root "data\$TitleId") -Recurse
}

# Ultrawide: on a monitor wider than 16:9 the community mod VI-Ultrawide (resolution, FOV, HUD) is fetched once
# from its own GitHub release, pinned and hash-checked, into ultrawide\. Not shipped with us. victory.exe loads it
# itself once the game is mapped (VICTORY_ULTRAWIDE_DLL): as a dxgi.dll beside the exe it starts too early, takes the
# AMD driver for the game and patches nothing.
$UwUrl = 'https://github.com/outcome/VI-Ultrawide/releases/download/v0.1.5/dxgi.dll'
$UwSha = 'A2FAC3F1BA58221868A5B5AAF85B8A532046F12987FD6A045A8B79D28103D2DC'
$UwDir = Join-Path $Root 'ultrawide'
$UwDll = Join-Path $UwDir 'vi-ultrawide.dll'
function Test-WideScreen {
    $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $b.Width / [double]$b.Height -gt 1.85
}
# The mod for `$size` ("WxH"): fetched once (pinned, hash-checked) and its options file told the size. $false:
# not there (offline, refused); the game then runs at the profile's own size.
function Get-ResolutionMod($size) {
    # An old copy beside the exe (earlier test builds) would load too early: move it into the folder.
    $old = Join-Path $Root 'dxgi.dll'
    if ((Test-Path -LiteralPath $old) -and (Get-FileHash -LiteralPath $old -Algorithm SHA256).Hash -eq $UwSha) {
        New-Item -ItemType Directory -Force $UwDir | Out-Null
        Move-Item -LiteralPath $old -Destination $UwDll -Force
    }
    if (-not (Test-Path -LiteralPath $UwDll)) {
        New-Item -ItemType Directory -Force $UwDir | Out-Null
        $tmp = "$UwDll.download"
        try {
            Invoke-WebRequest -Uri $UwUrl -OutFile $tmp -UseBasicParsing -TimeoutSec 30
            if ((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $UwSha) { throw 'hash mismatch' }
            Move-Item -LiteralPath $tmp -Destination $UwDll -Force
        } catch {
            Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
            Write-Warning "Resolution mod not set up ($($_.Exception.Message)); the game runs at its own size."
            return $false
        }
    }
    # Its options: the size, never its own guess; everything else (FOV, HUD size) stays as the player set it.
    $w, $h = $size -split 'x'
    $ini = Join-Path $UwDir 'uw-options.ini'
    $text = if (Test-Path -LiteralPath $ini) { [IO.File]::ReadAllText($ini) } else { '' }
    foreach ($kv in @(@('auto_res', 'false'), @('res_x', $w), @('res_y', $h))) {
        $pattern = "(?m)^[ \t]*$($kv[0])[ \t]*=.*$"
        if ($text -match $pattern) { $text = [regex]::Replace($text, $pattern, "$($kv[0]) = $($kv[1])") }
        else { $text += "`r`n$($kv[0]) = $($kv[1])`r`n" }
    }
    [IO.File]::WriteAllText($ini, $text)
    $true
}

function Start-Game($s, $hw) {
    if (-not (Test-Ready $s)) { return }
    if (-not $NoGui) { Copy-OldSaves }
    $tier = Get-Tier $hw $s
    if ($tier.Env.Contains('VICTORY_ULTRAWIDE_DLL') -and -not (Get-ResolutionMod $tier.Env.VICTORY_DISPLAY_MODE)) {
        $tier = Get-Tier $hw $s $true
    }
    Set-GameEnv $s $tier
    # Translate every shader and compile every pipeline earlier runs met before the game starts, so play
    # does not stutter on them. Both skip what is done (~1 s when nothing changed); after an update or a
    # driver change it takes minutes. Closing its window skips the rest; the game starts either way.
    # (A brand-new install has no pipelines recorded: the first session records them, later launches compile.)
    if ($s.Precompile -ne 'Off') {
        if ($f) { $f.Hide() }
        Start-Process -FilePath (New-PrepCmd $hw $false) -WorkingDirectory $Root -Wait
        if ($f) { $f.Show() }
    }
    New-Item -ItemType Directory -Force "$Root\logs" | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $env:VICTORY_LOG_FILE = "$Root\logs\run-$stamp.log"
    $env:VICTORY_FRAME_TIMES_FILE = "$Root\logs\frames-$stamp.csv"
    @("$($hw.Cpu) | $($hw.Threads) threads | $($hw.RamGB) GB RAM | $($hw.Gpu) $($hw.Gen) $($hw.VramGB) GB", $tier.Summary, "console=$($tier.Console)") +
        (Get-ChildItem env: | Where-Object Name -match '^(VICTORY|MIMALLOC)_' | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) |
        Set-Content "$Root\logs\settings-$stamp.txt"
    Start-Process -FilePath $Exe -WorkingDirectory $Root -ArgumentList @('run', '--console', $tier.Console, "`"$(Join-Path $s.GameDir $GameExeName)`"", '--execute')
}

# Temp batch file: translate all shaders (shaders.rpf + the game exe), then compile every recorded pipeline.
# Run from $Root; the game folder comes from VICTORY_GAME_DIR (set by Set-GameEnv) and is expanded inside
# quotes, so spaces, &, ^ and % in folder names are safe. Deletes itself when done.
function New-PrepCmd($hw, $pause) {
    $jobs = [math]::Max(2, [int]($hw.Threads * 2 / 3))
    $cmd = Join-Path $env:TEMP "victory-prep-$(Get-Random).cmd"
    $exeCmd = $Exe -replace '%', '%%'
    $end = if ($pause) { @('echo.', 'echo Done. You can close this window.', 'pause') } else { @() }
    @('@echo off', 'title Preparing shaders (first time after an update: several minutes)',
      'echo Step 1/2: translating shaders (skips what is done)...',
      "`"$exeCmd`" shaders `"%VICTORY_GAME_DIR%\shaders.rpf`" `"%VICTORY_GAME_DIR%\$GameExeName`"",
      'echo Step 2/2: compiling pipelines (skips what is done)...',
      "`"$exeCmd`" warm --jobs $jobs") + $end + @('(goto) 2>nul & del "%~f0"') | Set-Content -LiteralPath $cmd -Encoding ASCII
    $cmd
}

function Start-Warm($s, $hw) {
    if (-not (Test-Ready $s)) { return }
    Set-GameEnv $s (Get-Tier $hw $s)
    Start-Process -FilePath (New-PrepCmd $hw $true) -WorkingDirectory $Root
}

function Reset-Shaders {
    if (Get-Process victory -ErrorAction SilentlyContinue) { Show-Msg 'Close the game first, then use Fix Shaders.' 'OK' 'Warning' | Out-Null; return }
    if (-not (Test-Path -LiteralPath "$Root\cache")) { Show-Msg 'There is no shader cache to reset. Run Warm Shaders to build one.' | Out-Null; return }
    $old = "$Root\cache-old-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    Move-Item -LiteralPath "$Root\cache" $old
    # Keep only the newest moved-aside cache (names sort by time).
    Get-ChildItem -LiteralPath $Root -Directory -Filter 'cache-old-*' | Sort-Object Name -Descending | Select-Object -Skip 1 | Remove-Item -Recurse -Force
    Show-Msg "Shader cache moved to $(Split-Path $old -Leaf). Run Warm Shaders next." | Out-Null
}

function Import-Save {
    $d = New-Object Windows.Forms.OpenFileDialog -Property @{ Filter = 'Save (zip)|*.zip'; Title = 'Pick a save zip (SARCxxxx~...zip)' }
    if ($d.ShowDialog() -ne 'OK') { return }
    $slot = Join-Path $Root "data\$TitleId\saves\0009000000000001\00000000-0000-0000-0000-0000$($TitleId.ToLower())"
    $tmp = Join-Path $env:TEMP "victory-save-$(Get-Random)"
    try {
        Expand-Archive -LiteralPath $d.FileName -DestinationPath $tmp
        $dirs = @(Get-ChildItem -LiteralPath $tmp -Directory -Recurse | Where-Object Name -match '^(SARC\d+|Player)~')
        if (-not $dirs.Count) { Show-Msg 'No save slots found in that zip (expected SARC...~ or Player~ folders). Nothing was imported.' 'OK' 'Error' | Out-Null; return }
        # Replace the whole save, never merge: leftover SARC folders (or .bak copies) beside the imported
        # ones make the game reject the slot. The previous save goes to data\save-backup-<time>, outside
        # the folders the game reads; so does its storage folder when the zip brings one.
        $backup = Join-Path $Root "data\save-backup-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        if (Test-Path -LiteralPath $slot) { New-Item -ItemType Directory -Force $backup | Out-Null; Move-Item -LiteralPath $slot (Join-Path $backup 'slot') }
        New-Item -ItemType Directory -Force $slot | Out-Null
        foreach ($x in $dirs) { Copy-Item -LiteralPath $x.FullName (Join-Path $slot $x.Name) -Recurse }
        $storage = @(Get-ChildItem -LiteralPath $tmp -Directory -Recurse | Where-Object Name -eq 'storage') | Select-Object -First 1
        if ($storage) {
            $to = Join-Path $Root "data\$TitleId\storage"
            if (Test-Path -LiteralPath $to) { New-Item -ItemType Directory -Force $backup | Out-Null; Move-Item -LiteralPath $to (Join-Path $backup 'storage') }
            Copy-Item -LiteralPath $storage.FullName $to -Recurse
        }
        $kept = if (Test-Path -LiteralPath $backup) { "`nThe previous save was moved to $backup." } else { '' }
        Show-Msg "Imported $($dirs.Count) save folder(s)$(if ($storage) { ' and storage' }).$kept" | Out-Null
    } catch { Show-Msg "Import failed: $($_.Exception.Message)" 'OK' 'Error' | Out-Null }
    finally { if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue } }
}

# Tags like v2026.11.28 or v1.2.3(-beta) -> [version]; anything else -> $null.
function ConvertTo-Version($tag) { if ("$tag" -match '^v?(\d+(\.\d+){1,3})') { [version]$Matches[1] } }

function Check-Update {
    try { $r = Invoke-RestMethod "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ 'User-Agent' = 'victory-launcher' } -TimeoutSec 10 }
    catch {
        $code = try { [int]$_.Exception.Response.StatusCode } catch { 0 }
        if ($code -eq 404) { Show-Msg 'No releases published yet.' | Out-Null } else { Show-Msg "Could not check for updates: $($_.Exception.Message)" 'OK' 'Warning' | Out-Null }
        return
    }
    $tag = $r.tag_name
    if (-not $tag) { Show-Msg 'No releases published yet.' | Out-Null; return }
    $latest = ConvertTo-Version $tag; $mine = ConvertTo-Version $Version
    if (-not $Version) {
        if ((Show-Msg "Latest release is $tag. Your version is unknown (no version.txt). Open the download page?" 'YesNo' 'Question') -eq 'Yes') { Start-Process $r.html_url }
    } elseif ($latest -and $mine) {
        if ($latest -gt $mine) {
            if ((Show-Msg "New version $tag (you have $Version). Open the download page?" 'YesNo' 'Question') -eq 'Yes') { Start-Process $r.html_url }
        } else { Show-Msg "You have the latest version ($Version)." | Out-Null }
    } elseif ($tag -eq $Version) { Show-Msg "You have the latest version ($Version)." | Out-Null }
    else { Show-Msg "Latest release is $tag, you have $Version (these versions cannot be compared)." | Out-Null }
}

# ---------- window ----------
# The .cmd starts PowerShell hidden, so any startup error is shown in a message box.
try {
$hw = Get-Hardware
$s = Load-Settings
if ($NoGui) { Start-Game $s $hw; exit }
if ($Warm) {
    if (-not (Test-Ready $s)) { exit 1 }
    Set-GameEnv $s (Get-Tier $hw $s); $p = Start-Process -FilePath (New-PrepCmd $hw $false) -WorkingDirectory $Root -NoNewWindow -Wait -PassThru; exit $p.ExitCode
}

$Red = [Drawing.Color]::FromArgb(237, 28, 36); $Dark = [Drawing.Color]::FromArgb(20, 20, 22)
$Panel = [Drawing.Color]::FromArgb(38, 38, 42); $Text = [Drawing.Color]::FromArgb(230, 230, 232); $Muted = [Drawing.Color]::FromArgb(150, 150, 156)
$f = New-Object Windows.Forms.Form -Property @{ Text = "VIctory $Version".Trim(); Size = '520,620'; StartPosition = 'CenterScreen'; FormBorderStyle = 'FixedSingle'; MaximizeBox = $false; BackColor = $Dark; ForeColor = $Text; Font = New-Object Drawing.Font('Segoe UI', 10) }
$title = New-Object Windows.Forms.Label -Property @{ Text = 'VIctory'; Font = New-Object Drawing.Font('Segoe UI Semibold', 22); ForeColor = $Red; Location = '20,12'; AutoSize = $true }
$vramText = if ($hw.VramGB) { "$($hw.VramGB) GB" } else { 'VRAM ?' }
$hwText = "$($hw.Gpu) ($($hw.Gen), $vramText)`n$($hw.Cpu), $($hw.RamGB) GB RAM"
if ($hw.Warning) { $hwText += "`nWarning: $($hw.Warning)" }
$hwl = New-Object Windows.Forms.Label -Property @{ Text = $hwText; ForeColor = $Muted; Location = '22,58'; Size = $(if ($hw.Warning) { '470,52' } else { '470,40' }) }
$f.Controls.AddRange(@($title, $hwl))

$y = 110
$boxes = @{}
# Hover help (also shown when hovering the row's name).
$tips = New-Object Windows.Forms.ToolTip -Property @{ AutoPopDelay = 30000; InitialDelay = 300; ReshowDelay = 100 }
$help = @{
    Console     = "Series S (Auto picks it): recommended. Steadier fps, less memory, vehicle damage and physics look right.`nSeries X: fuller detail, but heavier (often ~20 fps), uses more video memory, and damaged cars can show stretched panels.`nSwitch back to Series S if anything looks wrong."
    Resolution  = "Auto: the profile's own size: Series S 1080p (PC FSR from 720p), Series X 4K (PC FSR to 4K).`nAnother size: the game renders and lays out its HUD for it (the free VI-Ultrawide mod, downloaded once). On Series X the PC FSR and frame generation upscale to it; on Series S the game's own upscaler runs (its FSR only knows 1080p)."
    Upscaler    = "FSR 4 / FSR 3: the PC upscaler (sharper, needed for frame generation).`nFSR 4 runs on RX 9000, and on RX 7000 / RX 6000 with a 2026 AMD driver (slower there than FSR 3; falls back to FSR 3 if the driver does not offer it). Auto picks FSR 4 on RX 6000 and newer (FSR 3 where the driver has no FSR 4).`nOff: the game's own built-in upscaler runs instead. It can ghost (trails behind moving things)."
    UpscaleQuality = "Series X only (its PC FSR to 4K). On Series S the game itself renders 720p for 1080p, which the overlay shows as FSR4 QUALITY whatever is picked here."
    FrameGen    = "Needs the Upscaler on. Doubles the frames you see, not the game speed.`nBelow about 25 real fps it smears moving objects."
    Performance = "Uses less video memory and RAM: textures at most 512 px, smaller spare buffers.`n`nOn Series X it also turns OFF FSR and frame generation (the PC FSR there only runs as FSR to 4K, which needs the memory). Upscaler, Upscale quality and Frame generation then do nothing.`n`nLeave it off on 16 GB cards and PCs with 32 GB of RAM."
    Ultrawide   = "Off by default (the mod can break the pause map). On: on a monitor wider than 16:9 (21:9, 32:9) the game runs at the monitor's size with the right FOV and HUD (the free VI-Ultrawide mod, downloaded once).`nWith FSR and frame generation there: Series X profile. On Series S the game's own upscaler runs.`nOff: the profile's own size, shown with bars."
    Precompile  = "Before every start, compiles the shaders earlier sessions met, so play does not stutter.`nAbout a second when nothing changed; several minutes after an update or a driver update."
}
function Add-Row($label, $key, $items) {
    $l = New-Object Windows.Forms.Label -Property @{ Text = $label; Location = "22,$($script:y + 3)"; Size = '150,24' }
    $c = New-Object Windows.Forms.ComboBox -Property @{ DropDownStyle = 'DropDownList'; Location = "180,$script:y"; Size = '300,26'; BackColor = $Panel; ForeColor = $Text; FlatStyle = 'Flat' }
    $c.Items.AddRange($items); $c.SelectedItem = $s[$key]
    if ($c.SelectedIndex -lt 0) {
        $base = "$($s[$key])" -replace ' \(.*$', ''
        $same = @($items | Where-Object { ($_ -replace ' \(.*$', '') -eq $base })
        if ($same) { $c.SelectedItem = $same[0] } else { $c.SelectedIndex = 0 }
    }
    if ($help[$key]) { $tips.SetToolTip($l, $help[$key]); $tips.SetToolTip($c, $help[$key]); $l.Text += ' (?)' }
    $f.Controls.AddRange(@($l, $c)); $script:boxes[$key] = $c; $script:y += 36
}
Add-Row 'Quality' 'Quality' @('Auto', 'High', 'Medium', 'Low')
Add-Row 'Resolution' 'Resolution' @('Auto', '1080p', '1440p', '4K')
Add-Row 'Console profile' 'Console' @('Auto', 'Series S', 'Series X (heavier)')
if ($s.Console -like 'Series X*') { $boxes.Console.SelectedItem = 'Series X (heavier)' }
Add-Row 'Frame rate' 'FrameRate' @('Locked 30', 'Uncapped (unstable)')
if ($s.Upscaler -like 'FSR 4*') { $s.Upscaler = 'FSR 4' }
Add-Row 'Upscaler' 'Upscaler' @('Auto', 'FSR 4', 'FSR 3', 'Off')
Add-Row 'Upscale quality' 'UpscaleQuality' @('Performance', 'Balanced', 'Quality')
Add-Row 'Frame generation' 'FrameGen' @('Off', 'Auto (newest for this card)', 'FSR 3 FG', 'FSR 4 FG')
Add-Row 'Ray tracing' 'RayTracing' @('Off', 'Software')
Add-Row 'Window' 'Window' @('Borderless', 'Windowed')
Add-Row 'Ultrawide' 'Ultrawide' @('Off', 'On')
Add-Row 'F3 overlay at start' 'Overlay' @('Off', 'On')
Add-Row 'Mouse and keyboard' 'Mouse' @('On', 'Off')
Add-Row 'Performance mode' 'Performance' @('Off', 'On')
Add-Row 'Compile shaders first' 'Precompile' @('On', 'Off')

$skipIntro = New-Object Windows.Forms.CheckBox -Property @{ Text = 'Skip intro movie'; Location = "22,$y"; Size = '458,26'; ForeColor = $Text; Checked = ($s.SkipIntro -eq 'On') }
$tips.SetToolTip($skipIntro, 'Fast-forwards startup videos before gameplay. In-game cutscenes are unaffected.')
$f.Controls.Add($skipIntro); $y += 36

$gl = New-Object Windows.Forms.Label -Property @{ Text = 'Game folder'; Location = "22,$($y + 3)"; Size = '150,24' }
$gt = New-Object Windows.Forms.TextBox -Property @{ Text = $s.GameDir; Location = "180,$y"; Size = '230,26'; BackColor = $Panel; ForeColor = $Text; BorderStyle = 'FixedSingle' }
$gb = New-Object Windows.Forms.Button -Property @{ Text = '...'; Location = "415,$($y - 1)"; Size = '65,28'; FlatStyle = 'Flat'; BackColor = $Panel }
$gb.Add_Click({ $d = New-Object Windows.Forms.FolderBrowserDialog; if ($d.ShowDialog() -eq 'OK') { $gt.Text = $d.SelectedPath } })
$f.Controls.AddRange(@($gl, $gt, $gb)); $y += 36
$xl = New-Object Windows.Forms.Label -Property @{ Text = 'Advanced switches'; Location = "22,$($y + 3)"; Size = '150,24' }
$xt = New-Object Windows.Forms.TextBox -Property @{ Text = $s.Extra; Location = "180,$y"; Size = '300,26'; BackColor = $Panel; ForeColor = $Text; BorderStyle = 'FixedSingle' }
$f.Controls.AddRange(@($xl, $xt)); $y += 44

$tierl = New-Object Windows.Forms.Label -Property @{ Location = "22,$y"; Size = '460,22'; ForeColor = $Muted }
$f.Controls.Add($tierl); $y += 30
# Read-Form only updates $s; victory.ini is written on Play, Warm Shaders and close.
function Read-Form {
    foreach ($k in $boxes.Keys) { $s[$k] = [string]$boxes[$k].SelectedItem }
    $s.SkipIntro = if ($skipIntro.Checked) { 'On' } else { 'Off' }
    $s.GameDir = $gt.Text.Trim(); $s.Extra = $xt.Text.Trim()
}
function Show-Tier {
    Read-Form
    $t = Get-Tier $hw $s
    $tierl.Text = 'This PC: ' + $t.Summary
    # Upscale quality is the PC FSR's to 4K, Series X only: on Series S the game picks 720p for 1080p itself.
    $boxes.UpscaleQuality.Enabled = ($t.Console -eq 'series-x')
}
foreach ($c in $boxes.Values) { $c.Add_SelectedIndexChanged({ Show-Tier }) }

$play = New-Object Windows.Forms.Button -Property @{ Text = 'PLAY'; Location = "22,$y"; Size = '458,48'; FlatStyle = 'Flat'; BackColor = $Red; ForeColor = 'White'; Font = New-Object Drawing.Font('Segoe UI Semibold', 14) }
$play.FlatAppearance.BorderSize = 0
$play.Add_Click({ Read-Form; Save-Settings $s; Start-Game $s $hw })
$f.Controls.Add($play); $y += 58
$btns = @(
    @('Warm Shaders', { Read-Form; Save-Settings $s; Start-Warm $s $hw }), @('Fix Shaders', { Reset-Shaders }), @('Import Save', { Import-Save }),
    @('Logs', { New-Item -ItemType Directory -Force "$Root\logs" | Out-Null; Start-Process "$Root\logs" }), @('Updates', { Check-Update })
)
$x = 22
foreach ($b in $btns) {
    $bt = New-Object Windows.Forms.Button -Property @{ Text = $b[0]; Location = "$x,$y"; Size = '88,32'; FlatStyle = 'Flat'; BackColor = $Panel; ForeColor = $Text; Font = New-Object Drawing.Font('Segoe UI', 8.5) }
    $bt.FlatAppearance.BorderColor = [Drawing.Color]::FromArgb(70, 22, 26)
    $bt.Add_Click($b[1]); $f.Controls.Add($bt); $x += 92
}
$f.Add_FormClosing({ try { Read-Form; Save-Settings $s } catch { } })
Show-Tier
# Tall enough for every row and the buttons (the list of options grew past the old fixed height).
$f.ClientSize = New-Object Drawing.Size($f.ClientSize.Width, ($y + 32 + 16))
# Small or scaled screens: never taller than the screen (it scrolls instead), and on screen.
$work = [Windows.Forms.Screen]::PrimaryScreen.WorkingArea
if ($f.Height -gt $work.Height) { $f.AutoScroll = $true; $f.Height = $work.Height; $f.Width += 20 }
$f.StartPosition = 'Manual'
$f.Location = New-Object Drawing.Point(($work.X + [math]::Max(0, ($work.Width - $f.Width) / 2)), ($work.Y + [math]::Max(0, ($work.Height - $f.Height) / 2)))
[void]$f.ShowDialog()
[Environment]::Exit(0)   # also ends the -NoExit console the .cmd opened
} catch {
    [void][Windows.Forms.MessageBox]::Show("The launcher hit an error:`n`n$($_.Exception.Message)`n`n$($_.InvocationInfo.PositionMessage)", 'VIctory', 'OK', 'Error')
    [Environment]::Exit(1)
}
