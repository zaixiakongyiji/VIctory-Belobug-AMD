# Starts the title with the settings this fork is played with (README.md, "How to run it").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Fsr4K        PC FidelityFX at 3840x2160 (quality, balanced or performance): FSR 4.1.2 where AMD's SDK offers it for the card, FSR 3.1 otherwise
# -FrameGen     FidelityFX frame generation (0=off, 1/3=FSR 3 analytical FG, 4=FSR 4 ML FG; requires PC FidelityFX)
# -Build        target\diag (the default, the build all measurements are of) or target\release
#               Light DRED is requested by default for diag and requires --features diagnostics.
# -More         other settings: -More @{VICTORY_PANEL='1'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('quality', 'balanced', 'performance')][string]$Fsr4K,
    [ValidateSet('0', '1', '3', '4')][string]$FrameGen,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{}
)
$settings = @{
    VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_RELAY = '2'; VICTORY_WIDE_BACK = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    VICTORY_JOIN_COPIES = '1'; VICTORY_INDIRECT_WINDOW = '1'; VICTORY_RELAY_COPY = '1'; VICTORY_CARD_STEPS = '2'
    VICTORY_INDIRECT_BATCH = '2'; VICTORY_MAP_THREADS = '1'; VICTORY_TITLE_PRIORITIES = '0'; VICTORY_CARD_AWAKE = '1'
    VICTORY_SHOW_AFTER = '1'; VICTORY_AMBIENT = '0.8'
    # Keep kernel section pool commit off by default (Win11 + RX 9070 XT leaks SharedCommittedPages on OpenExistingHeapFromFileMapping).
    VICTORY_POOL_COMMIT = '0'
}
if ($Build -eq 'diag') { $settings.VICTORY_D3D12_DRED = 'light' }
if ($Safe) {
    $settings.VICTORY_UNDER_WIDE = '0'; $settings.VICTORY_LAND_ECHO = '0'
    $settings.VICTORY_PORT_CONSTANTS = '0'; $settings.VICTORY_PORT_DESCRIPTORS = '0'
    $settings.VICTORY_PORT_CBV = '0'; $settings.VICTORY_PORT_GUARD = '0'; $settings.VICTORY_PORT_JOURNAL = '0'
    $settings.VICTORY_CLOSED_PLAN = '0'
    $settings.VICTORY_THIN = '0'; $settings.VICTORY_UPLOAD_AHEAD = '0'; $settings.VICTORY_HELPER_PRIORITY = '0'
    $settings.VICTORY_PICKED_WRITES = '0'; $settings.VICTORY_PLACED_ORDER = '0'
} else {
    # High-perf AMD ports + RX 9070 XT & 8C/16T (Ryzen 7 5800X) defaults
    $settings.VICTORY_PORT_CONSTANTS = '1'; $settings.VICTORY_PORT_DESCRIPTORS = '1'
    $settings.VICTORY_PORT_CBV = '1'; $settings.VICTORY_PORT_GUARD = '1'; $settings.VICTORY_PORT_JOURNAL = '1'
    $settings.VICTORY_CLOSED_PLAN = '1'
    $settings.VICTORY_THIN = '1'; $settings.VICTORY_UPLOAD_AHEAD = '1'
    $settings.VICTORY_JOIN_PARTS = '4'; $settings.VICTORY_HELPER_PRIORITY = '0'
    $settings.VICTORY_CARD_BUFFERS_MIN_KB = '256'
    $settings.VICTORY_PICKED_WRITES = '1'; $settings.VICTORY_PLACED_ORDER = '1'
}
if ($RayTracing) { $settings.VICTORY_BVH_BUILDER = '1' }
if ($Fsr4K) { $settings.VICTORY_FSR_4K = $Fsr4K.ToLowerInvariant() }
if ($PSBoundParameters.ContainsKey('FrameGen')) {
    # fidelityfx.rs accepts '1' (FSR 3 analytical FG) and '4' (FSR 4 ML FG); map '3' alias to '1'.
    $fgMode = if ($FrameGen -eq '3') { '1' } else { $FrameGen }
    $settings.VICTORY_FIDELITYFX_FRAMEGEN = $fgMode
    if ($fgMode -ne '0' -and -not $Fsr4K) { $settings.VICTORY_FSR_PC = '1' }
}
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
try { & $victory run $Exe --execute } finally { Pop-Location }
