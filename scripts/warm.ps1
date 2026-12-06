# Pre-translates title shaders and pre-warms D3D12 driver pipelines with the
# exact shader/root-signature environment variables used by `scripts\play.ps1`,
# preventing cache-key mismatches (`VICTORY_PORT_CBV`, etc.) that cause live
# in-game compilation stalls.
#
# Usage:
#   .\scripts\warm.ps1
#   .\scripts\warm.ps1 -GameDir F:\work\vt_game -Build release -Jobs 6
param(
    [string]$GameDir = $env:VICTORY_GAME_DIR,
    [switch]$Safe,
    [ValidateSet('diag', 'release')][string]$Build = 'release',
    [int]$Jobs = 0,
    [int]$Limit = -1,
    [switch]$AllKnown,
    [switch]$Again,
    [switch]$SkipShaders,
    [switch]$HdrClamp,
    [hashtable]$More = @{}
)

$settings = @{
    VICTORY_POOL_COMMIT = '0'
}
if ($Safe) {
    $settings.VICTORY_PORT_CBV = '0'
} else {
    $settings.VICTORY_PORT_CBV = '1'
}
if ($HdrClamp) { $settings.VICTORY_HDR_CLAMP = '1' }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$targetRoot = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $PSScriptRoot '..\target' }
$victory = Join-Path $targetRoot "$Build\victory.exe"
if (-not (Test-Path $victory)) {
    $fallback = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
    if (Test-Path $fallback) {
        $victory = $fallback
    } else {
        $checked = if ($victory -ne $fallback) { "$victory, $fallback" } else { $victory }
        Write-Host "No victory.exe found (checked: $checked). Build it first."
        exit 1
    }
}

$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_FIDELITYFX_DIR'
$inherited = @(Get-ChildItem Env:VICTORY_* | Where-Object { $_.Name -notin $paths })
foreach ($entry in $inherited) { Remove-Item "Env:$($entry.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }

Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (-not $SkipShaders) {
        if (-not $GameDir -or -not (Test-Path $GameDir)) {
            Write-Host "No valid -GameDir / VICTORY_GAME_DIR specified for shader pre-translation."
            exit 1
        }
        Write-Host "=== [1/2] Pre-translating shaders (VICTORY_PORT_CBV=$($env:VICTORY_PORT_CBV)) ==="
        $shaderArgs = @('shaders', $GameDir)
        if ($Jobs -gt 0) { $shaderArgs += @('--jobs', "$Jobs") }
        & $victory @shaderArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "=== [2/2] Pre-warming D3D12 pipelines (VICTORY_PORT_CBV=$($env:VICTORY_PORT_CBV)) ==="
    $warmArgs = @('warm')
    if (-not $AllKnown) { $warmArgs += '--used' }
    if ($Again) { $warmArgs += '--again' }
    if ($Jobs -gt 0) { $warmArgs += @('--jobs', "$Jobs") }
    if ($Limit -ge 0) { $warmArgs += @('--limit', "$Limit") }
    & $victory @warmArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
