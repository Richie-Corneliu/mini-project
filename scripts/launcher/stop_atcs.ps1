param(
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ShutdownUrl = "http://127.0.0.1:8000/api/v1/system/shutdown"
$HealthUrl = "http://127.0.0.1:8000/api/v1/traffic-data"
$LogsDir = Join-Path $ProjectRoot "logs"
$PidFile = Join-Path $LogsDir "atcs.pid"

function Test-AtcsReady {
    try {
        $resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Show-Notice {
    param(
        [string]$Message,
        [string]$Title = "Smart ATCS Banyumas",
        [string]$Icon = "Information"
    )
    if ($Quiet) {
        return
    }
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        $mbIcon = [System.Windows.Forms.MessageBoxIcon]::$Icon
        [System.Windows.Forms.MessageBox]::Show(
            $Message,
            $Title,
            [System.Windows.Forms.MessageBoxButtons]::OK,
            $mbIcon
        ) | Out-Null
    } catch {
        Write-Host "$Title - $Message"
    }
}

$trackedPids = New-Object System.Collections.Generic.HashSet[int]

if (Test-Path $PidFile) {
    $rawPid = (Get-Content -Path $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $parsedPid = 0
    if ($rawPid -and [int]::TryParse($rawPid.Trim(), [ref]$parsedPid)) {
        $p = Get-Process -Id $parsedPid -ErrorAction SilentlyContinue
        if ($p -and ($p.ProcessName -like "python*")) {
            [void]$trackedPids.Add($parsedPid)
        }
    }
}

try {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue
    foreach ($proc in $procs) {
        $cmd = $proc.CommandLine
        if ($cmd -and ($cmd -match "main\.py") -and ($cmd -match "--multi")) {
            [void]$trackedPids.Add([int]$proc.ProcessId)
        }
    }
} catch {
}

$apiResponded = $false
try {
    Invoke-RestMethod -Uri $ShutdownUrl -Method Post -TimeoutSec 5 | Out-Null
    $apiResponded = $true
} catch {
    $apiResponded = $false
}

if (-not $apiResponded -and $trackedPids.Count -eq 0) {
    Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
    Show-Notice -Message "Smart ATCS saat ini tidak sedang berjalan." -Icon "Information"
    exit 0
}

$maxTicks = 20
for ($i = 0; $i -lt $maxTicks; $i++) {
    $alive = @()
    foreach ($procId in $trackedPids) {
        if (Get-Process -Id $procId -ErrorAction SilentlyContinue) {
            $alive += $procId
        }
    }
    if ($alive.Count -eq 0 -and -not (Test-AtcsReady)) {
        break
    }
    Start-Sleep -Milliseconds 500
}

$forced = $false
foreach ($procId in $trackedPids) {
    $stillRunning = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($stillRunning) {
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        $forced = $true
    }
}
if ($forced) {
    Start-Sleep -Seconds 1
}

Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue

if ($forced) {
    Show-Notice -Message "Smart ATCS telah dihentikan (mode paksa karena proses tidak merespons dalam 10 detik)." -Icon "Warning"
} else {
    Show-Notice -Message "Smart ATCS telah dimatikan dengan aman. Data statistik harian sudah tersimpan." -Icon "Information"
}
exit 0
