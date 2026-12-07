param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$HealthUrl = "http://127.0.0.1:8000/api/v1/traffic-data"
$DashboardUrl = "http://127.0.0.1:8000"
$PythonExe = Join-Path $ProjectRoot "env\Scripts\python.exe"
$MainScript = Join-Path $ProjectRoot "main.py"
$LogsDir = Join-Path $ProjectRoot "logs"
$PidFile = Join-Path $LogsDir "atcs.pid"
$StdoutLog = Join-Path $LogsDir "launcher_stdout.log"
$StderrLog = Join-Path $LogsDir "launcher_stderr.log"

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

function Open-Dashboard {
    if (-not $NoBrowser) {
        Start-Process $DashboardUrl | Out-Null
    }
}

if (Test-AtcsReady) {
    Open-Dashboard
    exit 0
}

$existingProc = $null
if (Test-Path $PidFile) {
    $rawPid = (Get-Content -Path $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $parsedPid = 0
    if ($rawPid -and [int]::TryParse($rawPid.Trim(), [ref]$parsedPid)) {
        $p = Get-Process -Id $parsedPid -ErrorAction SilentlyContinue
        if ($p -and ($p.ProcessName -like "python*")) {
            $existingProc = $p
        }
    }
    if (-not $existingProc) {
        Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
    }
}

$spawnedProc = $null
if (-not $existingProc) {
    if (-not (Test-Path $PythonExe)) {
        Show-Notice -Message "Python environment tidak ditemukan di:`n$PythonExe`n`nPastikan folder env tersedia di direktori proyek." -Icon "Error"
        exit 1
    }
    if (-not (Test-Path $MainScript)) {
        Show-Notice -Message "File main.py tidak ditemukan di:`n$MainScript" -Icon "Error"
        exit 1
    }
    if (-not (Test-Path $LogsDir)) {
        New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
    }

    $spawnedProc = Start-Process -FilePath $PythonExe `
        -ArgumentList @("main.py", "--api", "--multi") `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $StdoutLog `
        -RedirectStandardError $StderrLog `
        -PassThru

    Set-Content -Path $PidFile -Value $spawnedProc.Id -Encoding ASCII
}

$watchProc = if ($spawnedProc) { $spawnedProc } else { $existingProc }
$maxWaitSec = 30
for ($i = 0; $i -lt $maxWaitSec; $i++) {
    if (Test-AtcsReady) {
        Open-Dashboard
        exit 0
    }
    if ($watchProc -and $watchProc.HasExited) {
        if ($spawnedProc) {
            Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
        }
        Show-Notice -Message "Smart ATCS berhenti sebelum siap. Silakan periksa log di:`n$LogsDir\app.log`natau`n$StderrLog" -Icon "Error"
        exit 1
    }
    Start-Sleep -Seconds 1
}

if (-not $NoBrowser) {
    Show-Notice -Message "Server Smart ATCS sedang memuat model AI di latar belakang. Browser akan dibuka sekarang; jika halaman belum tampil, tunggu beberapa detik lalu refresh." -Icon "Information"
    Open-Dashboard
}
exit 0
