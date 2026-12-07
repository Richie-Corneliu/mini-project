param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$TaskName = "SmartATCS_AutoStart"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$StartScript = Join-Path $PSScriptRoot "start_atcs.ps1"

if ($Uninstall) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($existing) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Auto-start '$TaskName' berhasil dihapus dari Windows Task Scheduler."
    } else {
        Write-Host "Task '$TaskName' tidak ditemukan di Windows Task Scheduler."
    }
    exit 0
}

if (-not (Test-Path $StartScript)) {
    throw "Script tidak ditemukan: $StartScript"
}

$UserId = "$env:USERDOMAIN\$env:USERNAME"
$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$StartScript`" -NoBrowser" `
    -WorkingDirectory $ProjectRoot

$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 0) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Menjalankan server Smart ATCS Banyumas secara otomatis saat Windows login" `
    -Force | Out-Null

Write-Host "Auto-start '$TaskName' berhasil didaftarkan untuk user $UserId."
Write-Host "Server akan berjalan otomatis saat login (tanpa membuka browser)."
Write-Host "Untuk menonaktifkan nanti, jalankan: powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Uninstall"
exit 0
