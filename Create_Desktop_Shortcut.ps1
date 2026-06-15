# Створює ярлик «LTE SON Demo» на робочому столі (один раз).
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Bat = Join-Path $Root 'Start_SON_Demo.bat'
$Desktop = [Environment]::GetFolderPath('Desktop')
$Lnk = Join-Path $Desktop 'LTE SON Demo.lnk'

if (-not (Test-Path $Bat)) {
    Write-Error "Не знайдено Start_SON_Demo.bat у $Root"
}

$Wsh = New-Object -ComObject WScript.Shell
$Sc = $Wsh.CreateShortcut($Lnk)
$Sc.TargetPath = $Bat
$Sc.WorkingDirectory = $Root
$Sc.Description = 'LTE SON RL Demo (Streamlit)'

$PyIcon = Join-Path $Root '.venv\Scripts\python.exe'
if (Test-Path $PyIcon) {
    $Sc.IconLocation = "$PyIcon,0"
} else {
    $Sc.IconLocation = "$env:SystemRoot\System32\imageres.dll,101"
}

$Sc.Save()
Write-Host "Готово: $Lnk"
Write-Host "Подвійний клік по ярлику на робочому столі запускає демо."
