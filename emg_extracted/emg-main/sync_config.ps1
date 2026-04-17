# sync_config.ps1
# This script copies the master config.h to all Arduino sketch directories.
# Run this script whenever you update the root config.h.

$master_config = "config.h"

if (-Not (Test-Path $master_config)) {
    Write-Host "Error: Master config.h not found in the root directory." -ForegroundColor Red
    exit 1
}

$targets = @("emg_standalone", "robotic_hand", "servo_debug")

foreach ($target in $targets) {
    if (Test-Path $target) {
        Copy-Item -Path $master_config -Destination "$target\config.h" -Force
        Write-Host "Copied config.h to $target\" -ForegroundColor Green
    } else {
        Write-Host "Warning: Directory $target\ not found, skipping." -ForegroundColor Yellow
    }
}

Write-Host "Done!"
