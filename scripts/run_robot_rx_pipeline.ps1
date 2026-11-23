# Robot-carried receiver pipeline: simulate S3DIS missions -> run LiDAR SLAM + CSI fusion -> viewer.
#
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -Gui
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -SkipRender -Gui -Frame heading
#
# Needs the checkpoints from the unseen-room pipeline in slam_out (3do_presence.pt,
# domain_presence_erm.pt) and the S3DIS maps in datasets/lidar_scans/s3edis_maps. Rendering needs Sionna RT.
param(
    [switch]$SkipRender,
    [switch]$Gui,
    [ValidateSet("map", "heading")] [string]$Frame = "map",
    [string]$GuiMission = "datasets/robot_rx/area1_mission.npz"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Step([string]$title, [scriptblock]$body) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $title" }
}

$missions = @(
    @{ name = "area1_mission";    args = @("--seed", "1") },
    @{ name = "area1_mission_s2"; args = @("--seed", "2") },
    @{ name = "area1_north_s3";   args = @("--seed", "3", "--window", "-21.6", "27", "-8", "41", "--tx", "-14.6", "34.5") }
)
if (-not $SkipRender) {
    foreach ($m in $missions) {
        Step "Simulate mission $($m.name) (S3DIS window, route, person, LiDAR, odometry, Sionna CSI)" {
            python -m simulation.s3dis_robot_mission @($m.args) --out "datasets/robot_rx/$($m.name).npz"
        }
    }
}
foreach ($m in $missions) {
    Step "Run LiDAR SLAM + CSI fusion on $($m.name)" {
        python slam/robot_rx_slam.py --no-gui --mission "datasets/robot_rx/$($m.name).npz" --out "slam_out/robot_rx/$($m.name)"
    }
}
Write-Host "`nResults: slam_out\robot_rx\<mission>\metrics.json and timeline.csv" -ForegroundColor Green
if ($Gui) {
    python slam/robot_rx_slam.py --mission $GuiMission --frame $Frame
}
