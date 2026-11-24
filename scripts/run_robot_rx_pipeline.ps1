# Robot-carried receiver pipeline: simulate S3DIS missions -> run LiDAR SLAM + CSI fusion -> viewer.
#
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -Gui
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -SkipRender -Gui -Frame heading
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -SkipRender -SkipTrain
#
# Trains three robot-side models (CSI presence head, CSI link zones, DR-SPAAM-style LiDAR detector)
# unless -SkipTrain.
# Needs the checkpoints from the unseen-room pipeline in slam_out (3do_presence.pt,
# domain_presence_erm.pt) and the S3DIS maps in datasets/lidar_scans/s3edis_maps. Rendering needs Sionna RT.
param(
    [switch]$SkipRender,
    [switch]$SkipTrain,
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
if (-not $SkipTrain) {
    # Fit on area1_mission, choose thresholds on area1_mission_s2, test on area1_north_s3.
    Step "Train the robot-link CSI presence head" { python -m models.robot_link_presence }
    Step "Train the CSI link-zone likelihood" { python -m models.link_zone_localizer }
    Step "Train the DR-SPAAM-style LiDAR person detector" { python -m models.lidar_person_detector train }
    Step "Test the LiDAR person detector (north window + unseen Area_5)" { python -m models.lidar_person_detector evaluate }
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
