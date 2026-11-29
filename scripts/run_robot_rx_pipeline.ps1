# Robot-carried receiver pipeline: simulate S3DIS missions -> train the models -> run LiDAR SLAM + the
# person networks on the held-out missions -> viewer.
#
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -Gui
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -SkipRender -Gui -Frame heading
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_robot_rx_pipeline.ps1 -SkipRender -SkipTrain
#
# Models trained unless -SkipTrain: the DR-SPAAM-style LiDAR detector, the reference-free Wi-Fi network,
# the human presence network and the human localization network. The replays run with ZERO PRIOR (no
# floor plan, no mapping run, no empty recording; only the robot's start pose and the Tx position). Missions that already exist are not
# rendered again. Split: area1_mission + 8 more (Area_1 and Area_5) train, area1_mission_s2 validates,
# area1_north_s3 and area5_test_s31 (an Area_5 window never used in training) test.
# Needs the checkpoints from the unseen-room pipeline in slam_out (3do_presence.pt,
# domain_presence_erm.pt) and the S3DIS maps in datasets/lidar_scans/s3edis_maps. Rendering needs Sionna RT.
param(
    [switch]$SkipRender,
    [switch]$SkipTrain,
    [switch]$Gui,
    [ValidateSet("map", "heading")] [string]$Frame = "map",
    [string]$GuiMission = "datasets/robot_rx/area1_north_s3.npz"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Step([string]$title, [scriptblock]$body) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $title" }
}

function Area([string]$area, [double]$x0, [double]$y0, [double]$x1, [double]$y1, [int]$seed, [double]$absent = 0.3) {
    @("--area", $area, "--window", "$x0", "$y0", "$x1", "$y1", "--tx", "$(($x0 + $x1) / 2)", "$(($y0 + $y1) / 2)",
      "--seed", "$seed", "--absent", "$absent")
}

$missions = @(
    @{ name = "area1_mission";      args = @("--seed", "1") },
    @{ name = "area1_mission_s2";   args = @("--seed", "2") },
    @{ name = "area1_north_s3";     args = @("--seed", "3", "--window", "-21.6", "27", "-8", "41", "--tx", "-14.6", "34.5") },
    @{ name = "area1_mideast_s11";  args = (Area "Area_1" -12.4 13 1.2 27 11) },
    @{ name = "area1_midwest_s12";  args = (Area "Area_1" -21.6 13 -8 27 12) },
    @{ name = "area1_south_s13";    args = (Area "Area_1" -21.6 3 -8 17 13) },
    @{ name = "area5_a_s21";        args = (Area "Area_5" -11 -23.3 2.6 -10 21) },
    @{ name = "area5_b_s22";        args = (Area "Area_5" -24 -3.5 -10.4 10.5 22) },
    @{ name = "area5_c_s23";        args = (Area "Area_5" -11 4 2.6 18 23) },
    @{ name = "area5_d_s24";        args = (Area "Area_5" 8.5 -10 22.1 4 24) },
    @{ name = "area5_e_s25";        args = (Area "Area_5" -37 -10 -23.4 4 25) },
    @{ name = "area5_test_s31";     args = (Area "Area_5" -11 -10 2.6 4 31) },
    # Nobody at 60% of the stops (presence network: "empty building" examples). v = validation.
    @{ name = "area1_mideast_s51";  args = (Area "Area_1" -12.4 13 1.2 27 51 0.6) },
    @{ name = "area1_midwest_s52";  args = (Area "Area_1" -21.6 13 -8 27 52 0.6) },
    @{ name = "area1_south_s53";    args = (Area "Area_1" -21.6 3 -8 17 53 0.6) },
    @{ name = "area5_a_s54";        args = (Area "Area_5" -11 -23.3 2.6 -10 54 0.6) },
    @{ name = "area5_b_s55";        args = (Area "Area_5" -24 -3.5 -10.4 10.5 55 0.6) },
    @{ name = "area5_c_s56";        args = (Area "Area_5" -11 4 2.6 18 56 0.6) },
    @{ name = "area5_e_s57";        args = (Area "Area_5" -37 -10 -23.4 4 57 0.6) },
    @{ name = "area1_south_v41";    args = (Area "Area_1" -21.6 3 -8 17 41 0.6) },
    @{ name = "area5_d_v42";        args = (Area "Area_5" 8.5 -10 22.1 4 42 0.6) }
)
if (-not $SkipRender) {
    foreach ($m in $missions) {
        if (Test-Path "datasets/robot_rx/$($m.name).npz") { continue }
        Step "Simulate mission $($m.name) (S3DIS window, route, person, LiDAR, odometry, Sionna CSI)" {
            python -m simulation.s3dis_robot_mission @($m.args) --out "datasets/robot_rx/$($m.name).npz"
        }
    }
}
if (-not $SkipTrain) {
    Step "Train the DR-SPAAM-style LiDAR person detector" { python -m models.lidar_person_detector train }
    Step "Test the LiDAR person detector (north window + unseen Area_5)" { python -m models.lidar_person_detector evaluate }
    Step "Train the reference-free Wi-Fi network" { python -m models.csi_presence_free train }
    Step "Test the reference-free Wi-Fi network" { python -m models.csi_presence_free evaluate }
    Step "Train the human presence network" { python -m models.human_presence_net train --steps 2000 }
    Step "Train the human localization network" { python -m models.human_localization_net train }
    Step "Test the human presence network" { python -m models.human_presence_net evaluate }
    Step "Test the human localization network" { python -m models.human_localization_net evaluate }
}
foreach ($name in @("area1_mission_s2", "area1_north_s3", "area5_test_s31")) {
    Step "Run LiDAR SLAM + the person networks on $name" {
        python slam/robot_rx_slam.py --no-gui --mission "datasets/robot_rx/$name.npz" --out "slam_out/robot_rx/$name"
    }
}
Write-Host "`nResults: slam_out\robot_rx\<mission>\metrics.json and timeline.csv" -ForegroundColor Green
if ($Gui) {
    python slam/robot_rx_slam.py --mission $GuiMission --frame $Frame
}
