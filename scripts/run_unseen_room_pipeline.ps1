# Unseen-room pipeline: render rooms -> train -> benchmark on unseen rooms -> 3DO check -> calibration -> GUI.
#
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_unseen_room_pipeline.ps1
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_unseen_room_pipeline.ps1 -SkipRender -SkipTrain -Gui
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_unseen_room_pipeline.ps1 -SkipRender -SkipTrain -Gui -UseSavedCalibration
#
# Run from anywhere; the script switches to the project root. Rendering needs Sionna RT
# (about 25 s per 4-receiver recording on an RTX 4060); every other step needs only NumPy/SciPy/PyTorch.
#
# Calibration stays in the pipeline. By default the viewer calibrates live: the first 8 s of the
# recording are the empty-room reference (on hardware: 8 s of CSI while LiDAR confirms the room is
# empty), checked for motion before use. -UseSavedCalibration instead loads the file saved in step 6,
# the way a deployed system starts without waiting.
param(
    [string]$Data3DO = "D:\Capstone Project Datasets\wifi_human_detection_datasets\3DO\3DO\3DO",
    [int]$SourceLayouts = 24,
    [int]$Receivers = 4,
    [switch]$SkipRender,
    [switch]$SkipTrain,
    [switch]$Gui,
    [switch]$UseSavedCalibration,
    [string]$GuiRecording = "datasets/robot_test/room_c/test_seed_331.npz",
    [string]$GuiCalibration = "calibration/room_c.npz",
    [string]$GuiPipeline = "pose_erm"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Step([string]$title, [scriptblock]$body) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $title" }
}

if (-not $SkipRender) {
    Step "1/6 Render source rooms, held-out rooms, Rooms B/C and robot setup drives with $Receivers ESP32 receivers (Sionna RT)" {
        python -m simulation.generate_room_suite --source-layouts $SourceLayouts --receivers $Receivers --robot-surveys
    }
}
if (-not $SkipTrain) {
    Step "2/6 Train multi-link detector ensembles (CSI only, then CSI + robot SLAM pose)" {
        python -m models.domain_presence --data-3do $Data3DO
        if ($LASTEXITCODE -ne 0) { return }
        python -m models.domain_presence --data-3do $Data3DO --robot-pose
    }
    Step "3/6 Train the multi-link cell-scoring localizer (and tune its tracker)" {
        python -m models.domain_localizer
    }
}
Step "4/6 Benchmark on unseen rooms (Room B, Room C, held-out layouts)" {
    python -m simulation.robot_testing.evaluate_unseen_rooms
}
Step "5/6 Measured ESP32 check: 3DO day 3 (never trained on)" {
    python -m models.evaluate_domain_presence_3do --data-3do $Data3DO
}
Step "6/6 Save a Room C empty-room calibration file (motion-checked), as done once per hardware setup" {
    python -m models.room_calibration --data datasets/robot_test/room_c/test_seed_317.npz --out $GuiCalibration
}
Write-Host "`nResults: slam_out\unseen_rooms\summary.md and slam_out\domain_presence_3do_day3.json" -ForegroundColor Green
if ($Gui) {
    if ($UseSavedCalibration) {
        python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline $GuiPipeline --data $GuiRecording --calibration $GuiCalibration --speed 4 --grid-cell-m 1
    } else {
        python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline $GuiPipeline --data $GuiRecording --speed 4 --grid-cell-m 1
    }
}
