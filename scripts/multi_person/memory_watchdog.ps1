# 6 Dec: protect training (and the whole session) from running out of commit memory.
# Every 15 s: free commit < 3 GB -> warning line; < 1.5 GB -> stop the test-build processes
# (the build script, its python parent and pool workers). Builds are resumable; training is never touched.
param([double]$WarnGB = 3.0, [double]$KillGB = 1.5)
$warned = $false
while ($true) {
    $os = Get-CimInstance Win32_OperatingSystem
    $free = $os.FreeVirtualMemory / 1MB
    if ($free -lt $KillGB) {
        $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
        $parents = $procs | Where-Object { $_.CommandLine -match 'models\.multi_frames build' }
        $ids = @($parents.ProcessId)
        $ids += @($procs | Where-Object { $ids -contains $_.ParentProcessId } | ForEach-Object { $_.ProcessId })
        $bash = Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -match 'test_builds\.sh' }
        $ids += @($bash.ProcessId)
        foreach ($i in $ids) { try { Stop-Process -Id $i -Force -ErrorAction Stop } catch {} }
        Write-Output ("{0} commit free {1:N1} GB -> stopped test builds ({2} processes)" -f (Get-Date -Format HH:mm), $free, $ids.Count)
        Start-Sleep -Seconds 60
    } elseif ($free -lt $WarnGB -and -not $warned) {
        Write-Output ("{0} warning: commit free {1:N1} GB" -f (Get-Date -Format HH:mm), $free)
        $warned = $true
    } elseif ($free -ge $WarnGB + 1) {
        $warned = $false
    }
    Start-Sleep -Seconds 15
}
