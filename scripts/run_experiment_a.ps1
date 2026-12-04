# Run from the Windows-accessible Ubuntu checkout. Foreground WSL inherits Ctrl-C.
$ErrorActionPreference = 'Stop'
$started = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).ProviderPath
if ($repo -notmatch '^\\\\(?:wsl\.localhost|wsl\$)\\Ubuntu\\(.+)$') {
    throw 'Open this script from the Ubuntu WSL share.'
}
$linuxRepo = '/' + $Matches[1].Replace('\', '/')
$telemetry = Join-Path $repo 'experiments/.experiment-a-host.json'
if (Test-Path -LiteralPath (Join-Path $repo 'experiments/.experiment-a.permanently-retired.json')) {
    throw 'Experiment A has been permanently retired.'
}
$watch = Start-Job -ArgumentList $telemetry -ScriptBlock {
    param($target)
    $ErrorActionPreference = 'Stop'
    $temp = "$target.$PID.tmp"
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -Namespace Calibration -Name AtomicFile -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet=System.Runtime.InteropServices.CharSet.Unicode, SetLastError=true)]
public static extern bool MoveFileEx(string source, string destination, int flags);
'@
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($timer.Elapsed.TotalHours -lt 3) {
        $system = Get-CimInstance Win32_OperatingSystem
        $thermal = (Get-CimInstance Win32_ComputerSystem -Property ThermalState).ThermalState
        $power = [Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus
        $sample = @{utc=[DateTimeOffset]::UtcNow.ToUnixTimeSeconds(); available=1024L*$system.FreePhysicalMemory
                    on_ac=($power -eq 'Online'); thermal=[int]$thermal}
        [IO.File]::WriteAllText($temp, ($sample | ConvertTo-Json -Compress))
        if (![Calibration.AtomicFile]::MoveFileEx($temp,$target,1)) {
            throw "Cannot publish host telemetry. Windows error $([Runtime.InteropServices.Marshal]::GetLastWin32Error())."
        }
        Start-Sleep -Seconds 1
    }
}
try {
    $ready = $false
    for ($i=0; $i -lt 15; $i++) {
        if ($watch.State -eq 'Failed') { Receive-Job $watch -ErrorAction Stop }
        if (Test-Path -LiteralPath $telemetry) {
            $sample = Get-Content -LiteralPath $telemetry -Raw | ConvertFrom-Json
            if (([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - $sample.utc) -le 3) { $ready=$true; break }
        }
        Start-Sleep -Seconds 1
    }
    if (!$ready) { throw 'Windows host memory telemetry unavailable.' }
    wsl.exe -d Ubuntu --cd $linuxRepo -- env "PROMETHEUS_A_LAUNCH_MS=$started" PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 .venv/bin/python -B -m prometheus.experiment_a run
    $status = $LASTEXITCODE
} finally {
    Stop-Job $watch
    Remove-Job $watch
}
exit $status
