param([switch]$VerifyStartup)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).ProviderPath
if ($repo -notmatch '^\\\\(?:wsl\.localhost|wsl\$)\\Ubuntu\\(.+)$') {
    throw 'Run from the Ubuntu checkout.'
}
$linuxRepo = '/' + $Matches[1].Replace('\','/')
if ($VerifyStartup) {
    wsl.exe -d Ubuntu --cd $linuxRepo -- .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_startup_pressure.py
    if ($LASTEXITCODE -ne 0) { throw 'Targeted verification failed.' }
    $slot = Join-Path $repo 'experiments/.gpu-training.lock'
    if ((Test-Path -LiteralPath $slot) -and (Get-Item -LiteralPath $slot -Force).Length) {
        Write-Host 'HOLD: targeted tests completed; existing reservation blocks CUDA measurement.'
        return
    }
}
$launcher = Join-Path $PSScriptRoot 'run_experiment_a.ps1'
$tokens = $null
$errorsFound = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($launcher,[ref]$tokens,[ref]$errorsFound)
$jobs = @($ast.FindAll({param($node)
    $node -is [Management.Automation.Language.CommandAst] -and $node.GetCommandName() -eq 'Start-Job'
},$true))
if ($errorsFound.Count -or $jobs.Count -ne 1) { throw 'Cannot identify the launcher telemetry job.' }
$body = $jobs[0].CommandElements[-1]
if ($body -isnot [Management.Automation.Language.ScriptBlockExpressionAst]) { throw 'Unexpected job format.' }
$dir = Join-Path $repo ('experiments/telemetry-smoke-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $dir
$target = Join-Path $dir '.experiment-a-host.json'
$job = $null
try {
    $job = Start-Job -ArgumentList $target -ScriptBlock $body.ScriptBlock.GetScriptBlock()
    for ($i=0; $i -lt 20 -and !(Test-Path -LiteralPath $target); $i++) {
        if ($job.State -eq 'Failed') { Receive-Job $job -ErrorAction Stop }
        Start-Sleep -Seconds 1
    }
    if (!(Test-Path -LiteralPath $target)) { throw 'No live telemetry received.' }
    if ($VerifyStartup) {
        Write-Host "Startup probe evidence: $dir"
        wsl.exe -d Ubuntu --cd $linuxRepo -- .venv/bin/python -B -m prometheus.startup_probe "experiments/$(Split-Path $dir -Leaf)"
        if ($LASTEXITCODE -ne 0) { throw 'Startup probe failed. Preserve the evidence.' }
        return
    }
    $probe = @'
import sys, time
from pathlib import Path
from prometheus import experiment_a as a
a.EXPERIMENTS = Path(sys.argv[1])
path = a.EXPERIMENTS / ".experiment-a-host.json"
first = a.read(path)["utc"]
a.host_memory()
for _ in range(12):
    time.sleep(0.5)
    available = a.host_memory()
    if a.read(path)["utc"] > first:
        print("PASS: live telemetry;", available // 1048576, "MiB available")
        break
else:
    raise SystemExit("Telemetry stopped updating")
'@
    $probe | wsl.exe -d Ubuntu --cd $linuxRepo -- .venv/bin/python -B - "experiments/$(Split-Path $dir -Leaf)"
    if ($LASTEXITCODE -ne 0) { throw 'WSL telemetry check failed.' }
} finally {
    if ($job) { Stop-Job $job; Remove-Job $job }
    if (!$VerifyStartup) {
        Get-ChildItem -LiteralPath $dir -Force -File | Remove-Item -Force
        Remove-Item -LiteralPath $dir
    }
}
