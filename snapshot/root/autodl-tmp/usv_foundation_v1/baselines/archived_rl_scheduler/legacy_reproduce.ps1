[CmdletBinding()]
param(
    [ValidateSet('smoke', 'research', 'long', 'evaluate', 'source-check', 'archive')]
    [string]$Experiment = 'smoke',
    [string]$OutDirectory,
    [string]$PythonPath,
    [string]$LowerWeights = 'results/research/lower.pt',
    [string]$UpperWeights = 'results/research/upper.pt'
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($PythonPath) {
        $researchPython = (Get-Command $PythonPath -ErrorAction Stop).Source
    } else {
        $projectEnv = Join-Path $PSScriptRoot '.venv'
        $researchPython = if ($IsWindows) { Join-Path $projectEnv 'Scripts/python.exe' } else { Join-Path $projectEnv 'bin/python' }
        if (-not (Test-Path -LiteralPath $researchPython)) {
            if ($IsWindows) { & py -3.12 -m venv $projectEnv } else { & python3 -m venv $projectEnv }
            if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed' }
        }
    }
    & $researchPython -X utf8 -c "import importlib.metadata as m, pathlib, sys; req=[s.strip().split('==') for s in pathlib.Path('requirements.txt').read_text().splitlines() if s.strip() and not s.lstrip().startswith('#')]; installed={d.metadata['Name'].lower():d.version.split('+',1)[0] for d in m.distributions() if d.metadata['Name']}; sys.exit(any(installed.get(n.lower())!=v for n,v in req))"
    if ($LASTEXITCODE -ne 0) {
        & $researchPython -X utf8 -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    }
    if ($Experiment -eq 'archive') {
        & $researchPython -B -X utf8 archive_refs.py
        if ($LASTEXITCODE -ne 0) { throw 'Reference archive creation failed' }
        return
    }
    if ($Experiment -in @('research', 'long', 'source-check')) {
        if (-not (Test-Path -LiteralPath '../refs/HeteroMRTA/model/save/checkpoint.pth') -or -not (Test-Path -LiteralPath '../refs/ARBoids/train/policy/networks.py')) {
            & $researchPython -B -X utf8 archive_refs.py
            if ($LASTEXITCODE -ne 0) { throw 'Reference archive creation failed' }
        }
    }
    if (-not $OutDirectory) {
        $OutDirectory = Join-Path 'runs' "$Experiment-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
    }
    New-Item -ItemType Directory -Path $OutDirectory -Force | Out-Null
    $consoleLog = Join-Path $OutDirectory 'console.log'
    if ($Experiment -eq 'source-check') {
        & $researchPython -B -X utf8 -u source_check.py --out (Join-Path $OutDirectory 'source_check.json') 2>&1 | Tee-Object -FilePath $consoleLog -Append
    } else {
        $stage = 'all'
        $config = "configs/$Experiment.json"
        $weightArgs = @()
        if ($Experiment -eq 'evaluate') {
            $stage = 'evaluate'
            $config = 'configs/research.json'
            $weightArgs = @('--lower-weights', $LowerWeights, '--upper-weights', $UpperWeights)
        }
        & $researchPython -B -X utf8 -u run.py $stage --config $config --out $OutDirectory @weightArgs 2>&1 | Tee-Object -FilePath $consoleLog -Append
    }
    if ($LASTEXITCODE -ne 0) { throw "Experiment '$Experiment' failed" }
    Write-Output (Resolve-Path -LiteralPath $OutDirectory).Path
} finally {
    Pop-Location
}
