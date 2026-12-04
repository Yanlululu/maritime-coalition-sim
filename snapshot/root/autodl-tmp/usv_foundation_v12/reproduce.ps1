param([Parameter(Position=0)][string]$Mode = 'smoke', [Parameter(ValueFromRemainingArguments=$true)][string[]]$ForwardArgs)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Mode -eq 'smoke' -and -not $ForwardArgs) {
        python -X utf8 foundation.py smoke --out results/smoke-foundation
    } else {
        python -X utf8 foundation.py $Mode @ForwardArgs
    }
    if ($LASTEXITCODE -ne 0) { throw "Foundation exited with $LASTEXITCODE" }
} finally { Pop-Location }
