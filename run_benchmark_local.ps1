# Full local benchmark on Ollama, independent of any Claude Code session.
# Output goes to this window AND to eval\results\benchmark_log.txt.
# Usage: .\run_benchmark_local.ps1 [-Only A2,A4,A3,A5,A6]
param([string]$Only = "A0,A1,A2,A4,A3,A5,A6")
Set-Location $PSScriptRoot
$env:BACKEND = "ollama"
$env:OLLAMA_MODEL = "llama3.2"
$env:GROQ_API_KEY = "unused"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force eval\results | Out-Null
$log = "eval\results\benchmark_log.txt"
function Write-Log($line) { Write-Host $line; Add-Content -Path $log -Value $line -Encoding utf8 }
Set-Content -Path $log -Value "started $(Get-Date)" -Encoding utf8
& .\.venv\Scripts\python.exe -u -m eval.run_all --only $Only --rounds 3 --concurrency 2 2>&1 |
    Where-Object { "$_" -notmatch "symlink|developer mode|developer-mode" } |
    ForEach-Object { Write-Log "$_" }
Write-Log "FINISHED $(Get-Date)"
Write-Host "`nBenchmark finished. Results: eval\results\COMPARISON.md - you can close this window."
