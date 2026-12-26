$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
$port = if ($env:INTERVIEW_PORT) { $env:INTERVIEW_PORT } else { "8020" }
$hostAddr = if ($env:INTERVIEW_HOST) { $env:INTERVIEW_HOST } else { "127.0.0.1" }

if (-not (Test-Path $python)) {
    Write-Host "Virtual environment not found. Creating .venv and installing dependencies..."
    py -3.11 -m venv .venv
    & $python -m pip install -r requirements.txt
}
if (-not (Test-Path (Join-Path $root ".env"))) {
    Copy-Item (Join-Path $root ".env.example") (Join-Path $root ".env")
    Write-Host "Created .env in offline stub mode. For real DeepSeek, set LLM_MODE=real and LLM_API_KEY in .env."
}
Write-Host "Starting local interview coach: http://${hostAddr}:${port}"
Write-Host "Press Ctrl+C to stop. Chats are stored locally in SQLite (data/interview.db)."
& $python -m uvicorn app.main:app --host $hostAddr --port $port
