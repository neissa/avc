# Script de lancement rapide NeuroHemo AI (Backend FastAPI + Frontend Next.js)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "Démarrage du backend FastAPI (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "$Root\backend\.venv\Scripts\uvicorn.exe" `
    -ArgumentList "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory "$Root\backend" `
    -PassThru

Write-Host "Démarrage du frontend Next.js (http://localhost:3000)..." -ForegroundColor Cyan
$frontend = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "--prefix", "$Root\frontend", "run", "dev" `
    -WorkingDirectory "$Root" `
    -PassThru

Write-Host ""
Write-Host "NeuroHemo AI est prêt :" -ForegroundColor Green
Write-Host "  - Interface Web : http://localhost:3000"
Write-Host "  - API Swagger   : http://127.0.0.1:8000/docs"
Write-Host "Appuyez sur Entrée pour arrêter les deux serveurs..."
Read-Host | Out-Null

Stop-Process -Id $backend.Id, $frontend.Id -Force -ErrorAction SilentlyContinue
