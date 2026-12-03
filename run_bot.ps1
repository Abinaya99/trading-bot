# Auto-restarts the bot if it crashes. Run this once; it keeps the bot alive.
Set-Location "c:\Users\siva\day_trading_bot"
while ($true) {
    $timestamp = Get-Date -Format 'HH:mm:ss'
    Write-Host "$timestamp Starting bot..." -ForegroundColor Green
    & ".\venv\Scripts\python.exe" main.py 2>&1 | Tee-Object -FilePath "bot_err.log" -Append
    $code = $LASTEXITCODE
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Bot exited (code $code). Restarting in 10s..." -ForegroundColor Yellow
    Start-Sleep 10
}
