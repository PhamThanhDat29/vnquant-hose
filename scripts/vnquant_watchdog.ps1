$ErrorActionPreference = "Continue"

$RootDir = Split-Path -Parent $PSScriptRoot
$CacheDir = Join-Path $RootDir "data_cache"
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

$PidFile = Join-Path $CacheDir "watchdog.pid"
if (Test-Path $PidFile) {
    $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($oldPid -and ($oldPid -match '^\d+$')) {
        $existing = Get-Process -Id ([int]$oldPid) -ErrorAction SilentlyContinue
        if ($existing -and $existing.Id -ne $PID) {
            exit 0
        }
    }
}
Set-Content -Path $PidFile -Value $PID -Encoding ASCII

# Load .env safely into process environment
$EnvFile = Join-Path $RootDir ".env"
if (Test-Path $EnvFile) {
    foreach ($raw in Get-Content $EnvFile -Encoding UTF8) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith("#") -or ($line -notmatch '=')) { continue }
        $parts = $line -split '=', 2
        $k = $parts[0].Trim()
        $v = $parts[1].Trim().Trim('"').Trim("'")
        if ($k) { [Environment]::SetEnvironmentVariable($k, $v, "Process") }
    }
}

$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
$CfExe = Join-Path $RootDir ".venv\Scripts\cloudflared.exe"
$UvicornLog = Join-Path $CacheDir "uvicorn_watchdog.log"
$UvicornErr = Join-Path $CacheDir "uvicorn_watchdog.err.log"
$CfLog = Join-Path $CacheDir "cloudflared_watchdog.log"
$CfErr = Join-Path $CacheDir "cloudflared_watchdog.err.log"
$UrlFile = Join-Path $CacheDir "live_tunnel_url.txt"
$WatchLog = Join-Path $CacheDir "watchdog.log"

function Write-WatchLog([string]$Msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $WatchLog -Value "[$ts] $Msg" -Encoding UTF8
}

function Send-TelegramUrl([string]$Url) {
    $token = $env:TELEGRAM_BOT_TOKEN
    $chatId = $env:TELEGRAM_CHAT_ID
    if (-not $token -or -not $chatId) { return }
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $text = "VNQuant AI 24/7 Watchdog:`n- Cloudflare GPU Link: $Url`n- Render 24/7 Link: https://vnquant-hose.onrender.com"
        $body = @{ chat_id = $chatId; text = $text; disable_web_page_preview = $true } | ConvertTo-Json
        Invoke-RestMethod -Uri "https://api.telegram.org/bot$token/sendMessage" -Method Post -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 10 | Out-Null
    } catch {
        Write-WatchLog "Telegram notify skipped: $($_.Exception.Message)"
    }
}

function Test-UvicornAlive {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/ping" -UseBasicParsing -TimeoutSec 4
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Start-UvicornServer {
    Write-WatchLog "Starting uvicorn on 0.0.0.0:8000..."
    Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000" -WorkingDirectory $RootDir -WindowStyle Hidden -RedirectStandardOutput $UvicornLog -RedirectStandardError $UvicornErr | Out-Null
}

function Start-CloudflaredTunnel {
    Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 1
    if (Test-Path $CfErr) { Clear-Content $CfErr -ErrorAction SilentlyContinue }
    if (Test-Path $CfLog) { Clear-Content $CfLog -ErrorAction SilentlyContinue }

    $cfToken = $env:CLOUDFLARE_TUNNEL_TOKEN
    if ($cfToken) {
        Write-WatchLog "Starting Named Cloudflare Tunnel via token..."
        Start-Process -FilePath $CfExe -ArgumentList "tunnel", "--no-autoupdate", "run", "--token", $cfToken -WorkingDirectory $RootDir -WindowStyle Hidden -RedirectStandardOutput $CfLog -RedirectStandardError $CfErr | Out-Null
    } else {
        Write-WatchLog "Starting Cloudflare Quick Tunnel for http://127.0.0.1:8000..."
        Start-Process -FilePath $CfExe -ArgumentList "tunnel", "--url", "http://127.0.0.1:8000", "--no-autoupdate", "--protocol", "http2" -WorkingDirectory $RootDir -WindowStyle Hidden -RedirectStandardOutput $CfLog -RedirectStandardError $CfErr | Out-Null
    }
}

$uvicornFailCount = 0
$lastKnownUrl = ""
if (Test-Path $UrlFile) {
    $lastKnownUrl = (Get-Content $UrlFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
}

Write-WatchLog "VNQuant 24/7 Watchdog started (PID=$PID)."

while ($true) {
    try {
        # 1. Keep uvicorn alive
        if (Test-UvicornAlive) {
            $uvicornFailCount = 0
        } else {
            $uvicornFailCount++
            if ($uvicornFailCount -ge 2 -or -not (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)) {
                Start-UvicornServer
                Start-Sleep -Seconds 4
                $uvicornFailCount = 0
            }
        }

        # 2. Keep cloudflared alive & detect tunnel expiry
        $cfProc = Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue
        $needCfRestart = ($null -eq $cfProc)
        if (-not $needCfRestart -and (Test-Path $CfErr)) {
            $tail = Get-Content $CfErr -Tail 25 -ErrorAction SilentlyContinue | Out-String
            if ($tail -match "Unauthorized: Tunnel not found") {
                Write-WatchLog "Detected expired Cloudflare Quick Tunnel -> restarting..."
                $needCfRestart = $true
            }
        }
        if ($needCfRestart) {
            Start-CloudflaredTunnel
            Start-Sleep -Seconds 6
        }

        # 3. Extract & publish Quick Tunnel URL if changed
        if (-not $env:CLOUDFLARE_TUNNEL_TOKEN -and (Test-Path $CfErr)) {
            $cfText = Get-Content $CfErr -Raw -ErrorAction SilentlyContinue
            if ($cfText -match 'https://[a-z0-9-]+\.trycloudflare\.com') {
                $curUrl = $Matches[0]
                if ($curUrl -ne $lastKnownUrl) {
                    $lastKnownUrl = $curUrl
                    Set-Content -Path $UrlFile -Value $curUrl -Encoding ASCII
                    Write-WatchLog "New active Cloudflare URL: $curUrl"
                    Send-TelegramUrl $curUrl
                }
            }
        }
    } catch {
        Write-WatchLog "Watchdog loop error: $($_.Exception.Message)"
    }

    Start-Sleep -Seconds 15
}
