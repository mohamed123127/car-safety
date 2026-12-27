param(
    [string]$BrokerIp = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$certDir = Join-Path $projectRoot "certs\mqtt"
$edgeInclude = Join-Path $projectRoot "edge\include"
New-Item -ItemType Directory -Force -Path $certDir, $edgeInclude | Out-Null

if (-not (Get-Command openssl -ErrorAction SilentlyContinue)) {
    throw "OpenSSL is required. Install it or run this script from a shell where openssl is on PATH."
}

$caKey = Join-Path $certDir "ca.key"
$caCert = Join-Path $certDir "ca.crt"
$serverKey = Join-Path $certDir "server.key"
$serverCsr = Join-Path $certDir "server.csr"
$serverCert = Join-Path $certDir "server.crt"
$extFile = Join-Path $certDir "server.ext"

& openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 3650 -keyout $caKey -out $caCert -subj "/CN=Car Safety Local MQTT CA" -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign"
if ($LASTEXITCODE -ne 0) { throw "Could not create the local MQTT certificate authority." }

& openssl req -new -newkey rsa:2048 -nodes -sha256 -keyout $serverKey -out $serverCsr -subj "/CN=mqtt.local"
if ($LASTEXITCODE -ne 0) { throw "Could not create the MQTT server key and request." }

$san = "DNS:localhost,DNS:mqtt,DNS:mqtt.local,IP:127.0.0.1"
if ($BrokerIp) { $san += ",IP:$BrokerIp" }
@"
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=$san
"@ | Set-Content -LiteralPath $extFile -Encoding ascii

& openssl x509 -req -in $serverCsr -CA $caCert -CAkey $caKey -CAcreateserial -out $serverCert -days 825 -sha256 -extfile $extFile
if ($LASTEXITCODE -ne 0) { throw "Could not sign the MQTT server certificate." }

$pem = Get-Content -LiteralPath $caCert -Raw
$escapedPem = $pem.Replace("\", "\\").Replace('"', '\"').Replace("`r", "").Replace("`n", "\n")
$header = @"
#pragma once
static const char MQTT_CA_CERT[] = "$escapedPem";
"@
Set-Content -LiteralPath (Join-Path $edgeInclude "mqtt_ca.h") -Value $header -Encoding ascii
Remove-Item -LiteralPath $serverCsr, $extFile -Force

Write-Output "Created local MQTT TLS certificates in certs/mqtt and Edge CA header in edge/include/mqtt_ca.h."
Write-Output "Keep certs/mqtt/ca.key and certs/mqtt/server.key private."
if (-not $BrokerIp) { Write-Output "For a physical ESP32, rerun with -BrokerIp <computer-LAN-IP>, then set MQTT_HOST in sketch.ino to that IP." }
