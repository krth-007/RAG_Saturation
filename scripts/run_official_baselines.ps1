param(
    [string]$Root = (Get-Location).Path
)

Write-Host "Stop-RAG official repository: https://github.com/chosolbee/Stop-RAG"
Write-Host "TASR official repository: https://github.com/JSBAICenter/TASR"
Write-Host "These are paper-level integrations and are intentionally kept outside the lightweight local proxy pipeline."

if (-not (Test-Path "$Root/external_baselines/Stop-RAG")) {
    Write-Host "To add Stop-RAG:" 
    Write-Host "  git clone https://github.com/chosolbee/Stop-RAG.git $Root/external_baselines/Stop-RAG"
}
if (-not (Test-Path "$Root/external_baselines/TASR")) {
    Write-Host "To add TASR:" 
    Write-Host "  git clone https://github.com/JSBAICenter/TASR.git $Root/external_baselines/TASR"
}
