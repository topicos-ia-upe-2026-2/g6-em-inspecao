param(
    [int]$Porta = 8502
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $dependenciasLocais = Join-Path $PSScriptRoot '.venv/e3'
    if (Test-Path -LiteralPath (Join-Path $dependenciasLocais 'streamlit')) {
        $env:PYTHONPATH = (@($dependenciasLocais, $env:PYTHONPATH) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
    }
    $env:INSPECAO_MODEL_DIR = (Resolve-Path 'outputs/propria_finetune_2026-12-05/model').Path
    if (-not (Test-Path -LiteralPath (Join-Path $env:INSPECAO_MODEL_DIR 'best.pt'))) {
        throw 'Pesos ausentes. Consulte docs/experiments.md para reproduzir o treino.'
    }
    python -c 'import streamlit, torch, torchvision'
    if ($LASTEXITCODE -ne 0) {
        throw 'Dependências ausentes. Execute python -m pip install -r requirements.txt e tente novamente.'
    }
    python -m streamlit run app.py --global.developmentMode false --server.headless true --server.address 127.0.0.1 --server.port $Porta
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
