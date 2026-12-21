param(
    [switch]$SkipEngine,
    [switch]$Repair,
    [string]$PythonPath
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$NodeRoot = Split-Path -Parent $PSScriptRoot
$Outputs = Join-Path $NodeRoot 'outputs'
$Log = Join-Path $Outputs 'install.log'
$Marker = Join-Path $NodeRoot '.ccsr-trt-installed'
Push-Location -LiteralPath $NodeRoot

New-Item -ItemType Directory -Force $Outputs | Out-Null
try { Start-Transcript -Path $Log -Append | Out-Null } catch {}

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host ('== ' + $Message + ' ==') -ForegroundColor Cyan
}

function Find-ComfyPython {
    if ($PythonPath -and (Test-Path -LiteralPath $PythonPath)) {
        return (Resolve-Path $PythonPath).Path
    }

    # 1. ComfyUI python_embeded
    $comfyEmbeded = @(
        'C:\ComfyUI\python_embeded\python.exe',
        (Join-Path $NodeRoot '..\..\..\python_embeded\python.exe'),
        (Join-Path $NodeRoot '..\..\python_embeded\python.exe')
    )
    foreach ($p in $comfyEmbeded) {
        if (Test-Path -LiteralPath $p) { return (Resolve-Path $p).Path }
    }

    # 2. Active Virtual Environment
    if ($env:VIRTUAL_ENV) {
        $activePy = Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe'
        if (Test-Path -LiteralPath $activePy) { return $activePy }
    }

    # 3. PATH Python
    $pythonCmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pythonCmd) { return $pythonCmd.Source }

    return $null
}

# TensorRT-RTX runtime stack (mirrors requirements.txt pins)
$TrtStack = @(
    @{ Import = 'tensorrt_rtx'; Spec = 'tensorrt-rtx==1.8.2.18'; Min = '1.8.2' },
    @{ Import = 'onnx';          Spec = 'onnx==1.22.0';            Min = '1.22.0' },
    @{ Import = 'onnxscript';    Spec = 'onnxscript==0.7.1';       Min = '0.7.1' },
    @{ Import = 'polygraphy';    Spec = 'polygraphy==0.53.4';      Min = '0.53.4' }
)

try {
    Write-Host 'ComfyUI CCSR TensorRT Installer (ComfyUI-NunchakuFluxLoraStacker)' -ForegroundColor Green
    Write-Host 'Installs the TensorRT RTX runtime stack from requirements.txt. Engine artifacts are downloaded on demand by the CCSR node.'

    $TargetPython = Find-ComfyPython
    if (-not $TargetPython) {
        throw 'ComfyUI Python environment was not found. Please specify -PythonPath "path\to\python.exe".'
    }
    Write-Host "Target ComfyUI Python: $TargetPython" -ForegroundColor Cyan
    if ($SkipEngine) { Write-Host 'Mode: engine sync skipped (-SkipEngine)' -ForegroundColor Yellow }
    if ($Repair) { Write-Host 'Mode: repair (force reinstall runtime stack)' -ForegroundColor Yellow }

    function Invoke-TargetPip([string[]]$Arguments) {
        & $TargetPython -m pip @Arguments
        if ($LASTEXITCODE -ne 0) { throw "pip failed: $($Arguments -join ' ')" }
    }

    function Invoke-PipInstall([string[]]$Arguments) {
        & $TargetPython -m pip install @Arguments
        if ($LASTEXITCODE -ne 0) { throw "pip install failed: $($Arguments -join ' ')" }
    }

    Write-Step 'Verifying ComfyUI PyTorch and CUDA'
    $torchProbe = "import torch; print('PyTorch ' + torch.__version__ + ' |= CUDA: ' + str(torch.cuda.is_available()) + ' | GPU: ' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'))"
    $torchInfo = & $TargetPython -c $torchProbe 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $torchInfo) {
        throw "Could not execute PyTorch in $TargetPython. Ensure ComfyUI environment is working."
    }
    Write-Host $torchInfo -ForegroundColor Green

    Write-Step 'Installing requirements.txt'
    Invoke-PipInstall @('-r', (Join-Path $NodeRoot 'requirements.txt'))

    Write-Step ('Ensuring TensorRT-RTX runtime stack' + $(if ($Repair) { ' (repair mode)' } else { '' }))
    foreach ($pkg in $TrtStack) {
        $currVer = (& $TargetPython -c "import $($pkg.Import) as m; print(getattr(m, '__version__', ''))" 2>$null)
        $needs = $true
        if ($LASTEXITCODE -eq 0 -and $currVer) {
            if (-not $Repair) {
                try {
                    $needs = ([version]($currVer -split '[+-]')[0]) -lt ([version]$pkg.Min)
                } catch {
                    $needs = $false
                }
            }
        }
        if ($needs) {
            Write-Host ("Installing {0} (current: {1})" -f $pkg.Spec, $(if ($currVer) { $currVer } else { 'missing' })) -ForegroundColor Yellow
            $pipArgs = @($pkg.Spec, '--no-deps')
            if ($Repair) { $pipArgs += @('--upgrade', '--force-reinstall') }
            Invoke-TargetPip $pipArgs
        } else {
            Write-Host ("{0} is already available ({1})" -f $pkg.Import, $currVer) -ForegroundColor Green
        }
    }

    Write-Step 'Final readiness check'
    $verifyArgs = @()
    if ($SkipEngine) { $verifyArgs += '--allow-missing-engines' }
    & $TargetPython (Join-Path $PSScriptRoot 'verify_install.py') @verifyArgs
    if ($LASTEXITCODE -ne 0) { throw 'The final installation check failed.' }
    Set-Content -LiteralPath $Marker -Value (Get-Date -Format o) -Encoding ascii

    Write-Host ''
    Write-Host 'ComfyUI CCSR TensorRT setup is complete.' -ForegroundColor Green
}
catch {
    Write-Host ''
    Write-Host ('INSTALLATION FAILED: ' + $_.Exception.Message) -ForegroundColor Red
    Write-Host ('Detailed log: ' + $Log) -ForegroundColor Yellow
    exit 1
}
finally {
    try { Stop-Transcript | Out-Null } catch {}
    try { Pop-Location } catch {}
}
