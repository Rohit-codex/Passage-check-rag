param(
    [ValidateSet('Cpu', 'Vulkan')]
    [string] $Backend = 'Cpu',
    [ValidateSet('qwen2.5-1.5b', 'qwen3-4b')]
    [string] $Model = 'qwen2.5-1.5b',
    [ValidateRange(1, 65535)]
    [int] $Port = 8080,
    [switch] $PrepareOnly
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$cache = Join-Path $root '.cache'
$release = 'b13335'
$revision = '91cad51170dc346986eccefdc2dd33a9da36ead9'
$modelName = 'qwen2.5-1.5b-instruct-q4_k_m.gguf'
$modelHash = '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'
$modelRepo = 'Qwen/Qwen2.5-1.5B-Instruct-GGUF'
$alias = 'qwen2.5-1.5b-q4-k-m'
if ($Model -eq 'qwen3-4b') {
    $revision = 'bc640142c66e1fdd12af0bd68f40445458f3869b'
    $modelName = 'Qwen3-4B-Q4_K_M.gguf'
    $modelHash = '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5'
    $modelRepo = 'Qwen/Qwen3-4B-GGUF'
    $alias = 'qwen3-4b-q4-k-m'
}
$runtimeHashes = @{
    Cpu = 'aca0b3e0b4869932c8ff912c44b581c607361711c81a82dac134d93301b63c49'
    Vulkan = 'fa8d292503cb37e6962828649550eeef45418c5ebb31a8503a1fef11199174cf'
}

function Get-VerifiedAsset {
    param([string] $Url, [string] $Destination, [string] $Sha256)

    if ((Test-Path -LiteralPath $Destination -PathType Leaf) -and
        (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -eq $Sha256) {
        return
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    $download = "$Destination.partial"
    & curl.exe --fail --location --show-error --silent --retry 2 --output $download $Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $Url"
    }
    if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $Sha256) {
        throw "Download checksum failed for $Url"
    }
    Move-Item -LiteralPath $download -Destination $Destination -Force
}

$profile = $Backend.ToLowerInvariant()
$runtimeName = "llama-$release-bin-win-$profile-x64.zip"
$runtimeArchive = Join-Path $cache "runtime/$runtimeName"
$modelPath = Join-Path $cache "model/$modelName"
Get-VerifiedAsset "https://github.com/ggml-org/llama.cpp/releases/download/$release/$runtimeName" `
    $runtimeArchive $runtimeHashes[$Backend]
Get-VerifiedAsset "https://huggingface.co/$modelRepo/resolve/$revision/${modelName}?download=true" `
    $modelPath $modelHash

$runtimeDir = Join-Path $cache "runtime/$release-$profile"
$server = Join-Path $runtimeDir 'llama-server.exe'
if ($PrepareOnly) {
    Write-Output "Verified llama.cpp $release and $modelName."
    return
}
Expand-Archive -LiteralPath $runtimeArchive -DestinationPath $runtimeDir -Force

$gpuLayers = if ($Backend -eq 'Vulkan') { 99 } else { 0 }
$modelOptions = if ($Model -eq 'qwen3-4b') { @('--cache-ram', '0') } else { @() }
& $server --model $modelPath --alias $alias --host 127.0.0.1 --port $Port `
    --ctx-size 4096 --parallel 1 --n-gpu-layers $gpuLayers --threads 3 `
    --cors-origins localhost --no-cors-credentials --no-webui @modelOptions
exit $LASTEXITCODE
