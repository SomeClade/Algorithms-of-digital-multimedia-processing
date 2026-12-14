$ErrorActionPreference = "Stop"
$image = "iz-variant2-cuda:2.22"
$imageId = docker image ls --quiet $image
if ($LASTEXITCODE -ne 0) {
    throw "Start Docker Desktop and run this script again."
}
if (-not $imageId) {
    Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot "Dockerfile.cuda") |
        docker build --tag $image -
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

docker run --rm --gpus all --name iz-variant2-cuda-run `
    --mount "type=bind,source=$PSScriptRoot,target=/app" `
    --mount "type=volume,source=iz-mnist-cache,target=/root/.keras" `
    $image python -u variant2.py --cuda
exit $LASTEXITCODE
