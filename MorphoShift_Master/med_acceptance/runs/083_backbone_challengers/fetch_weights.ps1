$ErrorActionPreference = 'Stop'
$destination = Join-Path $PSScriptRoot 'weights'
New-Item -ItemType Directory -Path $destination -Force | Out-Null
$models = @(
    'davit_base.msft_in1k',
    'pvt_v2_b5.in1k',
    'convnextv2_base.fcmae_ft_in1k',
    'beitv2_base_patch16_224.in1k_ft_in1k',
    'tnt_b_patch16_224.in1k',
    'swin_base_patch4_window7_224.ms_in1k'
)
$models | ForEach-Object -ThrottleLimit 3 -Parallel {
    $ErrorActionPreference = 'Stop'
    $model = $_
    $folder = $using:destination
    $path = Join-Path $folder "$model.safetensors"
    $tempPath = "$path.partial"
    $metaPath = Join-Path $folder "$model.json"
    try {
        if (Test-Path -LiteralPath $metaPath) {
            $metadata = Get-Content -LiteralPath $metaPath -Raw | ConvertFrom-Json
        } else {
            $repository = "timm/$model"
            $info = Invoke-RestMethod -Uri "https://huggingface.co/api/models/${repository}?blobs=true" -TimeoutSec 45
            $asset = $info.siblings | Where-Object rfilename -eq 'model.safetensors'
            if ($info.sha -notmatch '^[a-f0-9]{40}$' -or $asset.lfs.sha256 -notmatch '^[a-f0-9]{64}$') {
                throw 'Missing pinned revision or publisher SHA256'
            }
            $metadata = @{
                url = "https://huggingface.co/$repository/resolve/$($info.sha)/model.safetensors"
                sha256 = $asset.lfs.sha256
                size = $asset.size
                revision = $info.sha
            }
            $metadata | ConvertTo-Json | Set-Content -LiteralPath $metaPath
        }
        if ((Test-Path -LiteralPath $path) -and
            ((Get-FileHash -LiteralPath $path).Hash -eq $metadata.sha256)) {
            Write-Output "$model verified"
            return
        }
        & curl.exe --fail --location --silent --show-error --retry 2 --connect-timeout 30 --max-time 900 --output $tempPath $metadata.url
        if ($LASTEXITCODE -ne 0) { throw "curl exit $LASTEXITCODE" }
        if ((Get-Item -LiteralPath $tempPath).Length -ne $metadata.size -or
            (Get-FileHash -LiteralPath $tempPath).Hash -ne $metadata.sha256) {
            throw 'Publisher checksum or file size mismatch'
        }
        Move-Item -LiteralPath $tempPath -Destination $path -Force
        Write-Output "$model downloaded and verified"
    } catch {
        Write-Error "${model}: $_" -ErrorAction Continue
    }
}
