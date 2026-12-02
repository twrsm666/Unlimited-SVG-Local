# Download baidu/Unlimited-SVG from ModelScope (resumable, multi-connection for weights).
# Usage: powershell -ExecutionPolicy Bypass -File download_model.ps1
$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$dest = Join-Path $root "model"
$base = "https://modelscope.cn/models/baidu/Unlimited-SVG/resolve/master"
$big  = "model-00001-of-000001.safetensors"
$bigSize = 6672547088
$parts = 6
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$small = @(
  ".gitattributes", "LICENSE", "README.md", "config.json", "configuration.json",
  "configuration_deepseek_v2.py", "conversation.py", "deepencoder.py",
  "modeling_deepseekv2.py", "modeling_unlimitedsvg.py",
  "model.safetensors.index.json", "processor_config.json",
  "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"
)

foreach ($f in $small) {
  $out = Join-Path $dest $f
  if ((Test-Path $out) -and (Get-Item $out).Length -gt 0) { Write-Host "[skip] $f"; continue }
  Write-Host "[get ] $f"
  curl.exe -sL --fail --retry 20 --retry-delay 3 --retry-all-errors -o $out "$base/$f"
}

$out = Join-Path $dest $big
$have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
if ($have -eq $bigSize) {
  Write-Host "[skip] $big (complete)"
} else {
  # 分块范围固定，与主文件是否残留无关；中断后可准确复用已有分块。
  $partDir = Join-Path $dest "$big.parts"
  New-Item -ItemType Directory -Force -Path $partDir | Out-Null
  $chunk = [math]::Ceiling($bigSize / $parts)
  $jobs = @()
  for ($i = 0; $i -lt $parts; $i++) {
    $s = $i * $chunk
    $e = [math]::Min($bigSize - 1, $s + $chunk - 1)
    $want = $e - $s + 1
    $partFile = Join-Path $partDir ("part{0:D2}" -f $i)
    $job = [pscustomobject]@{ Proc = $null; File = $partFile; Want = $want; Range = "$s-$e" }
    $jobs += $job
    if ((Test-Path $partFile) -and (Get-Item $partFile).Length -eq $want) {
      Write-Host "[skip] chunk $($job.Range) (complete)"
      continue
    }
    Write-Host "[get ] chunk $($job.Range)"
    $args = @("-sL", "--fail", "--retry", "100", "--retry-delay", "3", "--retry-all-errors",
              "-r", "$s-$e", "-o", $partFile, "$base/$big")
    $job.Proc = Start-Process -FilePath "curl.exe" -ArgumentList $args -PassThru -WindowStyle Hidden
  }
  foreach ($j in $jobs) {
    if ($null -ne $j.Proc) {
      $j.Proc.WaitForExit()
      if ($j.Proc.ExitCode -ne 0) { throw "chunk $($j.Range) curl exit $($j.Proc.ExitCode)" }
    }
    $size = if (Test-Path $j.File) { (Get-Item $j.File).Length } else { 0 }
    if ($size -ne $j.Want) { throw "chunk $($j.Range) size $size != $($j.Want)" }
  }

  # 全部分块校验成功后才替换主文件，避免旧半成品污染新下载。
  $assemble = "$out.assemble"
  $stream = [System.IO.File]::Open($assemble, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write)
  try {
    foreach ($j in $jobs) {
      $src = [System.IO.File]::OpenRead($j.File)
      try { $src.CopyTo($stream) } finally { $src.Close() }
    }
  } finally {
    $stream.Close()
  }
  if ((Get-Item $assemble).Length -ne $bigSize) { throw "assembled weights have incorrect size" }
  Move-Item -Force $assemble $out
  foreach ($j in $jobs) { Remove-Item -LiteralPath $j.File -Force }
  Remove-Item -LiteralPath $partDir -Force
}

$w = Get-Item $out
if ($w.Length -ne $bigSize) { throw "weights size $($w.Length) != $bigSize" }
Write-Host ("[ok  ] weights {0:N2} GB" -f ($w.Length / 1GB))
