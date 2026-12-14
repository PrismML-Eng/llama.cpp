<#
.SYNOPSIS
  One-command test of the Prism llama.cpp fork on an Intel GPU (Windows).

.DESCRIPTION
  Downloads the latest Prism release (SYCL and/or Vulkan) and a Ternary Bonsai model, checks the GPU is visible,
  runs prompt-processing and decode benchmarks, optionally an MTP (speculative decoding) check, and writes a
  report to paste back. Re-running reuses everything already downloaded.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File intel\run.ps1
  powershell -ExecutionPolicy Bypass -File intel\run.ps1 -Model 2.5-27B-PQ2_0 -Backend both -Mtp
#>
param(
    [ValidateSet('2.5-27B-PTQ1_0', '2.5-27B-PQ2_0', '2.5-27B-Q2_0', '2-27B-PTQ1_0', '2-27B-PQ2_0', '2-27B-Q2_0')]
    [string] $Model = '2.5-27B-PTQ1_0',
    [ValidateSet('sycl', 'vulkan', 'both')]
    [string] $Backend = 'sycl',
    [string] $Tag = 'latest',          # a Prism release tag such as prism-b12232-f702476
    [switch] $Mtp,                     # also measure MTP speculative decoding (2.5 models only)
    [switch] $Long,                    # also measure decode at 16K context
    [string] $Dir = "$PSScriptRoot\work"
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$models = @{
    '2.5-27B-PTQ1_0' = @('prism-ml/Ternary-Bonsai-2.5-27B-gguf', 'Ternary-Bonsai-2.5-27B-PTQ1_0', '929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe', 'e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431')
    '2.5-27B-PQ2_0'  = @('prism-ml/Ternary-Bonsai-2.5-27B-gguf', 'Ternary-Bonsai-2.5-27B-PQ2_0',  '103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85', 'ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23')
    '2.5-27B-Q2_0'   = @('prism-ml/Ternary-Bonsai-2.5-27B-gguf', 'Ternary-Bonsai-2.5-27B-Q2_0',   '84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa', 'b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306')
    '2-27B-PTQ1_0'   = @('prism-ml/Ternary-Bonsai-2-27B-gguf',   'Ternary-Bonsai-2-27B-PTQ1_0',   '53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3', $null)
    '2-27B-PQ2_0'    = @('prism-ml/Ternary-Bonsai-2-27B-gguf',   'Ternary-Bonsai-2-27B-PQ2_0',    '3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1', $null)
    '2-27B-Q2_0'     = @('prism-ml/Ternary-Bonsai-2-27B-gguf',   'Ternary-Bonsai-2-27B-Q2_0',     '4f99aed01b8a877e153f9aa6569a4440fe17c59701cc0953e36d7f460549e70e', $null)
}
$repo, $stem, $sha, $mtpSha = $models[$Model]
if ($Mtp -and -not $mtpSha) { throw "-Mtp needs a 2.5 model; $Model has no MTP file" }

New-Item -ItemType Directory -Force -Path $Dir, "$Dir\models", "$Dir\results" | Out-Null
$stamp  = Get-Date -Format 'yyyyMMdd-HHmmss'
$report = "$Dir\results\report-$stamp.md"
$log    = New-Object System.Collections.Generic.List[string]
function Say([string] $s) { Write-Host $s; $log.Add($s) }

function Get-File([string] $url, [string] $dest) {
    # curl.exe ships with Windows 10+; resume and retry because large downloads can drop mid-transfer
    & curl.exe -fL --retry 8 --retry-delay 5 --retry-all-errors -C - -o "$dest.part" $url
    if ($LASTEXITCODE -ne 0) { throw "download failed ($LASTEXITCODE): $url" }
    Move-Item -Force "$dest.part" $dest
}
function Get-Verified([string] $url, [string] $dest, [string] $want) {
    if ((Test-Path $dest) -and ((Get-FileHash -Algorithm SHA256 $dest).Hash.ToLower() -eq $want)) { return }
    Write-Host "downloading $url"
    Get-File $url $dest
    $got = (Get-FileHash -Algorithm SHA256 $dest).Hash.ToLower()
    if ($got -ne $want) { Remove-Item $dest; throw "sha256 mismatch for $dest ($got)" }
}

# 1. release
$api = if ($Tag -eq 'latest') { 'https://api.github.com/repos/PrismML-Eng/llama.cpp/releases/latest' } else { "https://api.github.com/repos/PrismML-Eng/llama.cpp/releases/tags/$Tag" }
$rel = Invoke-RestMethod -UseBasicParsing -Uri $api -Headers @{ 'User-Agent' = 'prism-intel-quickstart' }
$Tag = $rel.tag_name
function Get-Asset([string] $suffix) {
    $a = $rel.assets | Where-Object { $_.name -like "*-bin-$suffix.zip" } | Select-Object -First 1
    if (-not $a) { throw "release $Tag has no *-bin-$suffix.zip" }
    $zip = "$Dir\$($a.name)"
    if (-not (Test-Path $zip)) { Write-Host "downloading $($a.name)"; Get-File $a.browser_download_url $zip }
    return $zip
}
$bins = @{}
if ($Backend -in 'sycl', 'both') {
    $d = "$Dir\$Tag-sycl"
    if (-not (Test-Path "$d\llama-bench.exe")) {
        Expand-Archive -Force (Get-Asset 'win-cpu-x64') $d      # the SYCL archive is an add-on on top of the CPU archive
        Expand-Archive -Force (Get-Asset 'win-sycl-x64') $d
    }
    $bins['sycl'] = $d
}
if ($Backend -in 'vulkan', 'both') {
    $d = "$Dir\$Tag-vulkan"
    if (-not (Test-Path "$d\llama-bench.exe")) { Expand-Archive -Force (Get-Asset 'win-vulkan-x64') $d }
    $bins['vulkan'] = $d
}

# 2. model
$hf = "https://huggingface.co/$repo/resolve/main"
$gguf = "$Dir\models\$stem.gguf"
Get-Verified "$hf/$stem.gguf" $gguf $sha
if ($Mtp) { $mtpGguf = "$Dir\models\$stem-mtp.gguf"; Get-Verified "$hf/$stem-mtp.gguf" $mtpGguf $mtpSha }

# 3. system
$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Intel' } | Select-Object -First 1
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$os  = (Get-CimInstance Win32_OperatingSystem).Caption
Say "# Prism llama.cpp on Intel: $Model"
Say ''
Say "- release: $Tag"
Say "- model: $stem.gguf (sha256 $($sha.Substring(0,12))...)"
Say "- GPU: $($gpu.Name), driver $($gpu.DriverVersion)"
Say "- CPU: $cpu, RAM $ram GB, $os"
Say ''

# 4. benchmarks
function Bench([string] $be, [string] $label, [hashtable] $vars, [string[]] $extra) {
    $exe = "$($bins[$be])\llama-bench.exe"
    foreach ($k in $vars.Keys) { Set-Item "env:$k" $vars[$k] }
    $common = @('-m', $gguf, '-ngl', '99', '-fa', '1', '-r', '3', '-o', 'json')
    if ($be -eq 'sycl') { $common += @('-ctk', 'q4_0', '-ctv', 'q4_0') }
    $ErrorActionPreference = 'Continue'   # native stderr must not abort the script
    $out = & $exe @common @extra 2> "$Dir\results\bench-$be-$label-$stamp.err"
    $ErrorActionPreference = 'Stop'
    foreach ($k in $vars.Keys) { Remove-Item "env:$k" -ErrorAction SilentlyContinue }
    if ($LASTEXITCODE -ne 0) { Say "| $be | $label | FAILED (see bench-$be-$label-$stamp.err) | | |"; return }
    foreach ($r in ($out | Out-String | ConvertFrom-Json)) {
        $test = if ($r.n_gen -gt 0) { "tg$($r.n_gen)" + $(if ($r.n_depth) { " @ $($r.n_depth)" } else { '' }) } else { "pp$($r.n_prompt)" }
        Say ("| {0} | {1} | {2} | {3:N1} | {4:N1} |" -f $be, $label, $test, $r.avg_ts, $r.stddev_ts)
    }
}
foreach ($be in $bins.Keys) {
    $ErrorActionPreference = 'Continue'
    & "$($bins[$be])\llama-cli.exe" --list-devices 2>&1 | Out-File "$Dir\results\devices-$be-$stamp.txt"
    $ErrorActionPreference = 'Stop'
    if (-not (Select-String -Quiet -Path "$Dir\results\devices-$be-$stamp.txt" -Pattern 'Intel')) {
        throw "no Intel GPU visible to the $be build; see $Dir\results\devices-$be-$stamp.txt (driver installed?)"
    }
}
Say '| backend | setting | test | tokens/s | +- |'
Say '|---|---|---|---|---|'
foreach ($be in $bins.Keys) {
    Bench $be 'default' @{} @('-p', '512', '-n', '128')
    if ($be -eq 'sycl' -and $stem -notlike '*-Q2_0') { Bench $be 'T2=all' @{ GGML_SYCL_PTQ1_T2 = 'all' } @('-p', '512', '-n', '128') }
    if ($Long) { Bench $be 'default' @{} @('-p', '0', '-n', '128', '-d', '16384') }
}
Say ''

# 5. MTP
if ($Mtp) {
    $prompts = @(
        'Write a Python function that parses an ISO 8601 date string and returns a datetime, with tests.',
        'Explain how a hash map handles collisions, with a short example.',
        'List the HTTP status codes a REST API should return for common errors, one line each.',
        'Plan a three-day trip to Kyoto for someone who likes food and temples.')
    function Arm([string] $be, [string] $name, [string[]] $spec) {
        $sargs = @('-m', ('"' + $mtpGguf + '"'), '-ngl', '99', '-fa', 'on', '-c', '8192', '-np', '1', '--jinja', '--host', '127.0.0.1', '--port', '18460') + $spec
        if ($be -eq 'sycl') { $sargs += @('-ctk', 'q4_0', '-ctv', 'q4_0') }
        $p = Start-Process -PassThru -WindowStyle Hidden -FilePath "$($bins[$be])\llama-server.exe" -ArgumentList $sargs `
            -RedirectStandardError "$Dir\results\server-$be-$name-$stamp.log"
        for ($i = 0; $i -lt 300; $i++) { try { if ((Invoke-RestMethod -UseBasicParsing http://127.0.0.1:18460/health).status -eq 'ok') { break } } catch {}; Start-Sleep 1 }
        $n = 0; $ms = 0.0; $d = 0; $a = 0; $texts = @()
        foreach ($q in $prompts) {
            $body = @{ messages = @(@{ role = 'user'; content = $q }); max_tokens = 256; temperature = 0; top_k = 1; top_p = 1; min_p = 0
                       repeat_penalty = 1; seed = 42; cache_prompt = $false; chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5
            $r = Invoke-RestMethod -UseBasicParsing -Method Post -ContentType 'application/json' -Uri http://127.0.0.1:18460/v1/chat/completions -Body $body
            $n += $r.timings.predicted_n; $ms += $r.timings.predicted_ms; $d += [int]$r.timings.draft_n; $a += [int]$r.timings.draft_n_accepted
            $texts += $r.choices[0].message.content
        }
        Stop-Process -Id $p.Id -Force
        Start-Sleep 2
        return @{ tps = 1000.0 * $n / $ms; d = $d; a = $a; texts = $texts }
    }
    Say '| backend | decode | tokens/s | drafts accepted | output same as plain |'
    Say '|---|---|---|---|---|'
    foreach ($be in $bins.Keys) {
        $plain = Arm $be 'plain' @()
        $mtp3  = Arm $be 'mtp3' @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-n-min', '0', '--spec-draft-p-min', '0.1')
        $same = 0; for ($i = 0; $i -lt $prompts.Count; $i++) { if ($plain.texts[$i] -eq $mtp3.texts[$i]) { $same++ } }
        Say ("| {0} | plain | {1:N1} | | |" -f $be, $plain.tps)
        Say ("| {0} | MTP, 3 drafts | {1:N1} ({2:N2}x) | {3}/{4} ({5:P0}) | {6}/{7} |" -f $be, $mtp3.tps, ($mtp3.tps / $plain.tps), $mtp3.a, $mtp3.d, ($(if ($mtp3.d) { $mtp3.a / $mtp3.d } else { 0 })), $same, $prompts.Count)
    }
    Say ''
}

$log | Set-Content -Encoding utf8 $report
Write-Host ''
Write-Host "Report written to $report. Paste its contents back to the Prism team."
