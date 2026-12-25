$ErrorActionPreference = 'Stop'
$root = 'D:\bishe\data\imagenet'
$url = 'https://cs231n.stanford.edu/tiny-imagenet-200.zip'
$total = [int64]248100043
$parts = 8
$chunk = [int64][math]::Ceiling($total / $parts)
$curl = 'C:\Windows\System32\curl.exe'
$jobs = @()
for ($i = 0; $i -lt $parts; $i++) {
    $start = [int64]($i * $chunk)
    $end = [math]::Min($total - 1, [int64](($i + 1) * $chunk - 1))
    $part = Join-Path $root ('tiny-imagenet.part{0:D2}' -f $i)
    $log = Join-Path $root ('tiny-imagenet.part{0:D2}.log' -f $i)
    $jobs += Start-Job -ArgumentList $url,$curl,$start,$end,$part,$log -ScriptBlock {
        param($url,$curl,$rangeStart,$rangeEnd,$part,$log)
        $ErrorActionPreference='Stop'
        $expected=[int64]($rangeEnd-$rangeStart+1)
        for($attempt=1; $attempt -le 100; $attempt++) {
            $existing=if(Test-Path -LiteralPath $part){(Get-Item -LiteralPath $part).Length}else{0}
            if($existing -gt $expected){throw "Segment larger than expected: $part $existing/$expected"}
            if($existing -eq $expected){"complete $existing/$expected" | Set-Content -LiteralPath $log; return}
            $requestStart=$rangeStart+$existing
            $tmp="$part.next"
            $hdr="$part.headers"
            Remove-Item -LiteralPath $tmp,$hdr -Force -ErrorAction SilentlyContinue
            $ErrorActionPreference='Continue'
            & $curl -fLsS --max-time 180 --range "$requestStart-$rangeEnd" -D $hdr $url -o $tmp 2>$null
            $ErrorActionPreference='Stop'
            $code=$LASTEXITCODE
            if((Test-Path -LiteralPath $tmp) -and (Test-Path -LiteralPath $hdr)) {
                $actual=(Get-Item -LiteralPath $tmp).Length
                # Range is explicit; reject a server/proxy that ignores it and returns more than requested.
                if($actual -gt 0 -and $actual -le ($rangeEnd-$requestStart+1)) {
                    $stream=[IO.File]::Open($part,[IO.FileMode]::Append,[IO.FileAccess]::Write)
                    try {$bytes=[IO.File]::ReadAllBytes($tmp); $stream.Write($bytes,0,$bytes.Length)} finally {$stream.Dispose()}
                }
            }
            Remove-Item -LiteralPath $tmp,$hdr -Force -ErrorAction SilentlyContinue
            $now=if(Test-Path -LiteralPath $part){(Get-Item -LiteralPath $part).Length}else{0}
            "$now/$expected attempt=$attempt curl=$code" | Set-Content -LiteralPath $log
            if($now -lt $expected){Start-Sleep -Seconds 2}
        }
        throw "Too many retries: $part"
    }
}
$jobs | Wait-Job | Out-Null
$failed=@($jobs | Where-Object State -ne 'Completed')
$jobs | Receive-Job -ErrorAction SilentlyContinue
$jobs | Remove-Job -Force
if($failed.Count){throw 'Some download segments failed; segment files/logs retained for resume.'}
for($i=0;$i -lt $parts;$i++) {
    $part=Join-Path $root ('tiny-imagenet.part{0:D2}' -f $i)
    $expected=[math]::Min($chunk,$total-[int64]($i*$chunk))
    if((Get-Item -LiteralPath $part).Length -ne $expected){throw "Bad segment size: $part"}
}
$tmp=Join-Path $root 'tiny-imagenet-200.zip.partial'
$out=[IO.File]::Create($tmp)
try { for($i=0;$i -lt $parts;$i++){ $part=Join-Path $root ('tiny-imagenet.part{0:D2}' -f $i); $bytes=[IO.File]::ReadAllBytes($part); $out.Write($bytes,0,$bytes.Length) } } finally {$out.Dispose()}
if((Get-Item -LiteralPath $tmp).Length -ne $total){throw 'Combined ZIP size mismatch'}
Move-Item -LiteralPath $tmp -Destination (Join-Path $root 'tiny-imagenet-200.zip') -Force
Get-Item -LiteralPath (Join-Path $root 'tiny-imagenet-200.zip') | Select-Object FullName,Length


