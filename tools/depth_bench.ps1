# Search-depth benchmark (cubeless, duplicate dice). Resumable. Results: logs\compete\depth_*.jsonl, summary in logs\compete\depth_summary.jsonl
Set-Location (Split-Path $PSScriptRoot)
$runs = @(
    @("depth_f1_sage1",   "champion@1",  "sage@1ply", 4000),
    @("depth_f1_gnubg0",  "champion@1",  "gnubg@0",   3000),
    @("depth_f0_gnubg1",  "champion@0",  "gnubg@1",   2000),
    @("depth_f1_gnubg1",  "champion@1",  "gnubg@1",   1000),
    @("depth_f2f_sage1",  "champion@2f", "sage@1ply", 600),
    @("depth_f2_sage1",   "champion@2",  "sage@1ply", 300)
)
foreach ($r in $runs) {
    $name, $a, $b, $pairs = $r
    $t = Get-Date
    $out = .\.venv\Scripts\python.exe -m bgengine compete --a $a --b $b --match 0 --pairs $pairs --cubeless --seed 20261209 --out "logs\compete\$name.jsonl"
    if ($LASTEXITCODE -ne 0) { "$name FAILED"; continue }
    $line = ($out -join "") -replace "\s+", " "
    "$name $([int]((Get-Date) - $t).TotalSeconds)s $line"
    Add-Content logs\compete\depth_summary.jsonl $line -Encoding ascii
}
