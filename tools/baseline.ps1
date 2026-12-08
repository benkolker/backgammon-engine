# Baseline of the champion against Open Sage and GNU Backgammon. Resumable: run again to continue.
# Results: logs\compete\*.jsonl (games) and logs\compete\summary.jsonl.
Set-Location (Split-Path $PSScriptRoot)
$runs = @(
    # name,                opponent,    a,            match, pairs, extra
    @("sage1_money",      "sage@1ply", "champion@0", 0, 20000, ""),
    @("sage1_cubeless",   "sage@1ply", "champion@0", 0, 20000, "--cubeless"),
    @("sage1_1pt",        "sage@1ply", "champion@0", 1, 5000, ""),
    @("sage1_3pt",        "sage@1ply", "champion@0", 3, 3000, ""),
    @("sage1_5pt",        "sage@1ply", "champion@0", 5, 3000, ""),
    @("sage1_7pt",        "sage@1ply", "champion@0", 7, 3000, ""),
    @("sage1_9pt",        "sage@1ply", "champion@0", 9, 2000, ""),
    @("sage1_11pt",       "sage@1ply", "champion@0", 11, 2000, ""),
    @("sage1_vs_f1_money", "sage@1ply", "champion@1", 0, 8000, ""),
    @("gnubg0_cubeless",  "gnubg@0",   "champion@0", 0, 3000, "--cubeless"),
    @("gnubg0_money",     "gnubg@0",   "champion@0", 0, 2000, ""),
    @("gnubg0_7pt",       "gnubg@0",   "champion@0", 7, 600, ""),
    @("gnubg2_money",     "gnubg@2",   "champion@1", 0, 160, "")
)
New-Item -ItemType Directory -Force logs\compete | Out-Null
foreach ($r in $runs) {
    $name, $b, $a, $match, $pairs, $extra = $r
    $cmd = @("-m", "bgengine", "compete", "--a", $a, "--b", $b, "--match", $match, "--pairs", $pairs,
             "--seed", "20261208", "--out", "logs\compete\$name.jsonl")
    if ($extra) { $cmd += $extra }
    $out = .\.venv\Scripts\python.exe @cmd
    if ($LASTEXITCODE -ne 0) { "$name FAILED"; continue }
    $line = ($out -join "") -replace "\s+", " "
    "$name $line"
    Add-Content logs\compete\summary.jsonl $line -Encoding ascii
}
