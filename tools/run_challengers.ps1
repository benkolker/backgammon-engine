# Resume challengers B, C, D. Safe to re-run: finished models are skipped and
# partial ones continue with --resume. Do NOT run while a distill.py is active.
Set-Location (Split-Path $PSScriptRoot -Parent)
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'distill\.py') {
    "A training run is already active; not starting another."; return
}
$py = ".\.venv\Scripts\python.exe"
$runs = @(
    @("multi_h256", "data\expert\multi", "models\archive\champion_20261207_pre_distill.npz"),
    @("multiwb_h256", "data\expert\multi_wb", "models\archive\champion_20261207_pre_distill.npz"),
    @("multiwb_h384", "data\expert\multi_wb", "models\distill_h384_init.npz"))
foreach ($r in $runs) {
    $log = "models\$($r[0])\log.jsonl"
    if ((Test-Path $log) -and ((Get-Content $log -Tail 1 | ConvertFrom-Json).epoch -ge 40)) { "$($r[0]): complete"; continue }
    & $py -u tools\distill.py --data $r[1] --init $r[2] --out "models\$($r[0])" --epochs 40 --max-minutes 60 --resume
}
