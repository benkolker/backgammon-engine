# Deeper-label experiment: control (old labels) vs 3-ply labels vs 3-ply + weak areas.
# Candidates are written under models\; models\champion.npz is only read. Rerun to resume labelling.
Set-Location (Split-Path $PSScriptRoot)
$py = ".\.venv\Scripts\python.exe"
& $py tools\deep_labels.py --extra 300000
if ($LASTEXITCODE -ne 0) { throw "labelling failed" }
foreach ($r in @(@("data\expert\sage1", "models\deep_control"),
                 @("data\expert\deep3", "models\deep_3ply"),
                 @("data\expert\deep3_weak", "models\deep_3ply_weak"))) {
    & $py tools\distill.py --data $r[0] --init models\champion.npz --out $r[1] --epochs 30 --lr 3e-4 --max-minutes 60
    if ($LASTEXITCODE -ne 0) { throw "training $($r[1]) failed" }
}
"champion $((Get-FileHash models\champion.npz).Hash)"
