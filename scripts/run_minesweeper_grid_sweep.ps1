# Balayage d'hyperparamètres du démineur (protocole de l'article) : capacité du faisceau (d_v, d_e) et gamma.
#
# Ce que l'article montre (annexe E, labyrinthe) : augmenter d_v aide toujours, d_e au-delà de 32 n'aide plus,
# et tout s'effondre si d_v <= d_e. Il ne teste ni gamma ni rho. Ici, un seul réglage change à la fois
# par rapport à la référence (d_v 10, d_e 5, gamma 5 : outputs/benchmark_grid_<S>x<S>/sheaf) :
#   sheaf_dv32 / sheaf_dv64  : d_v 32 / 64, d_e = d_v / 2
#   sheaf_g2 / sheaf_g10     : gamma 2 (valeur du sudoku) / 10, d_v 10, d_e 5
#   mpnn_pm_dv32 / _dv64     : MPNN max, 40 tours, à paramètres égaux au sheaf d_v 32 / 64 (recalculé ici)
# gamma ne change pas le nombre de paramètres : la référence MPNN PM reste outputs/benchmark_grid_<S>x<S>/mpnn_pm_max.
# Tout le reste (K dans [15, 40], éval à 100, 50 époques, lr 3e-4...) est celui des configs minesweeper_grid_*.
#
# Une commande (racine du dépôt) ; un run dont checkpoint.pt existe est sauté, le script peut être relancé :
#   powershell -ExecutionPolicy Bypass -File scripts\run_minesweeper_grid_sweep.ps1 -Size 9
# Par défaut une seed (42) pour un premier tri ; pour confirmer ce qui ressort :
#   ... -Seeds 42,123,456 -Only sheaf_dv32,mpnn_pm_dv32
# À la fin le script affiche le tableau (scripts.summarize_runs) avec les références.

param(
    [ValidateSet(6, 9)][int]$Size = 9,
    [string[]]$Seeds = @("42"),
    [string[]]$Only = @(),
    [string]$OutRoot = "",
    [switch]$SkipTests
)

$Only = @($Only | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$Seeds = @($Seeds | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ } |
    ForEach-Object { [int]$_ })

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location (Split-Path $PSScriptRoot -Parent)

$exp = if ($Size -eq 6) { "minesweeper_grid_6x6" } else { "minesweeper_grid" }
$ref = "outputs/benchmark_grid_${Size}x${Size}"
if (-not $OutRoot) { $OutRoot = "outputs/sweep_grid_${Size}x${Size}" }
$data = "datasets/minesweeper_grid_${Size}x${Size}"
if (-not (Test-Path "$data/test_ood_4x/all__inputs.npy")) {
    throw "données absentes ($data) : lance d'abord scripts\run_minesweeper_grid_benchmark.ps1 -Size $Size"
}

if (-not $SkipTests) {
    Write-Host "=== tests ===" -ForegroundColor Green
    & uv run pytest tests/test_minesweeper_grid.py -q
    if ($LASTEXITCODE -ne 0) { throw "les tests échouent : rien n'est lancé (envoie la sortie)." }
}

# sheaf : nom -> réglages du modèle ; les MPNN PM sont appariés au sheaf de même d_v
$sheafSets = [ordered]@{
    "sheaf_dv32" = @("model.agent_state_dim=32", "model.message_dim=16")
    "sheaf_dv64" = @("model.agent_state_dim=64", "model.message_dim=32")
    "sheaf_g2"   = @("model.gamma=2.0")
    "sheaf_g10"  = @("model.gamma=10.0")
}
$pmOf = [ordered]@{ "mpnn_pm_dv32" = "sheaf_dv32"; "mpnn_pm_dv64" = "sheaf_dv64" }

$all = @($sheafSets.Keys) + @($pmOf.Keys)
$selected = if ($Only.Count) { $Only } else { $all }
foreach ($n in $selected) { if ($all -notcontains $n) { throw "variante inconnue : $n (connues : $($all -join ', '))" } }

function Get-MatchedStateDim([string[]]$sets) {
    $ErrorActionPreference = "Continue"   # PowerShell 5 turns redirected stderr lines into errors
    $extra = @($sets | ForEach-Object { @("--match-set", $_) })
    $out = & uv run python -m scripts.match_params "${exp}_mpnn" --match "${exp}_sheaf" --half-message @extra 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    $out | ForEach-Object { Write-Host "    $_" }
    if ($code -ne 0) { throw "échec de match_params (code $code)" }
    $m = [regex]::Match(($out -join "`n"), "model\.agent_state_dim=(\d+)")
    if (-not $m.Success) { throw "match_params n'a pas donné de taille (voir la sortie ci-dessus)" }
    return [int]$m.Groups[1].Value
}

$runs = [ordered]@{}
foreach ($n in $sheafSets.Keys) { $runs[$n] = @("+experiment=${exp}_sheaf") + $sheafSets[$n] }
foreach ($n in $pmOf.Keys) {
    if ($selected -notcontains $n) { continue }
    Write-Host "=== taille du MPNN à paramètres égaux à $($pmOf[$n]) ===" -ForegroundColor Green
    $dv = Get-MatchedStateDim $sheafSets[$pmOf[$n]]
    $half = [Math]::Max(1, [int][Math]::Floor($dv / 2))
    Write-Host "    -> $n : agent_state_dim = $dv, messages = $half"
    $runs[$n] = @("+experiment=${exp}_mpnn", "model.agent_state_dim=$dv", "model.message_dim=$half",
                  "model.mpnn_message_dim=$half")
}

foreach ($name in $selected) {
    foreach ($seed in $Seeds) {
        $dir = "$OutRoot/$name/seed$seed"
        if (Test-Path "$dir/checkpoint.pt") {
            Write-Host "déjà fait : $dir" -ForegroundColor DarkGray
            continue
        }
        Write-Host "=== $name, seed $seed -> $dir ===" -ForegroundColor Green
        Write-Host ("    " + ($runs[$name] -join " ")) -ForegroundColor DarkGray
        $start = Get-Date
        & uv run python scripts/train.py @($runs[$name]) "training.seed=$seed" "hydra.run.dir=$dir"
        if ($LASTEXITCODE -ne 0) { throw "échec : $name seed $seed (code $LASTEXITCODE)" }
        Write-Host ("    durée : {0:N0} min" -f ((Get-Date) - $start).TotalMinutes)
    }
}

Write-Host ""
Write-Host "=== récapitulatif (références : $ref/sheaf et $ref/mpnn_pm_max, 3 seeds) ===" -ForegroundColor Green
$dirs = @("$ref/sheaf", "$ref/mpnn_pm_max") + @($all | ForEach-Object { "$OutRoot/$_" } | Where-Object { Test-Path $_ })
& uv run python -m scripts.summarize_runs @dirs --csv "$OutRoot/summary.csv"
