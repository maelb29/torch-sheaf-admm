# Courbe d'échelle du démineur : chaque modèle est agrandi jusqu'à ce qu'il ne progresse plus,
# pour comparer Sheaf-ADMM et MPNN "au meilleur de chacun" (et pas seulement à paramètres égaux).
#
# Paliers (doublement de d_v ; d_e = d_v / 2 plafonné à 32 pour le sheaf, cf. annexe E de l'article ;
# messages MPNN = d_v / 2) :
#   sheaf : d_v 10 · 32 · 64 · 128
#   MPNN  : d_v 84 · 164 · 213 · 240 · 360 · 512
# Tous à 100 époques (à 50, les gros modèles sont sous-entraînés), le reste comme minesweeper_grid_*.
# En 9x9, les paliers déjà entraînés 100 époques sont repris sans réentraîner :
#   sheaf_dv10 -> benchmark_grid_9x9_long/sheaf, mpnn_dv84 -> .../mpnn_pm_max, mpnn_dv213 -> .../mpnn_big_max.
# Ordre : du moins cher au plus cher, en alternant les deux modèles (les plateaux se dessinent tôt).
# Le nombre de paramètres de chaque palier est écrit dans <dossier>/params.json et affiché à la fin.
#
# Étape 1, une seed pour situer les plateaux (à relancer après une coupure : les runs finis sont sautés) :
#   powershell -ExecutionPolicy Bypass -File scripts\run_minesweeper_grid_scaling.ps1 -Size 9
# Étape 2, 3 seeds autour du plateau, par exemple :
#   ... -Seeds 42,123,456 -Only sheaf_dv64,sheaf_dv128,mpnn_dv360,mpnn_dv512
# Tableau seul, sans rien lancer : ... -SummaryOnly

param(
    [ValidateSet(6, 9)][int]$Size = 9,
    [int]$Epochs = 100,
    [string[]]$Seeds = @("42"),
    [string[]]$Only = @(),
    [string]$OutRoot = "",
    [switch]$SkipTests,
    [switch]$SummaryOnly
)

$Only = @($Only | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$Seeds = @($Seeds | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ } |
    ForEach-Object { [int]$_ })

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location (Split-Path $PSScriptRoot -Parent)

$exp = if ($Size -eq 6) { "minesweeper_grid_6x6" } else { "minesweeper_grid" }
if (-not $OutRoot) { $OutRoot = "outputs/scaling_grid_${Size}x${Size}" }
$data = "datasets/minesweeper_grid_${Size}x${Size}"
if (-not (Test-Path "$data/test_ood_4x/all__inputs.npy")) {
    throw "données absentes ($data) : lance d'abord scripts\run_minesweeper_grid_benchmark.ps1 -Size $Size"
}

function Sheaf([int]$dv, [int]$de) {
    @{ exp = "${exp}_sheaf"; sets = @("model.agent_state_dim=$dv", "model.message_dim=$de") }
}
function Mpnn([int]$dv) {
    $h = [Math]::Max(1, [int][Math]::Floor($dv / 2))
    @{ exp = "${exp}_mpnn"; sets = @("model.agent_state_dim=$dv", "model.message_dim=$h", "model.mpnn_message_dim=$h") }
}
# ordre d'exécution : du moins cher au plus cher
$ladder = [ordered]@{
    "sheaf_dv10"  = Sheaf 10 5
    "mpnn_dv84"   = Mpnn 84
    "mpnn_dv164"  = Mpnn 164
    "mpnn_dv213"  = Mpnn 213
    "mpnn_dv240"  = Mpnn 240
    "sheaf_dv32"  = Sheaf 32 16
    "mpnn_dv360"  = Mpnn 360
    "sheaf_dv64"  = Sheaf 64 32
    "mpnn_dv512"  = Mpnn 512
    "sheaf_dv128" = Sheaf 128 32
}
$reuse = @{}
if ($Size -eq 9 -and $Epochs -eq 100) {
    $reuse = @{ "sheaf_dv10" = "outputs/benchmark_grid_9x9_long/sheaf";
                "mpnn_dv84" = "outputs/benchmark_grid_9x9_long/mpnn_pm_max";
                "mpnn_dv213" = "outputs/benchmark_grid_9x9_long/mpnn_big_max" }
}
function DirOf([string]$name) { if ($reuse.ContainsKey($name)) { $reuse[$name] } else { "$OutRoot/$name" } }

$selected = if ($Only.Count) { $Only } else { @($ladder.Keys) }
foreach ($n in $selected) { if (-not $ladder.Contains($n)) { throw "palier inconnu : $n (connus : $(@($ladder.Keys) -join ', '))" } }

if (-not $SummaryOnly) {
    if (-not $SkipTests) {
        Write-Host "=== tests ===" -ForegroundColor Green
        & uv run pytest tests/test_minesweeper_grid.py -q
        if ($LASTEXITCODE -ne 0) { throw "les tests échouent : rien n'est lancé (envoie la sortie)." }
    }
    foreach ($name in $selected) {
        $v = $ladder[$name]
        $dir = DirOf $name
        if (-not (Test-Path "$dir/params.json")) {
            $extra = @($v.sets | ForEach-Object { @("--set", $_) })
            $ErrorActionPreference = "Continue"   # PowerShell 5 turns redirected stderr lines into errors
            $out = & uv run python -m scripts.count_params $v.exp @extra --json "$dir/params.json" 2>&1
            $code = $LASTEXITCODE
            $ErrorActionPreference = "Stop"
            if ($code -ne 0) { $out | ForEach-Object { Write-Host "    $_" }; throw "échec du comptage des paramètres : $name" }
            Write-Host ("{0,-12} {1}" -f $name, ($out | Select-String "parameters" | Select-Object -Last 1))
        }
        foreach ($seed in $Seeds) {
            $run = "$dir/seed$seed"
            if (Test-Path "$run/checkpoint.pt") {
                Write-Host "déjà fait : $run" -ForegroundColor DarkGray
                continue
            }
            Write-Host "=== $name, seed $seed, $Epochs époques -> $run ===" -ForegroundColor Green
            $args_ = @("+experiment=$($v.exp)") + $v.sets + @("training.epochs=$Epochs", "training.seed=$seed", "hydra.run.dir=$run")
            Write-Host ("    " + ($args_ -join " ")) -ForegroundColor DarkGray
            $start = Get-Date
            & uv run python scripts/train.py @args_
            if ($LASTEXITCODE -ne 0) { throw "échec : $name seed $seed (code $LASTEXITCODE)" }
            Write-Host ("    durée : {0:N0} min" -f ((Get-Date) - $start).TotalMinutes)
        }
    }
}

Write-Host ""
Write-Host "=== courbe d'échelle ($Epochs époques ; juger le plateau sur la dernière colonne, 4x) ===" -ForegroundColor Green
$dirs = @(@($ladder.Keys) | ForEach-Object { DirOf $_ } | Where-Object { Test-Path $_ })
New-Item -ItemType Directory -Force $OutRoot | Out-Null
& uv run python -m scripts.summarize_runs @dirs --csv "$OutRoot/summary.csv"
