# Build the JHE manuscript locally with MiKTeX (no Overleaf needed).
# Usage (from the repository root or from BaiA):
#   powershell -ExecutionPolicy Bypass -File BaiA/build_manuscript.ps1              # manuscript PDF + zips
#   powershell -ExecutionPolicy Bypass -File BaiA/build_manuscript.ps1 -Figures     # first redraw Fig. 2-7 from BaiA/outputs
#   powershell -ExecutionPolicy Bypass -File BaiA/build_manuscript.ps1 -Supplement  # also compile the Supplemental Materials
#
# Source:  BaiA/overleaf/main.tex, references.bib, figures/   (edit these, in any text editor)
# Writes:  BaiA/Mai_et_al_Manuscript.pdf        manuscript PDF to check and upload
#          BaiA/overleaf_JHE.zip                LaTeX source package (main.tex, bib, cls, bst, figures/)
#          BaiA/submission_figures_JHE.zip      Fig1.pdf ... FigN.pdf, one file per figure for Editorial Manager
#          BaiA/overleaf_supplement.pdf         with -Supplement (copy it to Supplemental_Materials.pdf yourself
#                                               only when you publish a new Zenodo version)
# Build files go to BaiA/build/ and BaiA/build_supp/; the previous PDF is kept as BaiA/build/previous.pdf.
param([switch]$Figures, [switch]$Supplement)

$ErrorActionPreference = "Stop"
$BaiA = $PSScriptRoot
$Src = Join-Path $BaiA "overleaf"

foreach ($exe in "pdflatex", "bibtex", "python") {
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { throw "$exe not found. Install MiKTeX (https://miktex.org) or Python and reopen the terminal." }
}

function Invoke-Tool([string]$dir, [string]$exe, [string[]]$arguments) {
    Push-Location $dir
    try {
        & $exe @arguments | Out-Null
        return $LASTEXITCODE
    } finally { Pop-Location }
}

function Build-Latex([string]$srcDir, [string]$buildDir, [string]$main) {
    if (Test-Path $buildDir) { Get-ChildItem $buildDir -Exclude previous.pdf | Remove-Item -Recurse -Force }
    New-Item -ItemType Directory -Force $buildDir | Out-Null
    Copy-Item (Join-Path $srcDir "*") $buildDir -Recurse -Force
    $tex = @("-interaction=nonstopmode", "-halt-on-error", $main)
    # MiKTeX installs missing packages on the fly; allow it without a dialog.
    $env:MIKTEX_AUTOINSTALL = "1"
    $code = Invoke-Tool $buildDir "pdflatex" $tex
    if ($code -ne 0) { Show-LatexErrors $buildDir $main; throw "pdflatex failed on $main (see $buildDir\$main.log)" }
    if (Test-Path (Join-Path $buildDir "*.bib")) {
        $code = Invoke-Tool $buildDir "bibtex" @($main)
        if ($code -ne 0) { Get-Content (Join-Path $buildDir "$main.blg") | Select-String "error|Warning" | Out-Host; throw "bibtex failed on $main" }
    }
    foreach ($pass in 1, 2) {
        $code = Invoke-Tool $buildDir "pdflatex" $tex
        if ($code -ne 0) { Show-LatexErrors $buildDir $main; throw "pdflatex failed on $main (pass $pass)" }
    }
    $log = Get-Content (Join-Path $buildDir "$main.log") -Raw
    $problems = [regex]::Matches($log, "(Reference|Citation) [^\n]* undefined[^\n]*") | ForEach-Object { $_.Value.Trim() } | Sort-Object -Unique
    if ($problems) { Write-Host "WARNING: undefined references or citations:" -ForegroundColor Yellow; $problems | ForEach-Object { Write-Host "  $_" -ForegroundColor Yellow } }
    $pages = [regex]::Match($log, "Output written on .*\((\d+) pages").Groups[1].Value
    return $pages
}

function Show-LatexErrors([string]$buildDir, [string]$main) {
    $logFile = Join-Path $buildDir "$main.log"
    if (Test-Path $logFile) { Select-String -Path $logFile -Pattern "^! " -Context 0, 3 | Select-Object -First 5 | Out-Host }
}

# 1. Figures (optional): redraw from saved results, then copy into the LaTeX source folder.
if ($Figures) {
    Write-Host "=== Figures ===" -ForegroundColor Cyan
    & python (Join-Path $BaiA "make_figures_en.py")
    if ($LASTEXITCODE -ne 0) { throw "make_figures_en.py failed" }
    Get-ChildItem (Join-Path $BaiA "figures_en") -Filter "Fig[2-9]_*.png" |
        Where-Object { $_.Name -notlike "*ngoithia*" } |
        Copy-Item -Destination (Join-Path $Src "figures") -Force
}

# 2. Manuscript PDF.
Write-Host "=== Manuscript ===" -ForegroundColor Cyan
$build = Join-Path $BaiA "build"
$out = Join-Path $BaiA "Mai_et_al_Manuscript.pdf"
if (Test-Path $out) { New-Item -ItemType Directory -Force $build | Out-Null; Copy-Item $out (Join-Path $build "previous.pdf") -Force }
$pages = Build-Latex $Src $build "main"
Copy-Item (Join-Path $build "main.pdf") $out -Force
Write-Host "    $out ($pages pages; ASCE limit for a Technical Paper: 30)"
if ([int]$pages -gt 30) { Write-Host "WARNING: more than 30 pages" -ForegroundColor Yellow }

# 3. Check that every figure in main.tex has a matching submission file, then rebuild the zips.
$texFigs = Select-String -Path (Join-Path $Src "main.tex") -Pattern "\\includegraphics" | Measure-Object | Select-Object -ExpandProperty Count
$subFigs = Get-ChildItem (Join-Path $BaiA "submission_figures") -Filter "Fig*.pdf" | Measure-Object | Select-Object -ExpandProperty Count
if ($texFigs -ne $subFigs) { Write-Host "WARNING: main.tex has $texFigs figures but submission_figures has $subFigs files" -ForegroundColor Yellow }

Write-Host "=== Zips ===" -ForegroundColor Cyan
# Python zipfile writes forward-slash paths (Compress-Archive in PowerShell 5.1 writes backslashes).
$py = @'
import sys, zipfile
from pathlib import Path
baia = Path(sys.argv[1])
src = baia / "overleaf"
with zipfile.ZipFile(baia / "overleaf_JHE.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["main.tex", "references.bib", "ascelike-new.cls", "ascelike-new.bst", "README_Overleaf.txt"]:
        z.write(src / f, f)
    for f in sorted((src / "figures").iterdir()):
        z.write(f, "figures/" + f.name)
figs = sorted((baia / "submission_figures").glob("Fig*.pdf"), key=lambda p: int(p.stem[3:]))
with zipfile.ZipFile(baia / "submission_figures_JHE.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in figs:
        z.write(f, f.name)
print("    overleaf_JHE.zip and submission_figures_JHE.zip:", ", ".join(f.name for f in figs))
'@
$py | python -I - $BaiA
if ($LASTEXITCODE -ne 0) { throw "zip step failed" }

# 4. Supplemental Materials (optional).
if ($Supplement) {
    Write-Host "=== Supplemental Materials ===" -ForegroundColor Cyan
    $sp = Build-Latex (Join-Path $BaiA "overleaf_supp") (Join-Path $BaiA "build_supp") "supplement"
    Copy-Item (Join-Path $BaiA "build_supp\supplement.pdf") (Join-Path $BaiA "overleaf_supplement.pdf") -Force
    Write-Host "    BaiA\overleaf_supplement.pdf ($sp pages)"
}

Write-Host "Done." -ForegroundColor Green
