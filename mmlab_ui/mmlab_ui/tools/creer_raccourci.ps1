# Cree les raccourcis MMLab (Bureau + menu Demarrer) avec la vraie icone.
#   -Mode exe : raccourci vers dist\MMLab\MMLab.exe (apres Construire_exe.bat)
#   -Mode pyw : raccourci vers pythonw.exe + LANCER_MMLab.pyw (aucune construction necessaire)
#   -Mode auto (defaut) : exe s'il existe, sinon pyw
#   -Python "C:\...\python.exe" : impose le Python qui a PySide6 (mode pyw)
param([string]$Mode = "auto", [string]$Python = "")
$ErrorActionPreference = "Continue"   # les erreurs fatales sont levees explicitement avec throw
$root = Split-Path -Parent $PSScriptRoot
$ico = Join-Path $root "assets\mmlab.ico"
$exe = Join-Path $root "dist\MMLab\MMLab.exe"
if ($Mode -eq "auto") { if (Test-Path $exe) { $Mode = "exe" } else { $Mode = "pyw" } }

function Test-PySide([string]$py) {
    try { & $py -c "import PySide6" 2>$null; return ($LASTEXITCODE -eq 0) } catch { return $false }
}

if ($Mode -eq "exe") {
    if (-not (Test-Path $exe)) { throw "MMLab.exe introuvable : lance d'abord Construire_exe.bat" }
    $target = $exe; $arguments = ""; $workdir = Split-Path -Parent $exe
} else {
    $candidates = @()
    if ($Python -ne "") { $candidates += $Python }
    else {
        try { $candidates += @(& where.exe python 2>$null | Where-Object { $_ -notlike "*WindowsApps*" }) } catch { }
        $found = ""
        try { $found = (& py -0p 2>$null) -join "`n" } catch { $found = "" }
        $candidates += @([regex]::Matches($found, '[A-Za-z]:\\[^\r\n"]*?python\.exe') | ForEach-Object { $_.Value })
    }
    $pyw = $null
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c) -and (Test-PySide $c)) {
            $cand = Join-Path (Split-Path -Parent $c) "pythonw.exe"
            if (Test-Path $cand) { $pyw = $cand; break }
        }
    }
    if (-not $pyw) { throw "Aucun Python avec PySide6 trouve. Installe-le (pip install PySide6) ou relance avec : -Python C:\chemin\vers\python.exe" }
    $target = $pyw
    $arguments = '"' + (Join-Path $root "LANCER_MMLab.pyw") + '"'
    $workdir = $root
}

$shell = New-Object -ComObject WScript.Shell
foreach ($dir in @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))) {
    $path = Join-Path $dir "MMLab.lnk"
    $lnk = $shell.CreateShortcut($path)
    $lnk.TargetPath = $target
    $lnk.Arguments = $arguments
    $lnk.WorkingDirectory = $workdir
    $lnk.IconLocation = "$ico,0"
    $lnk.Description = "MMLab - interface des modeles de prediction"
    $lnk.WindowStyle = 1
    $lnk.Save()
    Write-Host "Raccourci cree : $path"
}
Write-Host "Cible : $target $arguments"
