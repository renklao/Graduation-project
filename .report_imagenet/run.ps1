$py='C:\Users\31293\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
& $py -s -X utf8 build.py
if ($LASTEXITCODE -eq 0){.\word.ps1; & $py -s -X utf8 proof.py}
