$ErrorActionPreference='Stop'
$source=(Get-Item -LiteralPath '..\开题报告（ImageNet-1K预训练模型版）.docx').FullName
$pdf=Join-Path (Get-Location).Path 'proof.pdf'
$word=New-Object -ComObject Word.Application
try {
$word.Visible=$false; $word.DisplayAlerts=0;$word.AutomationSecurity=3
$doc=$word.Documents.Open($source,$false,$true,$false)
try {$doc.Repaginate(); $doc.ExportAsFixedFormat($pdf,17); 'Word pages: '+$doc.ComputeStatistics(2)}finally{$doc.Close(0)}
}finally{$word.Quit()}
