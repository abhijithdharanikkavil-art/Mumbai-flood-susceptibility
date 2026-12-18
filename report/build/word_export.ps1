param([string]$Docx, [string]$Pdf)
# Opens the .docx in Word, refreshes contents / list of figures / page numbers, saves it and exports a PDF.
$before = @(Get-Process WINWORD -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
$w = $null
try {
    $w = New-Object -ComObject Word.Application
    $w.Visible = $false
    $w.DisplayAlerts = 0
    $d = $w.Documents.Open($Docx)
    for ($i = 0; $i -lt 3; $i++) {
        $d.Repaginate()
        $d.Fields.Update() | Out-Null
        foreach ($t in $d.TablesOfContents) { $t.Update() }
        foreach ($t in $d.TablesOfFigures) { $t.Update() }
    }
    $pages = $d.ComputeStatistics(2)
    $d.Save()
    $d.ExportAsFixedFormat($Pdf, 17)
    $d.Close($false)
    "pages: $pages"
} catch {
    "FAIL: " + $_.Exception.Message
} finally {
    if ($w) { try { $w.Quit() } catch {} }
    Start-Sleep 2
    $after = @(Get-Process WINWORD -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
    $mine = $after | Where-Object { $before -notcontains $_ }
    foreach ($p in $mine) { Stop-Process -Id $p -ErrorAction SilentlyContinue }
}
