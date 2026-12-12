# Convert docx files to PDF with a separate Word instance (never touches other open Word windows).
param([string[]]$Files)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
    foreach ($f in $Files) {
        $d = $w.Documents.Open($f, $false, $true)
        $d.Fields.Update() | Out-Null
        $pdf = [System.IO.Path]::ChangeExtension($f, ".pdf")
        $d.SaveAs([ref]$pdf, [ref]17)
        $d.Close([ref]0)
        Write-Output "pdf: $pdf"
    }
} finally {
    $w.Quit([ref]0)
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($w) | Out-Null
}
