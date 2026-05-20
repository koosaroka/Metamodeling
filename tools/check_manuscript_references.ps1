param(
    [string]$Path = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Path)) {
    $match = Get-ChildItem -Path . -Recurse -File -Filter "full_paper_draft_v3.md" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $match) {
        Write-Error "Manuscript not found by filename: full_paper_draft_v3.md"
    }
    $Path = $match.FullName
}

if (-not (Test-Path -LiteralPath $Path)) {
    Write-Error "Manuscript not found: $Path"
}

$text = Get-Content -Raw -Encoding UTF8 -LiteralPath $Path
$firstRef = [regex]::Match($text, '(?m)^\[1\]\s')
if (-not $firstRef.Success) {
    Write-Error "Reference list start not found: [1]"
}

$body = $text.Substring(0, $firstRef.Index)
$refs = $text.Substring($firstRef.Index)
$errors = New-Object System.Collections.Generic.List[string]
$warnings = New-Object System.Collections.Generic.List[string]

$firstAppearance = New-Object System.Collections.Generic.List[int]
foreach ($m in [regex]::Matches($body, '\[(\d+)\]')) {
    $n = [int]$m.Groups[1].Value
    if (-not $firstAppearance.Contains($n)) {
        $firstAppearance.Add($n)
    }
}

$refNums = New-Object System.Collections.Generic.List[int]
foreach ($m in [regex]::Matches($refs, '(?m)^\[(\d+)\]')) {
    $refNums.Add([int]$m.Groups[1].Value)
}

if ($refNums.Count -eq 0) {
    $errors.Add("No numbered references found.")
}

$expected = @(1..$refNums.Count)
$firstText = ($firstAppearance -join ',')
$expectedText = ($expected -join ',')
$refText = ($refNums -join ',')

if ($firstText -ne $expectedText) {
    $errors.Add("Body citation first-appearance order is not sequential. Found: $firstText Expected: $expectedText")
}

if ($refText -ne $expectedText) {
    $errors.Add("Reference list numbering is not sequential. Found: $refText Expected: $expectedText")
}

$badUrls = New-Object System.Collections.Generic.List[string]
foreach ($m in [regex]::Matches($refs, '(?m)^(\[\d+\].*?https?://\S+)')) {
    $line = $m.Groups[1].Value.Trim()
    if ($line -notmatch 'https://doi\.org/') {
        $badUrls.Add($line)
    }
}

if ($badUrls.Count -gt 0) {
    $warnings.Add("Non-DOI URL(s) found in references. Confirm these are website/manual references under the submission rules:")
    foreach ($line in $badUrls) {
        $warnings.Add("  $line")
    }
}

$reasons = Get-ChildItem -Path . -Recurse -File -Filter "reference_reasons.md" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -ne $reasons) {
    $reasonText = Get-Content -Raw -Encoding UTF8 -LiteralPath $reasons.FullName
    $reasonNums = New-Object System.Collections.Generic.List[int]
    foreach ($m in [regex]::Matches($reasonText, '(?m)^## \[(\d+)\]')) {
        $reasonNums.Add([int]$m.Groups[1].Value)
    }
    $reasonTextNums = ($reasonNums -join ',')
    if ($reasonTextNums -ne $expectedText) {
        $errors.Add("reference_reasons.md section numbering is not sequential or does not match manuscript references. Found: $reasonTextNums Expected: $expectedText")
    }

    $reasonSourcePaths = New-Object System.Collections.Generic.HashSet[string]
    foreach ($m in [regex]::Matches($reasonText, '`(참고논문/\[\d+\][^`]+)`')) {
        [void]$reasonSourcePaths.Add($m.Groups[1].Value)
    }
    foreach ($sourcePath in $reasonSourcePaths) {
        if (-not (Test-Path -LiteralPath $sourcePath)) {
            $errors.Add("reference_reasons.md points to missing source file: $sourcePath")
        }
    }
} else {
    $warnings.Add("reference_reasons.md not found; skipped reference reason consistency check.")
}

if ($warnings.Count -gt 0) {
    foreach ($warning in $warnings) {
        Write-Warning $warning
    }
}

if ($errors.Count -gt 0) {
    foreach ($err in $errors) {
        Write-Error $err
    }
    exit 1
}

Write-Output "OK: body citation order, reference numbering, DOI URL policy, and reference_reasons checks passed."
