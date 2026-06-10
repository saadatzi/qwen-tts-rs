function Resolve-BatchPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RepoRoot,
        [Parameter(Mandatory = $true)]
        [string]$PathValue,
        [Parameter(Mandatory = $true)]
        [string]$Label,
        [switch]$MustExist
    )

    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        return $null
    }

    if (Test-Path $PathValue) {
        $resolved = (Resolve-Path $PathValue).ProviderPath
    } elseif ([System.IO.Path]::IsPathRooted($PathValue)) {
        $resolved = $PathValue
    } else {
        $resolved = Join-Path $RepoRoot $PathValue
    }

    if ($MustExist -and -not (Test-Path $resolved)) {
        throw "$Label not found: $PathValue"
    }

    if ($MustExist) {
        return (Resolve-Path $resolved).ProviderPath
    }

    return $resolved
}

function Initialize-BatchRun {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ScriptPath,
        [Parameter(Mandatory = $true)]
        [string]$InputFile,
        [string]$OutSuffix = ''
    )

    $scriptDir = Split-Path -Parent $ScriptPath
    $repoRoot = Split-Path -Parent $scriptDir
    Set-Location $repoRoot

    $inputPath = Resolve-BatchPath -RepoRoot $repoRoot -PathValue $InputFile -Label 'Input file' -MustExist
    $binary = Resolve-BatchPath -RepoRoot $repoRoot -PathValue 'target\release\generate_audio.exe' -Label 'Binary' -MustExist

    $baseName = [System.IO.Path]::GetFileNameWithoutExtension($inputPath)
    if ([string]::IsNullOrEmpty($OutSuffix)) {
        $outFolderName = $baseName
    } else {
        $outFolderName = "$baseName ($OutSuffix)"
    }

    $outDir = Join-Path $repoRoot (Join-Path 'outputs' $outFolderName)
    if (Test-Path $outDir) {
        Remove-Item -Recurse -Force $outDir
    }
    New-Item -ItemType Directory -Path $outDir | Out-Null

    [pscustomobject]@{
        RepoRoot = $repoRoot
        InputPath = $inputPath
        Binary = $binary
        BaseName = $baseName
        OutDir = $outDir
        FileListPath = (Join-Path $outDir 'ffmpeg_list.txt')
    }
}

function Get-ParagraphBlocks {
    param(
        [Parameter(Mandatory = $true)]
        [string]$InputPath
    )

    $rawText = Get-Content $InputPath -Raw
    $cleanText = $rawText -replace '(?m)^#.*$', ''

    $paragraphs = $cleanText -split '(?:\r?\n\s*){2,}' |
        ForEach-Object { ($_ -replace '\r?\n', ' ').Trim() } |
        Where-Object { $_.Length -gt 0 }

    if ($paragraphs.Count -gt 1) {
        return $paragraphs
    }

    return $cleanText -split '\r?\n' |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_.Length -gt 0 }
}

function Get-Sentences {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Text
    )

    $normalized = ($Text -replace '\s+', ' ').Trim()
    if (-not $normalized) {
        return @()
    }

    $sentences = [regex]::Split($normalized, '(?<=[.!?])\s+') |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_.Length -gt 0 }

    if ($sentences.Count -eq 0) {
        return @($normalized)
    }

    return $sentences
}

function Get-EstimatedFrames {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Text
    )

    $normalized = ($Text -replace '\s+', ' ').Trim()
    if (-not $normalized) {
        return 0
    }

    $wordCount = ([regex]::Matches($normalized, '\S+')).Count
    $compactLength = ($normalized -replace '\s+', '').Length

    $framesFromWords = [math]::Ceiling($wordCount * 8.0)
    $framesFromChars = [math]::Ceiling($compactLength * 1.0)

    return [int][math]::Max($framesFromWords, $framesFromChars)
}

function Split-LongTextByWords {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Text,
        [Parameter(Mandatory = $true)]
        [int]$MaxFrames
    )

    $normalized = ($Text -replace '\s+', ' ').Trim()
    if (-not $normalized) {
        return @()
    }

    $words = [regex]::Split($normalized, '\s+') |
        Where-Object { $_.Length -gt 0 }

    $chunks = New-Object System.Collections.Generic.List[string]
    $current = ''

    foreach ($word in $words) {
        $candidate = if ($current) { "$current $word" } else { $word }
        if ($current -and (Get-EstimatedFrames -Text $candidate) -gt $MaxFrames) {
            $chunks.Add($current)
            $current = $word
        } else {
            $current = $candidate
        }
    }

    if ($current) {
        $chunks.Add($current)
    }

    return $chunks.ToArray()
}

function Split-LongTextByFrameBudget {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Text,
        [Parameter(Mandatory = $true)]
        [int]$MaxFrames
    )

    $normalized = ($Text -replace '\s+', ' ').Trim()
    if (-not $normalized) {
        return @()
    }

    if ((Get-EstimatedFrames -Text $normalized) -le $MaxFrames) {
        return @($normalized)
    }

    $clauses = [regex]::Split($normalized, '(?<=[,;:])\s+|(?<=—)\s+|(?<=--)\s+') |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_.Length -gt 0 }

    if ($clauses.Count -gt 1) {
        $chunks = New-Object System.Collections.Generic.List[string]
        $current = ''

        foreach ($clause in $clauses) {
            if ((Get-EstimatedFrames -Text $clause) -gt $MaxFrames) {
                if ($current) {
                    $chunks.Add($current)
                    $current = ''
                }
                foreach ($piece in (Split-LongTextByWords -Text $clause -MaxFrames $MaxFrames)) {
                    $chunks.Add($piece)
                }
                continue
            }

            $candidate = if ($current) { "$current $clause" } else { $clause }
            if ($current -and (Get-EstimatedFrames -Text $candidate) -gt $MaxFrames) {
                $chunks.Add($current)
                $current = $clause
            } else {
                $current = $candidate
            }
        }

        if ($current) {
            $chunks.Add($current)
        }

        return $chunks.ToArray()
    }

    return Split-LongTextByWords -Text $normalized -MaxFrames $MaxFrames
}

function Merge-HeadingLikeChunks {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Chunks,
        [Parameter(Mandatory = $true)]
        [int]$MaxFrames
    )

    $merged = New-Object System.Collections.Generic.List[string]
    $index = 0

    while ($index -lt $Chunks.Count) {
        $current = ($Chunks[$index] -replace '\s+', ' ').Trim()
        if (-not $current) {
            $index++
            continue
        }

        if ($current -match '^(?i:[IVXLCDM]+)$') {
            $index++
            continue
        }

        if ($index -lt ($Chunks.Count - 1)) {
            $wordCount = ([regex]::Matches($current, '\S+')).Count
            $endsLikeSentence = $current -match '[.!?]["'')\]]?$'
            $looksLikeHeading = ($wordCount -le 6) -or (-not $endsLikeSentence)

            if ($looksLikeHeading) {
                $candidate = "$current $($Chunks[$index + 1])"
                if ((Get-EstimatedFrames -Text $candidate) -le $MaxFrames) {
                    $merged.Add(($candidate -replace '\s+', ' ').Trim())
                    $index += 2
                    continue
                }
            }
        }

        $merged.Add($current)
        $index++
    }

    return $merged.ToArray()
}

function Get-BatchTextChunks {
    param(
        [Parameter(Mandatory = $true)]
        [string]$InputPath,
        [int]$MaxFrames = 600,
        [int]$MaxSentencesPerChunk = 3
    )

    $paragraphs = @(Get-ParagraphBlocks -InputPath $InputPath)
    $chunks = New-Object System.Collections.Generic.List[string]

    foreach ($paragraph in $paragraphs) {
        $sentences = @(Get-Sentences -Text $paragraph)
        if ($sentences.Count -eq 0) {
            continue
        }

        $index = 0
        while ($index -lt $sentences.Count) {
            $currentSentence = $sentences[$index]

            if ((Get-EstimatedFrames -Text $currentSentence) -gt $MaxFrames) {
                foreach ($piece in (Split-LongTextByFrameBudget -Text $currentSentence -MaxFrames $MaxFrames)) {
                    $chunks.Add($piece)
                }
                $index++
                continue
            }

            $chunk = $currentSentence
            $sentenceCount = 1
            $nextIndex = $index + 1

            while ($nextIndex -lt $sentences.Count -and $sentenceCount -lt $MaxSentencesPerChunk) {
                $nextSentence = $sentences[$nextIndex]
                if ((Get-EstimatedFrames -Text $nextSentence) -gt $MaxFrames) {
                    break
                }

                $candidate = "$chunk $nextSentence"
                if ((Get-EstimatedFrames -Text $candidate) -le $MaxFrames) {
                    $chunk = $candidate
                    $sentenceCount++
                    $nextIndex++
                } else {
                    break
                }
            }

            $chunks.Add(($chunk -replace '\s+', ' ').Trim())
            $index = $nextIndex
        }
    }

    return Merge-HeadingLikeChunks -Chunks $chunks.ToArray() -MaxFrames $MaxFrames
}

function Sanitize-TtsText {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Text
    )

    return (($Text -replace '"', "'") -replace '“|”', "'").Trim()
}

function Add-ConcatEntry {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FileListPath,
        [Parameter(Mandatory = $true)]
        [string]$AudioPath
    )

    $fileName = [System.IO.Path]::GetFileName($AudioPath)
    Add-Content -Path $FileListPath -Value "file '$fileName'" -Encoding ascii
}

function Complete-BatchRun {
    param(
        [Parameter(Mandatory = $true)]
        [string]$OutDir,
        [Parameter(Mandatory = $true)]
        [string]$FileListPath,
        [Parameter(Mandatory = $true)]
        [string]$BaseName,
        [Parameter(Mandatory = $true)]
        [int]$PartCount
    )

    if ($PartCount -eq 0) {
        Write-Warning 'No parts produced. Exiting.'
        exit 1
    }

    $finalOutput = Join-Path $OutDir ("$BaseName.wav")
    Write-Host "Concatenating $PartCount parts into: $finalOutput"

    $ffmpegArgs = @('-y', '-f', 'concat', '-safe', '0', '-i', $FileListPath, '-c', 'copy', $finalOutput)
    & 'ffmpeg' @ffmpegArgs

    if ($LASTEXITCODE -ne 0) {
        Write-Error "ffmpeg failed to concatenate parts (exit $LASTEXITCODE)"
        exit 1
    }

    Write-Host "Batch generation complete. Final audio: $finalOutput"
}
