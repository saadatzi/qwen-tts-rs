<#
run_1.7b_base.ps1

Batch generate audio for a 1.7B Base model (voice cloning).
This script:
 - Reads an input text file
 - Splits it into sentence groups of up to 3 sentences
 - Keeps each generated chunk under a 600-frame cap by estimation plus --frames
 - Generates one WAV per chunk using the Base model (requires --ref-audio)
 - Concatenates all parts into a final WAV in the output folder
 - Output folder is created as: outputs\<input-filename-without-ext>
#>

param(
    [string]$InputFile = "tyrann.md",
    [string]$ModelDir = "models\Qwen3-TTS-12Hz-1.7B-Base",
    [string]$RefAudio = "voices\Recording.wav",
    [string]$RefText = "",
    [switch]$XVectorOnly,
    [string]$Device = "auto",
    [int]$Seed = 42,
    [int]$MaxFrames = 600,
    [int]$MaxSentencesPerChunk = 3,
    [string]$OutSuffix = '',
    [switch]$TalkerAuto,
    [int]$MaxParts = 0
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $scriptDir 'batch_common.ps1')

if (-not $RefAudio -or $RefAudio -eq '') {
    Write-Error 'Base models require a reference audio file. Provide -RefAudio <path>'
    exit 1
}

$ctx = Initialize-BatchRun -ScriptPath $MyInvocation.MyCommand.Path -InputFile $InputFile -OutSuffix $OutSuffix
$modelPath = Resolve-BatchPath -RepoRoot $ctx.RepoRoot -PathValue $ModelDir -Label 'Model directory' -MustExist
$refAudioPath = Resolve-BatchPath -RepoRoot $ctx.RepoRoot -PathValue $RefAudio -Label 'Reference audio' -MustExist
$chunks = Get-BatchTextChunks -InputPath $ctx.InputPath -MaxFrames $MaxFrames -MaxSentencesPerChunk $MaxSentencesPerChunk

Write-Host "Prepared $($chunks.Count) text chunks (max $MaxSentencesPerChunk sentences, max $MaxFrames frames)."

# prepare 3s silence and silence path
$silenceName = 'silence_3s.wav'
$silencePath = Join-Path $ctx.OutDir $silenceName

$partIndex = 0
foreach ($chunk in $chunks) {
    $partWav = Join-Path $ctx.OutDir ("part_{0:D4}.wav" -f $partIndex)
    $safeText = Sanitize-TtsText -Text $chunk
    $estimatedFrames = Get-EstimatedFrames -Text $chunk
    $shortText = if ($safeText.Length -gt 80) { $safeText.Substring(0, 80) + '...' } else { $safeText }

    # If this chunk is an Act heading (starts with Act) and this is not the first part, insert silence first
    if ($partIndex -gt 0 -and $safeText -match '^(?i)\s*Act\s+([IVXLCDM]+|\w+)') {
        if (-not (Test-Path $silencePath)) {
            Write-Host "Creating 3s silence file: $silencePath"
            $ffmpegArgs = @('-y','-f','lavfi','-i','anullsrc=r=24000:cl=mono','-t','3','-c:a','pcm_s16le',$silencePath)
            & 'ffmpeg' @ffmpegArgs
            if ($LASTEXITCODE -ne 0) { Write-Error "Failed to create silence file"; exit 1 }
        }
        Add-ConcatEntry -FileListPath $ctx.FileListPath -AudioPath $silencePath
    }

    Write-Host "Generating part $($partIndex + 1)/$($chunks.Count) (~$estimatedFrames est. frames): $shortText"

    $args = @(
        '--model-dir', $modelPath,
        '--text', $safeText,
        '--ref-audio', $refAudioPath,
        '--device', $Device,
        '--seed', $Seed.ToString(),
        '--frames', $MaxFrames.ToString(),
        '--output', $partWav
    )

    if ($RefText -and $RefText -ne '') { $args += @('--ref-text', $RefText) }
    if ($XVectorOnly) { $args += '--x-vector-only' }
    if ($TalkerAuto) { $args += '--talker-auto' }

    & $ctx.Binary @args
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Generation failed for part $partIndex (exit code $LASTEXITCODE)"
        exit 1
    }

    Add-ConcatEntry -FileListPath $ctx.FileListPath -AudioPath $partWav

    $partIndex++
    if ($MaxParts -gt 0 -and $partIndex -ge $MaxParts) { break }
}

Complete-BatchRun -OutDir $ctx.OutDir -FileListPath $ctx.FileListPath -BaseName $ctx.BaseName -PartCount $partIndex
