<#
run_1.7b_voicedesign.ps1

Batch generate audio for a 1.7B VoiceDesign model (text-described voices).
This script:
 - Reads an input text file
 - Splits it into sentence groups of up to 3 sentences
 - Keeps each generated chunk under a 600-frame cap by estimation plus --frames
 - Generates one WAV per chunk using the provided natural-language instruction
 - Concatenates all parts into a final WAV in the output folder
 - Output folder is created as: outputs\<input-filename-without-ext>
#>

param(
    [string]$InputFile = "tyrann.md",
    [string]$ModelDir = "models\Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    [string]$Instruct = "A cheerful young female voice with high pitch and energetic tone",
    [string]$Language = "english",
    [string]$Device = "auto",
    [int]$Seed = 42,
    [int]$MaxFrames = 600,
    [int]$MaxSentencesPerChunk = 3,
    [switch]$TalkerAuto,
    [int]$MaxParts = 0
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $scriptDir 'batch_common.ps1')

$ctx = Initialize-BatchRun -ScriptPath $MyInvocation.MyCommand.Path -InputFile $InputFile
$modelPath = Resolve-BatchPath -RepoRoot $ctx.RepoRoot -PathValue $ModelDir -Label 'Model directory' -MustExist
$safeInstruct = Sanitize-TtsText -Text $Instruct
$chunks = Get-BatchTextChunks -InputPath $ctx.InputPath -MaxFrames $MaxFrames -MaxSentencesPerChunk $MaxSentencesPerChunk

Write-Host "Prepared $($chunks.Count) text chunks (max $MaxSentencesPerChunk sentences, max $MaxFrames frames)."

$partIndex = 0
foreach ($chunk in $chunks) {
    $partWav = Join-Path $ctx.OutDir ("part_{0:D4}.wav" -f $partIndex)
    $safeText = Sanitize-TtsText -Text $chunk
    $estimatedFrames = Get-EstimatedFrames -Text $chunk
    $shortText = if ($safeText.Length -gt 80) { $safeText.Substring(0, 80) + '...' } else { $safeText }

    Write-Host "Generating part $($partIndex + 1)/$($chunks.Count) (~$estimatedFrames est. frames): $shortText"

    $args = @(
        '--model-dir', $modelPath,
        '--text', $safeText,
        '--instruct', $safeInstruct,
        '--language', $Language,
        '--device', $Device,
        '--seed', $Seed.ToString(),
        '--frames', $MaxFrames.ToString(),
        '--output', $partWav
    )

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
