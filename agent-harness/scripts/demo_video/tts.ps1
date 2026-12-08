# Synthesize narration with a Windows OneCore voice (WinRT), one WAV per line.
#   powershell -ExecutionPolicy Bypass -File tts.ps1 -In lines.json -OutDir out\audio [-Voice Huihui] [-Rate 1.1]
# lines.json: [{"id": "n01", "text": "..."}]. Writes <id>.wav and prints "<id>\t<seconds>" per line.
param([string]$In, [string]$OutDir, [string]$Voice = "Huihui", [double]$Rate = 1.1)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($op))
    $task.Wait(-1) | Out-Null
    $task.Result
}
[Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.DisplayName -match $Voice } | Select-Object -First 1
if (-not $v) { throw "voice $Voice not found" }
$synth.Voice = $v
$synth.Options.SpeakingRate = $Rate
New-Item -ItemType Directory -Force $OutDir | Out-Null
$lines = Get-Content -Raw -Encoding UTF8 $In | ConvertFrom-Json
foreach ($line in $lines) {
    $stream = Await ($synth.SynthesizeTextToStreamAsync($line.text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $size = [uint32]$stream.Size
    $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
    Await ($reader.LoadAsync($size)) ([uint32]) | Out-Null
    $bytes = New-Object byte[] $size
    $reader.ReadBytes($bytes)
    $path = Join-Path $OutDir ($line.id + ".wav")
    [IO.File]::WriteAllBytes($path, $bytes)
    # WAV: byte rate at offset 28, data size = file size - 44 (PCM header)
    $byteRate = [BitConverter]::ToInt32($bytes, 28)
    $seconds = ($bytes.Length - 44) / $byteRate
    "{0}`t{1:N3}" -f $line.id, $seconds
}
