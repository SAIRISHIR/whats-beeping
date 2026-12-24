# Makes 8 kHz speech clips with the built-in Windows voices, for the benchmark.
Add-Type -AssemblyName System.Speech
$out = Join-Path $PSScriptRoot 'cache'
New-Item -ItemType Directory -Force $out | Out-Null
$lines = @(
  'Hi, something in my hallway keeps beeping and I cannot work out what it is.',
  'Yes, hold on, I am walking over to it now. Can you hear that?',
  'It started about ten minutes ago. I think it might be the smoke detector.',
  'No, there is no smoke. I am in the kitchen, and the fridge door is closed.',
  'Okay. Okay. One second. Three, four, five, six.',
  'She sells sea shells by the sea shore, and the shells she sells are surely sea shells.',
  'Ooooh, no, no, no. Please, can you just tell me what to do?',
  'The model number is S M six five two, and it says replace by twenty twenty nine.'
)
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(8000, 'Sixteen', 'Mono')
$i = 0
foreach ($voice in 'Microsoft David Desktop', 'Microsoft Zira Desktop') {
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SelectVoice($voice)
  foreach ($line in $lines) {
    $s.Rate = ($i % 5) - 2
    $s.SetOutputToWaveFile((Join-Path $out ("speech_{0:d2}.wav" -f $i)), $fmt)
    $s.Speak($line); $i++
  }
  $s.Dispose()
}
"$i clips written"
