# Balaur - trains Lyra's relaxed-narration LoRA on this PC's graphics card (balaur/README.md).
# Run in PowerShell as administrator, from anywhere:
#   powershell -ExecutionPolicy Bypass -File setup-training.ps1 -Stage trial
#   ... -Stage full                          (hours; safe to stop and run again - it resumes)
#   ... -Stage judge                         (renders test passages per checkpoint, writes judge\report.md)
#   ... -Stage merge -Checkpoint 2500 -Name lyra-relaxed
# Round 2 (dialogue, split quotes, Expresso conversations; continues from round 1's step 4000):
#   ... -Stage round2                        (downloads Expresso once, ~36 GB streamed, nothing of it kept but
#                                             the speech; then about 3.5 h of training; safe to run again)
#   ... -Stage judge2                        (judge2\report.md, round 1 as the base)
#   ... -Stage merge2 -Checkpoint 1500 -Name lyra-dialogue
#   ... -Stage blend2 -Blend 1000,1500       (halfway between two checkpoints, then judged next to them)
#   ... -Stage blend2 -Blend 1000,1500 -Share 25   (a quarter step 1000, three quarters step 1500)
#   ... -Stage blend2 -Blend 1250,blend-1000-1500-10 -Share 15   (a blend blended again: blend-1250-b1000-1500-10-15)
#   ... -Stage merge2 -Blend 1000,1500 [-Share 25] -Name lyra-dialogue   (merges that blend)
#   ... -Stage guide2 -Checkpoint 1500       (guidance test: 1500 again at guidance 1.0 and 1.25, and another draw)
#   ... -Stage guide2 -Blend blend-1000-1500-10   (the same for a blend)
#   ... -Stage guide2 -Checkpoint 1500 -Guidance 1.35,1.4   (other guidances)
# Round 3 (book dialogue with moderate pitch + calm narration; continues from round 2's step 1500, judged at 1.4):
#   ... -Stage round3                        (measures each line's pitch once, ~30-45 min; then ~30 min training)
#   ... -Stage judge3                        (judge3\report.md, step 1500 at guidance 1.4 as the base)
#   ... -Stage blend3 / guide3 / merge3      (as blend2 / guide2 / merge2, on round 3's checkpoints)
# Character voices (Lyra reads one scene five ways; E:\Balaur\lyra-training\voices-test):
#   ... -Stage voices                        (the merged lyra-r3; -Name for another merged model)
#   ... -Stage voicebank                     (15 men and 15 women for characters: voicebank\samples, voicebank.json)
#   ... -Stage voices -Cast matthew=m04,anne=f12,marilla=f07   (the scene with those bank voices: 5-cast-readers)
# Fantasy reading for the next round (LibriVox, public domain - a model trained on it may be sold):
#   ... -Stage fantasy                       (downloads only the chosen lines, ~30 h of speech, into fantasy\;
#                                             no training, the graphics card is left alone)
# StyleTTS 2 on the sellable data only (round 1, round 2's book dialogue, fantasy - no Expresso), styletts\ folder:
#   ... -Stage styletts-test                 (its LibriTTS model reads the listening texts into qwen-test, no training)
#   ... -Stage styletts-trial                (fetches the fantasy lines if needed, builds the lists, 30 steps on the
#                                             longest lines: prints the card's memory peak - run this first)
#   ... -Stage styletts                      (the main training, without the polishing stage; run again to resume)
#   ... -Stage styletts-polish-trial         (prepares the polish data from the newest checkpoint, 20 steps, peak)
#   ... -Stage styletts-polish               (the polishing sweep; run again to resume)
#   ... -Stage styletts-test -Name trained   (or polished, epoch-1, polish-2000: that model reads the texts)
#   ... -Stage styletts-long-trial           (experiment: fewer, longer lines, a longer crop, its own run-long folder;
#   ... -Stage styletts-long                  previews as long-step-NNNNN; then -Stage styletts-test -Name long)
# Qwen3-TTS listening test (E:\Balaur\lyra-training\qwen-test): Lyra (lyra-r3) and Qwen3-TTS 1.7B read the same texts:
#   ... -Stage qwen                          (first run downloads Qwen's models, ~9 GB, and builds its own image)
# Narrator candidates (E:\Balaur\lyra-training\narrators): voices designed from a description, no real person:
#   ... -Stage previews-setup                (rclone on E:, a Google sign-in once, then uploads the qwen-test preview
#                                             clips to Drive, "Balaur training previews", every 2 minutes while its
#                                             window is open - beside a running training; StyleTTS stages started
#                                             after the sign-in upload by themselves)
#   ... -Stage narrator -Cpu                 (only each candidate's ten-second clip, on the processor: fine while a
#                                             training runs; the clips go to Drive with the previews)
#   ... -Stage narrator                      (eight sultry women, each with a clip and two readings; then
#                                             -Stage styletts-test reads with each of them as 6-styletts-*)
# Everything goes to E:\Balaur\lyra-training. OmniVoice (Lyra's reading) is stopped while this runs and started again after.

# No positional parameters: a stray word (the 1500 of -Blend 1000 1500) must not become -Dir
[CmdletBinding(PositionalBinding = $false)]
param(
  [ValidateSet('trial', 'full', 'judge', 'merge', 'round2', 'judge2', 'blend2', 'guide2', 'merge2', 'round3', 'judge3', 'blend3', 'guide3', 'merge3', 'voices', 'voicebank', 'qwen', 'narrator', 'fantasy', 'styletts-test', 'styletts-trial', 'styletts', 'styletts-polish-trial', 'styletts-polish', 'styletts-long-trial', 'styletts-long', 'previews-setup', 'qwen-server', 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-pick', 'velvet-cast', 'velvet-cast-pick', 'velvet-say', 'velvet-data', 'velvet-train-trial', 'velvet-train', 'velvet-train-pick')][string]$Stage = 'trial',
  [string]$Dir = 'E:\Balaur\lyra-training',          # never C: - the user keeps C: free
  [string]$Voices = 'E:\Balaur\omnivoice\data\voices', # Lyra's saved voice clip, read-only
  [int]$Checkpoint = 0,
  # two round-2 steps, e.g. -Blend 1000,1500 (a string: "powershell -File" hands 1000,1500 over as one word)
  # (Windows PowerShell may also hand it over as 1000 1500: the second number then lands in $Rest)
  [ValidatePattern('^[\w, -]*$')][string]$Blend = '',
  [ValidateRange(1, 99)][int]$Share = 50,
  [ValidatePattern('^\d(\.\d+)?(,\d(\.\d+)?)*$')][string]$Guidance = '1.0,1.25',  # the guidance test's guidances           # the first checkpoint's share of a blend in %
  [ValidatePattern('^[a-z0-9-]{1,40}$')][string]$Name = 'lyra-relaxed',
  # -Stage velvet-compare -Samples f22-4,m21-3: the page also read from each of these takes as her sample
  # (an array: PowerShell hands a bare f22-4,m21-3 over as a list, not as one word)
  [ValidatePattern('^[a-z0-9, -]*$')][string[]]$Samples = @(),
  # -Stage voices: voice bank ids per character, e.g. -Cast matthew=m04,anne=f12,marilla=f07
  [ValidatePattern('^[a-z0-9=, ]*$')][string]$Cast = '',
  [string]$Branch = 'main',
  # -Stage narrator -Cpu: only each candidate's clip, on the processor, beside a running training (no card needed)
  [switch]$Cpu,
  # -Stage velvet-compare -DesignsOnly: only the candidate voices' clips (velvet-compare\samples\designs), minutes
  [switch]$DesignsOnly,
  # -Stage velvet-pick -Dehum: her low undertone turned down in her sample, which the reader copies (with
  # velvet-compare -Samples: the page read that way)
  [switch]$Dehum,
  # -Stage velvet-pick / velvet-compare -Samples: her sample at this speed first (0.95 = 5% slower; she reads at its pace)
  [ValidateRange(0.8, 1.2)][double]$Tempo = 1.0,
  [switch]$Own,   # velvet-cast-pick: the character's own designed voice, not velvet doing it
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest = @()
)
$ErrorActionPreference = 'Stop'
$Image = 'balaur-lyra-training'
$Zip = "https://codeload.github.com/Foolish-Phoenix/omni-voice-natural/zip/refs/heads/$Branch"
# 8 GB card; Windows and a browser may hold 0.5-1.2 GB of it when it also drives the monitor.
# Training needs about 6.5 GB; the voice stages only read with the model (about 3 GB).
$StyleStages = 'styletts-test', 'styletts-trial', 'styletts', 'styletts-polish-trial', 'styletts-polish', 'styletts-long-trial', 'styletts-long'
$NeedMiB = if ($Stage -in 'qwen', 'narrator', 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-cast', 'velvet-say', 'velvet-data') { 5000 } elseif ($Stage -in 'velvet-train-trial', 'velvet-train') { 6500 } elseif ($Stage -in 'voices', 'voicebank') { 4000 } elseif ($Stage -eq 'styletts-test') { 3000 } elseif ($Stage -in $StyleStages) { 6000 } else { 6500 }

function Step([string]$Text) { Write-Host "`n== $Text" -ForegroundColor Cyan }
function Stop-With([string]$Text) { Write-Host "`n$Text" -ForegroundColor Yellow; exit 1 }

# Preview clips to Google Drive (rclone, on E: like everything else; it may only see the files it makes itself)
$RcloneZip = 'https://downloads.rclone.org/v1.68.2/rclone-v1.68.2-windows-amd64.zip'
$Tools = Join-Path (Split-Path $Dir -Parent) 'tools'
$Rclone = Join-Path $Tools 'rclone\rclone.exe'
$RcloneConf = Join-Path $Tools 'rclone\rclone.conf'
$Remote = 'balaur-previews:Balaur training previews'
$PreviewFilter = '/[456]-styletts-*/*.wav'
function Send-Previews {
  if (-not ((Test-Path $Rclone) -and (Test-Path $RcloneConf))) { return }
  $ErrorActionPreference = 'Continue'
  & $Rclone copy (Join-Path $Dir 'qwen-test') $Remote --config $RcloneConf --include $PreviewFilter -q
  # the narrator candidates too: their clips and readings, and what each was asked to sound like
  $narrators = Join-Path $Dir 'narrators'
  if (Test-Path $narrators) {
    & $Rclone copy $narrators "$Remote/narrators" --config $RcloneConf --include '/*/*.wav' --include '/*/description.txt' -q
  }
  $velvetSamples = Join-Path $Dir 'velvet-samples'
  if (Test-Path $velvetSamples) {
    & $Rclone copy $velvetSamples "$Remote/velvet-samples" --config $RcloneConf --include '*.wav' --include 'summary.txt' -q
  }
  $trained = Join-Path $Dir 'velvet-train'
  if (Test-Path $trained) {
    & $Rclone copy $trained "$Remote/velvet-train" --config $RcloneConf --include '/*/*.wav' -q
  }
  $say = Join-Path $Dir 'velvet-say'
  if (Test-Path $say) {
    & $Rclone copy $say "$Remote/velvet-say" --config $RcloneConf --include '*.wav' -q
  }
  $cast = Join-Path $Dir 'velvet-cast'
  if (Test-Path $cast) {
    & $Rclone copy $cast "$Remote/velvet-cast" --config $RcloneConf --include '/takes/*.wav' --include '/takes-2/*.wav' --include 'summary.txt' -q
  }
  $compare = Join-Path $Dir 'velvet-compare'
  if (Test-Path $compare) {
    & $Rclone copy $compare "$Remote/velvet-compare" --config $RcloneConf --include '*.wav' --include 'summary.txt' -q
  }
  $clips = Join-Path $Dir 'velvet-clips'
  if (Test-Path $clips) {
    & $Rclone copy $clips "$Remote/velvet-clips" --config $RcloneConf --include '*.wav' --include '*.txt' -q
  }
}

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
  [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Stop-With 'Open PowerShell with "Run as administrator" and run this again.' }
# each a step number or a blend's folder name (blend-1000-1500-10)
[string[]]$pair = @((@($Blend) + $Rest) -join ',' -split '[, ]+' | Where-Object { $_ -match '^(\d+|blend-[0-9b-]+)$' })
if ($Stage -in 'blend2', 'blend3' -and $pair.Count -ne 2) { Stop-With 'Name two checkpoints, e.g. -Blend 1000,1500' }
# the same name train.sh's blend_name gives: a blend going in again is bX, the share added when not 50
$short = @($pair | ForEach-Object { $_ -replace '^blend-', 'b' })
$adapter = if ($pair.Count -ne 2) { "$Checkpoint" } elseif ($Share -eq 50) { "blend-$($short[0])-$($short[1])" } else { "blend-$($short[0])-$($short[1])-$Share" }

if ($Stage -in 'guide2', 'guide3' -and $Checkpoint -le 0 -and $pair.Count -ne 1) { Stop-With 'Name one reading, e.g. -Checkpoint 1500 or -Blend blend-1000-1500-10' }
$guided = if ($pair.Count -eq 1) { $pair[0] } else { "$Checkpoint" }
if ($Stage -eq 'guide3' -and -not $PSBoundParameters.ContainsKey('Guidance')) { $Guidance = '1.25,1.5' }
if ($Stage -in 'voices', 'voicebank', 'qwen' -and -not $PSBoundParameters.ContainsKey('Name')) { $Name = 'lyra-r3' }
if ($Stage -eq 'styletts-test' -and -not $PSBoundParameters.ContainsKey('Name')) { $Name = 'base' }
if ($Stage -in 'merge', 'merge2', 'merge3' -and $Checkpoint -le 0 -and $pair.Count -eq 0) { Stop-With 'Merge needs -Checkpoint <step>, e.g. -Checkpoint 2500 (from judge\report.md).' }

if ($Stage -eq 'previews-setup') {
  $ErrorActionPreference = 'Continue'
  # rclone's temporary files stay on E: too
  $env:TEMP = Join-Path $Tools 'tmp'; $env:TMP = $env:TEMP
  New-Item -ItemType Directory -Force -Path $env:TEMP, (Split-Path $Rclone) | Out-Null
  if (-not (Test-Path $Rclone)) {
    Step 'rclone (uploads to Google Drive), into E:'
    $zip = Join-Path $Tools 'rclone.zip'
    Invoke-WebRequest $RcloneZip -OutFile $zip -UseBasicParsing
    Expand-Archive $zip -DestinationPath (Join-Path $Tools 'unzip') -Force
    Move-Item (Get-ChildItem (Join-Path $Tools 'unzip') -Recurse -Filter rclone.exe | Select-Object -First 1).FullName $Rclone
    Remove-Item -Recurse -Force (Join-Path $Tools 'unzip'), $zip
  }
  # A sign-in stopped halfway leaves a settings file without a token: start that one again
  if ((Test-Path $RcloneConf) -and -not (Select-String -Path $RcloneConf -Pattern '^token = ' -Quiet)) { Remove-Item $RcloneConf }
  if (-not (Test-Path $RcloneConf)) {
    Write-Host 'If no browser opens, copy the http://127.0.0.1:53682/auth link below into a browser on this PC.'
    Step 'Google sign-in: a browser opens - sign in and allow it (it only sees the files it uploads)'
    # Your own Google sign-in app, if rclone's shared one is at its limit: set both in this window first
    [string[]]$own = if ($env:BALAUR_DRIVE_CLIENT_ID -and $env:BALAUR_DRIVE_CLIENT_SECRET) { "client_id=$env:BALAUR_DRIVE_CLIENT_ID", "client_secret=$env:BALAUR_DRIVE_CLIENT_SECRET" } else { @() }
    # Its sign-in messages (and the link) come on stderr; the settings it prints after hold the token: not shown
    & $Rclone config create balaur-previews drive scope=drive.file @own --config $RcloneConf | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $RcloneConf)) { Stop-With 'The Google sign-in did not finish - run this again.' }
  }
  Step 'Uploading the preview clips so far'
  Send-Previews
  if ($LASTEXITCODE -ne 0) { Stop-With 'The upload failed - send Claude the lines above.' }
  Write-Host "`nThe clips are in Google Drive, folder 'Balaur training previews'." -ForegroundColor Green
  # Runs beside a training started before this existed: leave the window open, Ctrl+C stops it (StyleTTS stages
  # started from now on upload by themselves)
  Write-Host 'New clips go up every 2 minutes while this window stays open (Ctrl+C stops it; the training is not touched).'
  while ($true) {
    Start-Sleep -Seconds 120
    Send-Previews
    if ($LASTEXITCODE -eq 0) { Write-Host "$(Get-Date -Format HH:mm) uploaded new clips (if any)" }
  }
}

Step 'Docker'
$ErrorActionPreference = 'Continue'
docker info *> $null
if ($LASTEXITCODE -ne 0) { Stop-With 'Docker is not running - open Docker Desktop, wait for "Engine running", then run this again.' }

Step 'Code (omni-voice-natural)'
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$src = Join-Path $Dir 'src'
$zipFile = Join-Path $Dir 'src.zip'
Invoke-WebRequest $Zip -OutFile $zipFile -UseBasicParsing
if (Test-Path $src) { Remove-Item -Recurse -Force $src }
Expand-Archive $zipFile -DestinationPath (Join-Path $Dir 'unzip') -Force
Move-Item (Get-ChildItem (Join-Path $Dir 'unzip') | Select-Object -First 1).FullName $src
Remove-Item -Recurse -Force (Join-Path $Dir 'unzip'), $zipFile

# Velvet's base clip: -Stage velvet-clips (velvet-clips\calm) or velvet-lively (velvet-clips\lively) reads candidates,
# then -Stage velvet-pick -Name road-2
# makes that take her sample for the Qwen reader (the old one moves to extra\, where it still steadies her voice)
if ($Stage -eq 'velvet-pick') {
  Step "Velvet's base clip: $Name"
  # the takes live in velvet-clips\calm (the first set) and velvet-clips\lively (the livelier one); older runs left
  # them in velvet-clips itself
  # a designed voice (velvet-compare\samples\designs) is a new woman: her old samples leave extra\ (they would be
  # averaged into her voice) for earlier-<time>\
  $designs = Join-Path $Dir 'velvet-compare\samples\designs'
  $designDirs = @(Get-ChildItem -Directory -Recurse $designs -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName.Substring($Dir.Length + 1) })
  $pick = @('velvet-samples', 'velvet-clips\calm', 'velvet-clips\lively', 'velvet-clips', 'velvet-compare\samples\designs') + $designDirs | ForEach-Object { Join-Path $Dir "$_\$Name" } | Where-Object { Test-Path "$_.wav" } | Select-Object -First 1
  if (-not $pick) { Stop-With "No $Name.wav in $Dir\velvet-samples or velvet-clips (names like orig-lantern-1, road-2 or lively-dare-2)." }
  $velvet = Join-Path (Split-Path $Dir -Parent) 'qwen-server\voices\velvet'
  $extra = Join-Path $velvet 'extra'
  New-Item -ItemType Directory -Force -Path $extra | Out-Null
  if (Test-Path (Join-Path $velvet 'voice.wav')) { Move-Item -Force (Join-Path $velvet 'voice.wav') (Join-Path $extra ("sample-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.wav')) }
  if ($pick.StartsWith($designs)) {
    $earlier = Join-Path $velvet ('earlier-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    Move-Item $extra $earlier
    New-Item -ItemType Directory -Force -Path $extra | Out-Null
    Write-Host "A new design: her earlier samples moved to $earlier (not mixed into her voice)."
  }
  # -Dehum filters the sample only: the reader copies the filtered voice, and filtering her readings as well cut her
  # twice (the user, 2026-12-27: "the midtones are missing")
  Remove-Item -Force (Join-Path $velvet 'dehum') -ErrorAction SilentlyContinue
  Copy-Item -Force "$pick.wav" (Join-Path $velvet 'voice.wav')
  Copy-Item -Force "$pick.txt" (Join-Path $velvet 'voice.txt')
  # tapered at its ends, no click (the code just fetched, in the reader's image)
  docker run --rm -v "${src}:/src:ro" -v "${velvet}:/v" -w /src balaur-qwen-test python -m balaur.taper /v/voice.wav /v/voice.wav @(if ($Dehum) { '--dehum' }) @(if ($Tempo -ne 1.0) { '--tempo', $Tempo.ToString([Globalization.CultureInfo]::InvariantCulture) })
  if ($LASTEXITCODE -ne 0) { Write-Host 'Tapering the sample failed - it is used as it is (the reader tapers it when it loads it).' -ForegroundColor Yellow }
  if (docker ps -q -f 'name=^balaur-qwen$') { docker restart balaur-qwen | Out-Null; Write-Host 'The Qwen reader restarts with it (about a minute).' }
  Write-Host "`n$Name is velvet's base clip now ($velvet)$(if ($Dehum) { ', her undertone turned down' })." -ForegroundColor Green
  exit 0
}

# -Stage velvet-train-pick -Name epoch-2: that epoch's LoRA reads velvet's narration (the reader restarts with it);
# -Name off takes it out again
if ($Stage -eq 'velvet-train-pick') {
  $lora = Join-Path (Split-Path $Dir -Parent) 'qwen-server\velvet-lora'
  if ($Name -eq 'off') {
    Remove-Item -Recurse -Force $lora -ErrorAction SilentlyContinue
    Write-Host "`nvelvet reads without her LoRA again." -ForegroundColor Green
  } else {
    $epoch = Join-Path $Dir "velvet-train\$Name"
    if (-not (Test-Path (Join-Path $epoch 'adapter.safetensors'))) { Stop-With "No $Name in $Dir\velvet-train (names like epoch-2)." }
    New-Item -ItemType Directory -Force -Path $lora | Out-Null
    Copy-Item -Force (Join-Path $epoch 'adapter.safetensors'), (Join-Path $epoch 'adapter.json') $lora
    Write-Host "`n$Name is velvet's LoRA now ($lora)." -ForegroundColor Green
  }
  if (docker ps -q -f 'name=^balaur-qwen$') { docker restart balaur-qwen | Out-Null; Write-Host 'The Qwen reader restarts with it (about a minute).' }
  exit 0
}

# -Stage velvet-cast-pick -Name m22-1: that take becomes the character's clip in velvet's cast (velvet-cast\clips) and
# the character joins the cast (voicebank.json): velvet doing that voice, or with -Own the designed voice itself.
# A character with no pick is read by velvet as narrator
if ($Stage -eq 'velvet-cast-pick') {
  if ($Name -notmatch '^([mf]\d{2})-(\d+)(-long)?$') { Stop-With "Name a take like m22-1 or m22-1-long (the takes are in $Dir\velvet-cast\takes and takes-2)." }
  $cid = $Matches[1]
  $castDir = Join-Path $Dir 'velvet-cast'
  $take = @('takes-2', 'takes') | ForEach-Object { Join-Path $castDir "$_\$Name" } | Where-Object { Test-Path "$_.wav" } | Select-Object -First 1
  if (-not $take) { Stop-With "No $Name.wav in $castDir\takes or takes-2." }
  $known = (Get-Content -Raw (Join-Path $castDir 'characters.json') | ConvertFrom-Json).characters | Where-Object { $_.id -eq $cid }
  if (-not $known) { Stop-With "No character $cid in $castDir\characters.json - run -Stage velvet-cast first." }
  New-Item -ItemType Directory -Force -Path (Join-Path $castDir 'clips') | Out-Null
  Copy-Item -Force "$take.wav" (Join-Path $castDir "clips\$cid.wav")
  Copy-Item -Force "$take.txt" (Join-Path $castDir "clips\$cid.txt")
  $bankFile = Join-Path $castDir 'voicebank.json'
  $bank = if (Test-Path $bankFile) { Get-Content -Raw $bankFile | ConvertFrom-Json } else { $null }
  $voices = @(if ($bank -and $bank.picked) { $bank.voices | Where-Object { $_.id -ne $cid } })
  $voices += [pscustomobject]@{ id = $cid; gender = $known.gender; describe = $known.describe; notes = $(if ($Own) { 'its own voice' } else { 'velvet doing the voice' }); own = [bool]$Own; take = $Name }
  [pscustomobject]@{ speaker = 'velvet'; picked = $true; voices = $voices } | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 $bankFile
  if (docker ps -q -f 'name=^balaur-qwen$') { docker restart balaur-qwen | Out-Null; Write-Host 'The Qwen reader restarts with it (about a minute).' }
  $how = if ($Own) { 'its own designed voice' } else { 'velvet doing the voice' }
  Write-Host "`n$Name is $cid's voice now ($how). In the cast: $(($voices | ForEach-Object { $_.id }) -join ', ')." -ForegroundColor Green
  exit 0
}

$StyleImage = 'balaur-styletts'
if ($Stage -in $StyleStages) {
  Step 'Building the StyleTTS 2 image (the first build downloads a few GB)'
  docker build -f (Join-Path $src 'balaur\styletts.Dockerfile') -t $StyleImage $src
  if ($LASTEXITCODE -ne 0) { Stop-With 'Building the StyleTTS 2 image failed - send Claude the lines above.' }
} elseif ($Stage -notin 'narrator', 'qwen-server', 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-cast', 'velvet-say', 'velvet-data', 'velvet-train-trial', 'velvet-train') {
  Step 'Building the training image (the first build downloads a few GB)'
  docker build -f (Join-Path $src 'balaur\Dockerfile') -t $Image $src
  if ($LASTEXITCODE -ne 0) { Stop-With 'Building the image failed - send Claude the lines above.' }
}
$QwenImage = 'balaur-qwen-test'
if ($Stage -in 'qwen', 'narrator', 'qwen-server', 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-cast', 'velvet-say', 'velvet-data', 'velvet-train-trial', 'velvet-train') {
  Step 'Building the Qwen3-TTS image (the first build downloads a few GB)'
  docker build -f (Join-Path $src 'balaur\qwen.Dockerfile') -t $QwenImage $src
  if ($LASTEXITCODE -ne 0) { Stop-With 'Building the Qwen image failed - send Claude the lines above.' }
}

# The book reader on Qwen3-TTS (balaur/qwen_server.py): velvet reads the books, in OmniVoice's place on port 4124 (the
# same firewall rule: the Balaur server only). OmniVoice is stopped and stays installed; back to it:
#   docker stop balaur-qwen; docker start balaur-omnivoice   (and BOOK_OMNIVOICE_MODEL back on the server)
if ($Stage -eq 'qwen-server') {
  Step 'Running: the Qwen book reader (velvet)'
  if (docker ps -q -f 'name=^balaur-lyra-run$') { Stop-With 'A training is using the card (balaur-lyra-run) - start the reader once it has finished.' }
  $home_ = Split-Path $Dir -Parent
  $data = Join-Path $home_ 'qwen-server'
  $velvet = Join-Path $data 'voices\velvet'
  if (-not (Test-Path (Join-Path $velvet 'voice.wav'))) {
    $from = @((Join-Path $home_ 'voices\velvet'), (Join-Path $Dir 'narrators\sultry-velvet')) | Where-Object { Test-Path (Join-Path $_ 'voice.wav') } | Select-Object -First 1
    if (-not $from) { Stop-With "No velvet sample found (E:\Balaur\voices\velvet or $Dir\narrators\sultry-velvet) - run -Stage narrator first." }
    New-Item -ItemType Directory -Force -Path $velvet | Out-Null
    Copy-Item (Join-Path $from 'voice.wav'), (Join-Path $from 'voice.txt') $velvet
    Write-Host "Velvet's sample copied from $from"
  }
  # velvet's cast (-Stage velvet-cast): the voices the user chose, and the least flat take for the rest (a bank picked
  # by hand with velvet-cast-pick stays as it is)
  if (Test-Path (Join-Path $Dir 'velvet-cast\characters.json')) {
    docker run --rm -v "${Dir}:/work" $QwenImage python -m balaur.velvet_cast --pick-only --out /work/velvet-cast
    if ($LASTEXITCODE -ne 0) { Stop-With "Choosing velvet's cast failed - send Claude the lines above." }
  }
  $bank = if (Test-Path (Join-Path $Dir 'velvet-cast\voicebank.json')) { Join-Path $Dir 'velvet-cast' } else { Join-Path $Dir 'voicebank' }
  New-Item -ItemType Directory -Force -Path $bank, (Join-Path $Dir 'hf') | Out-Null
  docker stop balaur-omnivoice *> $null
  docker rm -f balaur-qwen *> $null
  docker run -d --name balaur-qwen --restart unless-stopped --gpus all -p 4124:4124 -e QWEN_BATCH -e QWEN_MODE -v "${data}:/data" -v "${bank}:/bank:ro" -v "$(Join-Path $Dir 'hf'):/work/hf" $QwenImage uvicorn balaur.qwen_server:app --host 0.0.0.0 --port 4124 | Out-Null
  if ($LASTEXITCODE -ne 0) { Stop-With 'The Qwen reader did not start - send Claude the lines above.' }
  $ready = $false
  foreach ($i in 1..60) {
    Start-Sleep -Seconds 10
    try { $h = Invoke-RestMethod -Uri 'http://127.0.0.1:4124/health' -TimeoutSec 5 } catch { continue }
    if ($h.status -eq 'ready') { $ready = $true; break }
    if ($h.status -eq 'failed') { break }
  }
  if (-not $ready) { docker logs --tail 30 balaur-qwen; Stop-With 'The Qwen reader did not get ready - send Claude the lines above.' }
  Write-Host "`nVelvet reads on port 4124 (container balaur-qwen, starts with Docker). On the Balaur server's .env:`n  BOOK_OMNIVOICE_MODEL=qwen-velvet`nthen restart the channel. Back to Lyra: docker stop balaur-qwen; docker start balaur-omnivoice." -ForegroundColor Green
  exit 0
}

if ($Stage -eq 'fantasy') {
  Step 'Running: fantasy (download only)'
  docker run --rm --name balaur-lyra-run -v "${Dir}:/work" $Image bash balaur/train.sh fantasy
  if ($LASTEXITCODE -ne 0) { Stop-With 'The download stopped with an error - run it again (finished lines are kept) or send Claude the last 30 lines above.' }
  Write-Host "`nFantasy lines are in $Dir\fantasy (wav\ + train.jsonl/dev.jsonl). Nothing trained yet." -ForegroundColor Green
  exit 0
}

$cpuOnly = $Cpu -and $Stage -eq 'narrator'
if ($cpuOnly) {
  # Beside a running training: the card is not touched, and Lyra's reading is left as it is
  $wasReading = $false
  function Restore-Reading { }
} else {
Step 'Graphics card'
# Lyra's reading and training do not fit on the card together. Remember whether it was running, so it is only
# started again then (the user sometimes stops it on purpose to use Chatterbox).
$readers = @('balaur-omnivoice', 'balaur-qwen' | Where-Object { docker ps -q -f "name=^$_$" })
function Restore-Reading { foreach ($r in $readers) { docker start $r *> $null; Write-Host "The book reader ($r) is running again." } }
docker stop balaur-omnivoice balaur-qwen *> $null
Start-Sleep -Seconds 3
$free = [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)
if ($free -lt $NeedMiB) {
  $running = (docker ps --format '{{.Names}}') -join ', '
  nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader
  Restore-Reading
  Stop-With "Only $free MiB of the graphics card's memory is free - this stage needs about $NeedMiB MiB. Running containers: $running. Stop the one using the card (Chatterbox: docker stop chatterbox-tts-api-uv-gpu) and close games or other GPU programs, then run this again."
}
Write-Host "$free MiB free"
}

# The private test passages (the user's own book) are never in the repo: take them from Downloads once
$private = Join-Path $Dir 'passages-private.txt'
$downloaded = Join-Path $env:USERPROFILE 'Downloads\passages-private.txt'
if (-not (Test-Path $private) -and (Test-Path $downloaded)) { Copy-Item $downloaded $private; Write-Host 'Private passages copied.' }

# A plain string array: a switch block unrolls arrays, and splatting a lone string passed nothing to train.sh
[string[]]$runArgs = if ($Stage -eq 'merge') { $Stage, $Name, "$Checkpoint" } elseif ($Stage -in 'merge2', 'merge3') { $Stage, $Name, $adapter } elseif ($Stage -in 'guide2', 'guide3') { $Stage, $guided, $Guidance } elseif ($Stage -in 'blend2', 'blend3') { $Stage, $pair[0], $pair[1], "$Share" } elseif ($Stage -eq 'voices' -and $Cast) { $Stage, $Name, ($Cast -replace ' ', '') } elseif ($Stage -in 'voices', 'voicebank') { $Stage, $Name } elseif ($Stage -eq 'qwen') { 'qwen-lyra', $Name } elseif ($Stage -eq 'full') { ,'train' } else { ,$Stage }
Step "Running: $($runArgs -join ' ')"
$code = 1
# While a StyleTTS stage runs, new preview clips go up to Drive every 2 minutes (once -Stage previews-setup was run)
$previewJob = $null
if ($Stage -in $StyleStages -and (Test-Path $Rclone) -and (Test-Path $RcloneConf)) {
  $previewJob = Start-Job -ArgumentList $Rclone, $RcloneConf, (Join-Path $Dir 'qwen-test'), $Remote, $PreviewFilter -ScriptBlock {
    param($exe, $conf, $from, $to, $filter)
    while ($true) { & $exe copy $from $to --config $conf --include $filter -q *> $null; Start-Sleep -Seconds 120 }
  }
  Write-Host "Preview clips go up to Google Drive ('Balaur training previews') every 2 minutes."
}
try {
  # --name: Ctrl+C here stops the training container too (docker stop below)
  if ($Stage -in $StyleStages) {
    [string[]]$styleArgs = if ($Stage -eq 'styletts-test') { 'test', $Name } elseif ($Stage -eq 'styletts') { ,'train' } else { ,($Stage -replace '^styletts-', '') }
    # Memory settings set in this PowerShell window ($env:BALAUR_STYLETTS_BATCH = '1' etc.) go into the container
    $memory = 'BALAUR_STYLETTS_BATCH', 'BALAUR_STYLETTS_MAX_LEN', 'BALAUR_STYLETTS_MAX_SECONDS', 'BALAUR_POLISH_BATCH', 'BALAUR_POLISH_CROP', 'BALAUR_STYLETTS_LISTEN_EVERY', 'BALAUR_LONG_MIN_SECONDS', 'BALAUR_LONG_MAX_SECONDS', 'BALAUR_LONG_LINES', 'BALAUR_LONG_MAX_LEN', 'BALAUR_LONG_EPOCHS', 'BALAUR_LONG_LISTEN_EVERY' | ForEach-Object { '-e', $_ }
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g @memory -v "${Dir}:/work" $StyleImage bash balaur/styletts.sh $styleArgs
  } elseif ($cpuOnly) {
    # 4 threads, so the training beside it keeps its share of the processor
    docker run --rm --name balaur-narrator-cpu -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -v "${Dir}:/work" $QwenImage python -m balaur.narrator --out /work/narrators --device cpu --clips-only
  } elseif ($Stage -eq 'velvet-samples') {
    # full-length samples in lantern-2's manner: from her original design sample and from lantern-2 itself
    $lantern = Join-Path (Split-Path $Dir -Parent) 'qwen-server\voices\velvet'
    if (-not (Test-Path (Join-Path $lantern 'voice.wav'))) { Stop-With "No velvet sample in $lantern - run -Stage qwen-server first." }
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${lantern}:/voice:ro" $QwenImage python -m balaur.velvet_samples --original /work/narrators/sultry-velvet --lantern /voice --out /work/velvet-samples
  } elseif ($Stage -eq 'velvet-compare') {
    # a book page the user pastes (never committed), read by the reader's own velvet three ways
    $page = Join-Path $Dir 'compare-page.txt'
    if (-not (Test-Path $page) -or -not ([string](Get-Content $page -Raw)).Trim()) {
      Set-Content -Path $page -Value '' -Encoding UTF8
      Write-Host "No page in $page - reading the built-in page instead (paste a book page there for a real one)." -ForegroundColor Yellow
    }
    $data = Join-Path (Split-Path $Dir -Parent) 'qwen-server'
    # -Samples f22-4,m21-3 (or -Name f22-4): the page is also read from each take as her sample (12-f22-4-sample,
    # 13-m21-3-sample...), found in velvet-cast or velvet-samples with its words (.txt) beside it
    [string[]]$sample = @()
    $takes = @($Samples | ForEach-Object { $_ -split '[, ]+' } | Where-Object { $_ })
    if (-not $takes -and $PSBoundParameters.ContainsKey('Name')) { $takes = @($Name) }
    foreach ($one in $takes) {
      # the design clips sit in a folder per batch under velvet-compare\samples\designs
      $designDirs = @(Get-ChildItem -Directory -Recurse (Join-Path $Dir 'velvet-compare\samples\designs') -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName.Substring($Dir.Length + 1) })
      $take = @('velvet-cast\takes-2', 'velvet-cast\takes', 'velvet-cast\clips', 'velvet-samples', 'velvet-say', 'velvet-compare\samples\designs') + $designDirs | Where-Object { (Test-Path (Join-Path $Dir "$_\$one.wav")) -and (Test-Path (Join-Path $Dir "$_\$one.txt")) } | Select-Object -First 1
      if (-not $take) { Stop-With "No $one.wav with its $one.txt in $Dir\velvet-cast or velvet-samples." }
      $sample += '--sample', ('/work/' + ($take -replace '\\', '/') + "/$one")
    }
    if ($DesignsOnly) { $sample += '--designs-only' }
    if ($Dehum) { $sample += '--dehum' }
    if ($Tempo -ne 1.0) { $sample += '--tempo', $Tempo.ToString([Globalization.CultureInfo]::InvariantCulture) }
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${data}:/data:ro" $QwenImage python -m balaur.velvet_compare --text /work/compare-page.txt --out /work/velvet-compare @sample
  } elseif ($Stage -eq 'velvet-data') {
    $data = Join-Path (Split-Path $Dir -Parent) 'qwen-server'
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${data}:/data:ro" $QwenImage python -m balaur.velvet_data --out /work/velvet-data
  } elseif ($Stage -in 'velvet-train-trial', 'velvet-train') {
    $data = Join-Path (Split-Path $Dir -Parent) 'qwen-server'
    $trial = if ($Stage -eq 'velvet-train-trial') { '--trial' } else { '' }
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${data}:/data:ro" $QwenImage python -m balaur.velvet_train --data /work/velvet-data/train.jsonl --out /work/velvet-train $trial
  } elseif ($Stage -eq 'velvet-say') {
    $data = Join-Path (Split-Path $Dir -Parent) 'qwen-server'
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${data}:/data:ro" $QwenImage python -m balaur.velvet_say --out /work/velvet-say
  } elseif ($Stage -eq 'velvet-cast') {
    $voice = @((Join-Path (Split-Path $Dir -Parent) 'qwen-server\voices\velvet'), (Join-Path $Dir 'narrators\sultry-velvet')) | Where-Object { Test-Path (Join-Path $_ 'voice.wav') } | Select-Object -First 1
    if (-not $voice) { Stop-With 'No velvet sample found - run -Stage narrator first.' }
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${voice}:/voice:ro" $QwenImage python -m balaur.velvet_cast --voice /voice --out /work/velvet-cast
  } elseif ($Stage -in 'velvet-clips', 'velvet-lively') {
    $set = if ($Stage -eq 'velvet-lively') { 'lively' } else { 'calm' }
    $voice = @((Join-Path (Split-Path $Dir -Parent) 'qwen-server\voices\velvet'), (Join-Path $Dir 'narrators\sultry-velvet')) | Where-Object { Test-Path (Join-Path $_ 'voice.wav') } | Select-Object -First 1
    if (-not $voice) { Stop-With 'No velvet sample found - run -Stage narrator first.' }
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${voice}:/voice:ro" $QwenImage python -m balaur.velvet_clip --set $set --voice /voice --out /work/velvet-clips/$set
  } elseif ($Stage -eq 'narrator') {
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" $QwenImage python -m balaur.narrator --out /work/narrators
  } else {
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" -v "${Voices}:/voices:ro" $Image bash balaur/train.sh $runArgs
  }
  $code = $LASTEXITCODE
  if ($Stage -eq 'qwen' -and $code -eq 0) {
    Step 'Running: Qwen3-TTS reads the same texts'
    docker run --rm --name balaur-lyra-run --gpus all --shm-size 8g -v "${Dir}:/work" $QwenImage python -m balaur.qwen_test --out /work/qwen-test
    $code = $LASTEXITCODE
  }
} finally {
  if ($cpuOnly) { docker stop balaur-narrator-cpu *> $null } else { docker stop balaur-lyra-run *> $null }
  Restore-Reading
  if ($previewJob) { Stop-Job $previewJob; Remove-Job $previewJob -Force; Send-Previews }
  if ($Stage -in 'velvet-clips', 'velvet-lively', 'velvet-compare', 'velvet-samples', 'velvet-cast', 'velvet-say', 'velvet-train') { Send-Previews }
}
if ($code -ne 0) { Stop-With 'The run stopped with an error - send Claude the last 30 lines above.' }

switch ($Stage) {
  'trial' { Write-Host "`nTrial done: it fits on the card. Next: -Stage full (several hours; run again to resume if it stops)." -ForegroundColor Green }
  'full'  { Write-Host "`nTraining done. Next: -Stage judge." -ForegroundColor Green }
  'judge' { Write-Host "`nDone. Read $Dir\judge\report.md and listen to the top picks in $Dir\judge." -ForegroundColor Green }
  'merge' { Write-Host "`nMerged into $Dir\merged\$Name. Next: omnivoice-setup.ps1 -Model $Name (Balaur repo)." -ForegroundColor Green }
  'round2' { Write-Host "`nRound 2 trained. Next: -Stage judge2." -ForegroundColor Green }
  'judge2' { Write-Host "`nDone. Read $Dir\judge2\report.md and listen to the top picks in $Dir\judge2." -ForegroundColor Green }
  'blend2' { Write-Host "`nDone. Listen to $Dir\judge2\$adapter and read $Dir\judge2\report.md." -ForegroundColor Green }
  'guide2' { Write-Host "`nDone. Listen to the -g1.0, -g1.25 and -draw2 folders for $guided in $Dir\judge2 and read report.md." -ForegroundColor Green }
  'round3' { Write-Host "`nRound 3 trained. Next: -Stage judge3." -ForegroundColor Green }
  'judge3' { Write-Host "`nDone. Read $Dir\judge3\report.md and listen to the top picks in $Dir\judge3." -ForegroundColor Green }
  'blend3' { Write-Host "`nDone. Listen to $Dir\judge3\$adapter and read $Dir\judge3\report.md." -ForegroundColor Green }
  'guide3' { Write-Host "`nDone. Listen to the guidance folders for $guided in $Dir\judge3 and read report.md." -ForegroundColor Green }
  'merge3' { Write-Host "`nMerged into $Dir\merged\$Name. Next: omnivoice-setup.ps1 -Model $Name (Balaur repo); the books read at guidance 1.5 unless BOOK_OMNIVOICE_GUIDANCE says otherwise." -ForegroundColor Green }
  'voices' { Write-Host "`nDone. Listen to the files in $Dir\voices-test." -ForegroundColor Green }
  'qwen' { Write-Host "`nDone. Listen in $Dir\qwen-test: 0-$Name (Lyra now), 1-qwen-clone, 2-qwen-designed, 3-qwen-designed-clone - the same file names in each; summary.txt has lengths and pace." -ForegroundColor Green }
  'velvet-clips' { Write-Host "`nDone. Listen in $Dir\velvet-clips\calm (also on Drive, 'velvet-clips/calm'); summary.txt has pace, pauses and phrase ends. Then -Stage velvet-pick -Name <the one you like, e.g. road-2>." -ForegroundColor Green }
  'velvet-samples' { Write-Host "`nDone. Listen in $Dir\velvet-samples (also on Drive, 'velvet-samples'): orig-* read from her original design sample (as lantern-2 was), copy-* from lantern-2; summary.txt compares them with lantern-2. Then -Stage velvet-pick -Name <e.g. orig-lantern-1>." -ForegroundColor Green }
  'velvet-compare' { Write-Host "`nDone. Listen to 9-original-sample-finished (copied from her original design sample) beside 8-velvet-now-finished (from lantern-2): the reader as installed now, read and finished like the books (quotes in velvet's voice here; the character voices are in the books); the readings from other samples (10, 11 and -Samples) are in velvet-compare\samples; a file already there is not read again in $Dir\velvet-compare (also on Drive, 'velvet-compare'), and tell Claude which reads best." -ForegroundColor Green }
  'velvet-data' { Write-Host "`nDone. velvet's training lines are in $Dir\velvet-data (train.jsonl). Next: -Stage velvet-train-trial (send Claude the memory peak), then -Stage velvet-train." -ForegroundColor Green }
  'velvet-train-trial' { Write-Host "`nTrial done - send Claude the 'card memory peak' line above. Next: -Stage velvet-train (a few hours)." -ForegroundColor Green }
  'velvet-train' { Write-Host "`nTraining done. Listen to each epoch in $Dir\velvet-train (also on Drive, 'velvet-train'): lantern, hearth and shore read with that epoch. Then -Stage velvet-train-pick -Name epoch-<n> (or -Name off)." -ForegroundColor Green }
  'velvet-say' { Write-Host "`nDone. Listen in $Dir\velvet-say (also on Drive, 'velvet-say'): near-* is 'close to the fire', shut-* is 'close the door', each spelling twice; tell Claude which spelling says each one right." -ForegroundColor Green }
  'velvet-cast' { Write-Host "`nDone. Listen to the *-as-velvet takes in $Dir\velvet-cast\takes (also on Drive, 'velvet-cast'): velvet doing each character (m21 gruff old man, m22 cocky young man, m23 cold noble, m24 big hearty man, f21 bright young woman, f22 stern older woman, f23 gentle woman, f24 sarcastic young woman). New in $Dir\velvet-cast\takes-2: f21-f24 and m21 takes 3-5 (only a hint of the character) and long versions of your picks (m22-1-long, m23-2-long, m24-1-long). Pick each one you like: -Stage velvet-cast-pick -Name m22-1-long (velvet doing it), add -Own for a designed voice itself (m23-2-long -Own); a character with no pick is read by velvet as narrator. Then -Stage qwen-server." -ForegroundColor Green }
  'velvet-lively' { Write-Host "`nDone. Listen to the lively-* and design-* takes in $Dir\velvet-clips\lively (also on Drive, 'velvet-clips/lively'); summary-lively.txt has pitch range (more = livelier) and likeness to her (below about 0.85 she is someone else). Then -Stage velvet-pick -Name <e.g. lively-dare-2>." -ForegroundColor Green }
  'narrator' { Write-Host "`nDone. Listen in $Dir\narrators: each candidate's voice.wav, scene.wav and passage-1.wav. Delete a folder to design that one again. Then -Stage styletts-test reads with each of them (6-styletts-*)." -ForegroundColor Green }
  'styletts-test' { Write-Host "`nDone. Listen to the 4-styletts-* and 5-styletts-* folders in $Dir\qwen-test (summary-styletts-*.txt has pace)." -ForegroundColor Green }
  'styletts-trial' { Write-Host "`nTrial done - send Claude the 'card memory peak' line above. Next: -Stage styletts (many hours; run again to resume)." -ForegroundColor Green }
  'styletts' { Write-Host "`nTraining done. Next: -Stage styletts-test -Name trained, then -Stage styletts-polish-trial." -ForegroundColor Green }
  'styletts-polish-trial' { Write-Host "`nPolish trial done - send Claude the 'card memory peak' line above. Next: -Stage styletts-polish." -ForegroundColor Green }
  'styletts-long-trial' { Write-Host "`nLong-lines trial done - send Claude the 'card memory peak' line and the step time above. Next: -Stage styletts-long." -ForegroundColor Green }
  'styletts-long' { Write-Host "`nLong-lines run done. Next: -Stage styletts-test -Name long, and compare the 6-styletts-long-* folders." -ForegroundColor Green }
  'styletts-polish' { Write-Host "`nPolishing done. Next: -Stage styletts-test -Name polished, and compare with -Name trained." -ForegroundColor Green }
  'voicebank' { Write-Host "`nDone. Listen to $Dir\voicebank\samples; add your own words to each voice's notes in voicebank.json." -ForegroundColor Green }
  'merge2' { Write-Host "`nMerged into $Dir\merged\$Name. Next: omnivoice-setup.ps1 -Model $Name (Balaur repo)." -ForegroundColor Green }
}
