param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9_.-]+$')]
    [string]$RunName,

    [ValidateRange(1, 1000000)]
    [int]$Steps = 1,

    [ValidateRange(1, 1024)]
    [int]$EvalBatches = 1,

    [switch]$TwoBackSkip,

    [switch]$BlockAttnRes,

    [switch]$Eager
)

$ErrorActionPreference = 'Stop'
if ($TwoBackSkip -and $BlockAttnRes) {
    throw 'Two-back skip and Block AttnRes are distinct experimental arms'
}
$repositoryRoot = [IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '..\..\..\..')
)
$logRoot = Join-Path $repositoryRoot 'logs'
$workerPath = Join-Path $PSScriptRoot 'run_detached_worker.ps1'
$outputPath = Join-Path $logRoot ($RunName + '.jsonl')
$checkpointPath = Join-Path $logRoot ($RunName + '.pt')
$stdoutPath = Join-Path $logRoot ($RunName + '.stdout.log')
$stderrPath = Join-Path $logRoot ($RunName + '.stderr.log')
$statusPath = Join-Path $logRoot ($RunName + '.status.json')
$targets = @($outputPath, $checkpointPath, $stdoutPath, $stderrPath, $statusPath)

New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
foreach ($target in $targets) {
    $resolvedTarget = [IO.Path]::GetFullPath($target)
    if (-not $resolvedTarget.StartsWith($repositoryRoot + [IO.Path]::DirectorySeparatorChar)) {
        throw "Detached run target escapes the repository: $resolvedTarget"
    }
    if (Test-Path -LiteralPath $resolvedTarget) {
        throw "Detached run target already exists: $resolvedTarget"
    }
}

$powershellPath = (Get-Command powershell.exe -ErrorAction Stop).Source
$workerArguments = @(
    '-NoLogo',
    '-NoProfile',
    '-NonInteractive',
    '-ExecutionPolicy', 'Bypass',
    '-File', $workerPath,
    '-RunName', $RunName,
    '-Steps', [string]$Steps,
    '-EvalBatches', [string]$EvalBatches
)
if ($TwoBackSkip) {
    $workerArguments += '-TwoBackSkip'
}
if ($BlockAttnRes) {
    $workerArguments += '-BlockAttnRes'
}
if ($Eager) {
    $workerArguments += '-Eager'
}
$process = Start-Process `
    -FilePath $powershellPath `
    -ArgumentList $workerArguments `
    -WorkingDirectory $repositoryRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath `
    -PassThru

$status = @{
    state = 'running'
    process_id = $process.Id
    run_name = $RunName
    steps = $Steps
    eval_batches = $EvalBatches
    two_back_skip = [bool]$TwoBackSkip
    block_attn_res = [bool]$BlockAttnRes
    compile_model = -not [bool]$Eager
    launched_at = (Get-Date).ToString('o')
    output_path = $outputPath
    checkpoint_path = $checkpointPath
    stdout_path = $stdoutPath
    stderr_path = $stderrPath
}
$temporaryStatus = $statusPath + '.tmp'
$statusJson = $status | ConvertTo-Json -Compress
[IO.File]::WriteAllText(
    $temporaryStatus,
    $statusJson + "`n",
    [Text.UTF8Encoding]::new($false)
)
Move-Item -LiteralPath $temporaryStatus -Destination $statusPath
$statusJson
