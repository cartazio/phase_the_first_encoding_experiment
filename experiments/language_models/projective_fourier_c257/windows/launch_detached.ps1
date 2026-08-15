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

    [switch]$Eager,

    [ValidateSet('none', 'clipped_gaussian', 'centered_binomial')]
    [string]$UpdateConeDistribution = 'none',

    [ValidateRange(0, 1000000)]
    [int]$UpdateConeEvery = 0,

    [ValidateRange(0.0, 1000.0)]
    [double]$UpdateConeRadialSigma = 0.1,

    [ValidateRange(0.0, 3.141592653589793)]
    [double]$UpdateConeAngularSigma = 0.05,

    [ValidateRange(0.000000001, 3.141592653589793)]
    [double]$UpdateConeAngularAperture = 0.25,

    [ValidateRange(2, 1024)]
    [int]$UpdateConeCandidates = 2,

    [ValidateRange(1, 1024)]
    [int]$UpdateConeEvalBatches = 1,

    [ValidateRange(0.0, 1000.0)]
    [double]$UpdateConeMinimumImprovementBpb = 0.0,

    [ValidateRange(0.000000001, 1000.0)]
    [double]$UpdateConeGaussianClip = 2.0,

    [ValidateRange(1, 1024)]
    [int]$UpdateConeBinomialTrials = 8
)

$ErrorActionPreference = 'Stop'
if ($TwoBackSkip -and $BlockAttnRes) {
    throw 'Two-back skip and Block AttnRes are distinct experimental arms'
}
if (($UpdateConeDistribution -eq 'none') -ne ($UpdateConeEvery -eq 0)) {
    throw 'Update-cone distribution and interval must be enabled together'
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
if ($UpdateConeDistribution -ne 'none') {
    $workerArguments += @(
        '-UpdateConeDistribution', $UpdateConeDistribution,
        '-UpdateConeEvery', [string]$UpdateConeEvery,
        '-UpdateConeRadialSigma', [string]$UpdateConeRadialSigma,
        '-UpdateConeAngularSigma', [string]$UpdateConeAngularSigma,
        '-UpdateConeAngularAperture', [string]$UpdateConeAngularAperture,
        '-UpdateConeCandidates', [string]$UpdateConeCandidates,
        '-UpdateConeEvalBatches', [string]$UpdateConeEvalBatches,
        '-UpdateConeMinimumImprovementBpb', [string]$UpdateConeMinimumImprovementBpb,
        '-UpdateConeGaussianClip', [string]$UpdateConeGaussianClip,
        '-UpdateConeBinomialTrials', [string]$UpdateConeBinomialTrials
    )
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
    update_cone_distribution = $UpdateConeDistribution
    update_cone_interval = $UpdateConeEvery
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
