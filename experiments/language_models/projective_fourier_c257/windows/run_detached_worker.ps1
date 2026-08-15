param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9_.-]+$')]
    [string]$RunName,

    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 1000000)]
    [int]$Steps,

    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 1024)]
    [int]$EvalBatches,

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
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$repositoryRoot = [IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot '..\..\..\..')
)
$logRoot = Join-Path $repositoryRoot 'logs'
$outputPath = Join-Path $logRoot ($RunName + '.jsonl')
$checkpointPath = Join-Path $logRoot ($RunName + '.pt')
$statusPath = Join-Path $logRoot ($RunName + '.status.json')
$corpusPath = Join-Path $repositoryRoot 'data\phase_prose_corpus_v2_20260804T235352NYC_23e139d6c69c.txt'
$spansPath = Join-Path $repositoryRoot 'data\phase_prose_spans_v2_20260804T235352NYC_27e4e4c6bc5d.tsv'
$runnerPath = Join-Path $repositoryRoot 'experiments\language_models\projective_fourier_c257\run.py'

function Write-AtomicStatus {
    param([hashtable]$Record)
    $temporary = $statusPath + '.tmp'
    $json = $Record | ConvertTo-Json -Compress
    [IO.File]::WriteAllText(
        $temporary,
        $json + "`n",
        [Text.UTF8Encoding]::new($false)
    )
    Move-Item -LiteralPath $temporary -Destination $statusPath -Force
}

$started = Get-Date
$exitCode = 1
try {
    Set-Location -LiteralPath $repositoryRoot
    $pythonPath = Join-Path $repositoryRoot '.venv\Scripts\python.exe'
    $verifierPath = Join-Path $repositoryRoot 'scripts\verify_patched_torch.py'
    & $pythonPath $verifierPath --installed
    if ($LASTEXITCODE -ne 0) {
        throw "mandatory patched-Torch verification failed with exit code $LASTEXITCODE"
    }
    $arguments = @(
        $runnerPath,
        '--corpus', $corpusPath,
        '--spans', $spansPath,
        '--output', $outputPath,
        '--checkpoint', $checkpointPath,
        '--steps', [string]$Steps,
        '--seed', '1847293651',
        '--logical-batch-size', '41',
        '--sequence-length', '257',
        '--physical-cap', '8',
        '--host-slots', '2',
        '--learning-rate', '0.0003',
        '--weight-decay', '0.1',
        '--radial-l1', '0.0001',
        '--depth-query-l1', '0.00001',
        '--grad-clip', '1.0',
        '--eval-batches', [string]$EvalBatches,
        '--validation-interval', [string]$Steps,
        '--dtype', 'float32'
    )
    if ($TwoBackSkip) {
        $arguments += '--two-back-skip'
    }
    if ($BlockAttnRes) {
        $arguments += @('--block-attn-res', '--attn-res-block-size', '4')
    }
    if ($Eager) {
        $arguments += '--eager'
    }
    if ($UpdateConeDistribution -ne 'none') {
        $arguments += @(
            '--update-cone-distribution', $UpdateConeDistribution,
            '--update-cone-every', [string]$UpdateConeEvery,
            '--update-cone-radial-sigma', [string]$UpdateConeRadialSigma,
            '--update-cone-angular-sigma', [string]$UpdateConeAngularSigma,
            '--update-cone-angular-aperture', [string]$UpdateConeAngularAperture,
            '--update-cone-candidates', [string]$UpdateConeCandidates,
            '--update-cone-eval-batches', [string]$UpdateConeEvalBatches,
            '--update-cone-min-improvement-bpb', [string]$UpdateConeMinimumImprovementBpb,
            '--update-cone-gaussian-clip', [string]$UpdateConeGaussianClip,
            '--update-cone-binomial-trials', [string]$UpdateConeBinomialTrials
        )
    }
    & $pythonPath @arguments
    $exitCode = $LASTEXITCODE
}
catch {
    Write-Error $_
    $exitCode = 1
}
finally {
    Write-AtomicStatus @{
        state = if ($exitCode -eq 0) { 'complete' } else { 'failed' }
        exit_code = $exitCode
        process_id = $PID
        run_name = $RunName
        two_back_skip = [bool]$TwoBackSkip
        block_attn_res = [bool]$BlockAttnRes
        compile_model = -not [bool]$Eager
        update_cone_distribution = $UpdateConeDistribution
        update_cone_interval = $UpdateConeEvery
        started_at = $started.ToString('o')
        finished_at = (Get-Date).ToString('o')
        output_path = $outputPath
        output_exists = Test-Path -LiteralPath $outputPath -PathType Leaf
        checkpoint_path = $checkpointPath
        checkpoint_exists = Test-Path -LiteralPath $checkpointPath -PathType Leaf
    }
}
exit $exitCode
