param([Parameter(Mandatory)][string]$Python, [Parameter(Mandatory)][string]$Evidence)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$e = (Resolve-Path -LiteralPath $Evidence).Path
$k = (Get-Command kubectl).Source
$ns = 'ml-registry-student01'
function K {
    & $k --context minikube -n $ns @args
    if ($LASTEXITCODE) { throw 'kubectl command failed' }
}
function Py([string]$Log,[string[]]$Arguments) {
    & $Python @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $e $Log)
    if ($LASTEXITCODE) { throw "$Log failed" }
}
function Sample([string]$Step,[int]$Expected) {
    K rollout status deployment/inference-api --timeout=180s
    $podList = K get pods -l app=inference-api -o json | ConvertFrom-Json
    $pod = $podList.items | Where-Object { -not $_.metadata.deletionTimestamp -and
        ($_.status.conditions | Where-Object { $_.type -eq 'Ready' -and $_.status -eq 'True' })
    } | Select-Object -First 1
    if (-not $pod) { throw 'Ready inference pod not found' }
    $job = Start-Job -ArgumentList $k,$env:KUBECONFIG,$ns,$pod.metadata.name -ScriptBlock {
        param($exe,$config,$namespace,$podName)
        $env:KUBECONFIG = $config
        & $exe --context minikube -n $namespace port-forward --address 127.0.0.1 "pod/$podName" 18087:8000
    }
    try {
        for ($i=0; $i -lt 30; $i++) {
            $line = Receive-Job $job
            if ($line -match 'Forwarding from 127.0.0.1') { break }
            if ($job.State -ne 'Running') { throw 'Port forward stopped' }
            Start-Sleep -Seconds 1
        }
        if ($i -ge 30) { throw 'Port forward not ready' }
        $raw = curl.exe --fail-with-body --silent --show-error --max-time 15 -H 'Content-Type: application/json' --data-binary '@sample.json' http://127.0.0.1:18087/infer
        if ($LASTEXITCODE) { throw 'curl failed' }
        $body = $raw | ConvertFrom-Json
        if ($body.registry_version -ne $Expected) { throw "Unexpected model version $($body.registry_version)" }
        [ordered]@{response=$body; pod=$pod.metadata.name; image_id=$pod.status.containerStatuses[0].imageID} |
            ConvertTo-Json -Depth 8 | Tee-Object -FilePath (Join-Path $e "$Step-champion.json")
    } finally { Stop-Job -Job $job }
}
Sample '03-v1' 1
Py '04-training-ridge.log' @('training/train.py','ridge')
Py '05-alias-v2.log' @('training/alias.py','2')
K rollout restart deployment/inference-api
Sample '06-v2' 2
Py '07-alias-v1-again.log' @('training/alias.py','1')
K rollout restart deployment/inference-api
Sample '08-v1-again' 1
$results = Get-ChildItem -LiteralPath $e -Filter '*-champion.json' | Sort-Object Name |
    ForEach-Object { Get-Content -Raw -LiteralPath $_.FullName | ConvertFrom-Json }
if (@($results.image_id | Sort-Object -Unique).Count -ne 1 -or
    ($results.response.registry_version -join ',') -ne '1,2,1' -or
    $results[0].response.fare_estimate -ne $results[2].response.fare_estimate -or
    $results[0].response.fare_estimate -eq $results[1].response.fare_estimate) {
    throw 'Model-switch evidence check failed'
}
'Verified champion 1 -> 2 -> 1 with unchanged image ID'
