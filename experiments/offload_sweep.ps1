$Model = "C:\LaptopLLM\models\qwen2.5-3b-q4.gguf"
$Bench = "C:\LaptopLLM\llama.cpp\build-cuda\bin\Release\llama-bench.exe"
$Layers = @(0, 8, 16, 24, 99)

New-Item -ItemType Directory -Force -Path ".\experiments\raw_logs" | Out-Null

foreach ($Layer in $Layers) {
    Write-Host "Testing GPU layers: $Layer"
    $Log = ".\experiments\raw_logs\layers_$Layer.txt"
    & $Bench `
        -m $Model `
        -p 512 `
        -n 128 `
        -ngl $Layer `
        -r 3 2>&1 | Tee-Object -FilePath $Log
    Start-Sleep -Seconds 5
}
