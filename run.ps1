# Convert image(s) to SVG with the local Unlimited-SVG model.
# Examples:
#   .\run.ps1 images\test_chart.png
#   .\run.ps1 images\a.png images\b.jpg --max-new-tokens 15000 --temperature 0.6
param([Parameter(ValueFromRemainingArguments = $true)]$Rest)

$root = $PSScriptRoot
& "$root\.venv\Scripts\python.exe" "$root\infer_svg.py" @Rest
