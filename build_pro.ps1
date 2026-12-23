param([Parameter(Mandatory=$true)][string]$Python, [Parameter(Mandatory=$true)][string]$Build)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
Set-Location -LiteralPath $PSScriptRoot
$Build=[System.IO.Path]::GetFullPath($Build)
$Label='手机壳模板制作器专业版'
if(Test-Path -LiteralPath (Join-Path $Build "dist\$Label")){throw '请使用新的构建目录。'}
New-Item -ItemType Directory -Force -Path $Build|Out-Null
& $Python -m PyInstaller --onedir --windowed --noupx --contents-directory '_batch_runtime' --log-level WARN --name $Label --icon (Join-Path $PSScriptRoot '模板.ico') --exclude-module PyQt5.QtWebEngine --exclude-module PyQt5.QtTest --distpath (Join-Path $Build 'dist') --workpath (Join-Path $Build 'work') --specpath $Build (Join-Path $PSScriptRoot 'desktop.py')
if($LASTEXITCODE -ne 0){throw 'PyInstaller 构建失败。'}
$Dest=Join-Path $Build "dist\$Label"
foreach($Item in @('assets','ae_bridge','模板.ico','拍摄定位图.jpg','五点拍摄参考.jpg','使用说明.txt','ffmpeg.exe','ffmpeg.exe.LICENSE','ffmpeg.exe.README')){
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $Item) -Destination $Dest -Recurse
}
foreach($Folder in @('模板库','导出','缓存')){New-Item -Path (Join-Path $Dest $Folder) -ItemType Directory|Out-Null}
foreach($Template in @('实拍印花 · 桌面展示','白点空壳 · 手指遮挡','红色天使壳 · 9段6镜头','五点实拍 · 从原片制版')){
    $Source=Join-Path $PSScriptRoot "模板库\$Template.casepack"
    if(Test-Path -LiteralPath $Source){
        Copy-Item -LiteralPath $Source -Destination (Join-Path $Dest '模板库')
    }
}
Write-Host "打包完成 $Dest"
