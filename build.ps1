# Builds dist\VoiceChat.exe and dist\voice-chat-friend.zip.
# Needs: pip install -r requirements-app.txt pyinstaller
# Close VoiceChat.exe first, or it cannot be overwritten.
$root = $PSScriptRoot

$rn = python -c "import importlib.util as u; print(u.find_spec('pyrnnoise').submodule_search_locations[0])"
if ($LASTEXITCODE -ne 0) { throw "pyrnnoise is not installed" }

python -m PyInstaller --noconfirm --onefile --windowed --name VoiceChat `
    --distpath "$root\dist" --workpath "$root\build" --specpath "$root\build" `
    --add-data "$root\server-udp.py;." `
    --add-data "$rn\rnnoise.py;pyrnnoise" --add-binary "$rn\rnnoise.dll;pyrnnoise" `
    --hidden-import ctypes --hidden-import platform --hidden-import collections `
    --collect-all av --collect-all dxcam --collect-submodules comtypes --hidden-import mss.windows `
    --exclude-module pyrnnoise --exclude-module audiolab "$root\voice_chat.pyw"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$report = "$root\build\selftest.txt"
Remove-Item $report -ErrorAction SilentlyContinue
Start-Process "$root\dist\VoiceChat.exe" -ArgumentList "--selftest", "`"$report`"" -Wait
Get-Content $report

Compress-Archive -Force -Path "$root\dist\VoiceChat.exe", "$root\LEIA-ME.txt" -DestinationPath "$root\dist\voice-chat-friend.zip"
Write-Host "Done: $root\dist\voice-chat-friend.zip"
