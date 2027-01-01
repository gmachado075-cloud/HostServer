# HostServer

Low-latency, self-hosted voice chat over UDP for local networks, in one Windows app.

+ Host the server or join a room from the same window.
+ RNNoise noise suppression, mic and volume sliders, mute, remembered settings.
+ Screen sharing over TCP (voice port + 1): a sharp mode for documents and a fast H.264 mode for games and video.

## Run

```powershell
pip install -r requirements-app.txt
```

```powershell
pythonw voice_chat.pyw
```

Click **Start server** on one computer, then **Connect** on each one, using the host's LAN IP.

## Build

`build.ps1` makes `dist\VoiceChat.exe` and a zip to send to friends (needs PyInstaller). [LEIA-ME.txt](LEIA-ME.txt) is their instructions, in Portuguese.

## Files

| File | What it is |
|---|---|
| `voice_chat.pyw` | the app |
| `screen.py` | screen sharing |
| `server-udp.py` | the server the app starts (also runs on its own: `python server-udp.py`) |
| `protocol.py` | voice packet format |

## Credits

Started from [jellythefish/voice-chat](https://github.com/jellythefish/voice-chat), whose command-line client this app replaces.
The original project has no license file, so its code remains its author's.
