"""Voice chat in one window: host the server, join a room, adjust mic/volume, mute.

Double-click this file, or run:  python voice_chat.pyw
Needs:  pip install pyaudio numpy pyrnnoise   (pyrnnoise only for noise suppression)
"""
import collections
import importlib.util
import json
import os
import queue
import runpy
import socket
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import pyaudio
from PIL import Image, ImageTk

import screen
from protocol import DataType, Protocol

# inside the .exe the bundled files are unpacked to sys._MEIPASS
HERE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
SERVER_SCRIPT = os.path.join(HERE, "server-udp.py")
RATE = 48000          # must match on every computer
CHUNK = 480           # 10 ms
SPEECH_PROB = 0.5
# slider levels are remembered here (per Windows user, so a new .exe keeps them)
SETTINGS_FILE = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "VoiceChat", "settings.json")
HANGOVER = 25         # keep sending 250 ms after speech stops
PREROLL = 3           # and 30 ms from before it started
FILTER_DELAY = 2      # RNNoise output lags its input by 2 chunks (20 ms)


def scale(pcm, gain):
    """Multiply 16-bit PCM by gain, clipping instead of wrapping around."""
    if gain == 1.0:
        return pcm
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * gain
    return np.clip(a, -32768, 32767).astype(np.int16).tobytes()


def blend(raw, clean, strength):
    """Mix raw and filtered audio: 0 = all raw, 1 = fully filtered."""
    if strength >= 1.0:
        return clean.tobytes()
    mix = raw.astype(np.float32) * (1 - strength) + clean.astype(np.float32) * strength
    return np.clip(mix, -32768, 32767).astype(np.int16).tobytes()


def load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}          # first run, or a damaged file: use the defaults


def save_settings(data):
    try:
        os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError:
        pass


def load_rnnoise():
    """Load only pyrnnoise's small filter wrapper; the whole package drags in slow video libraries."""
    bundled = os.path.join(HERE, "pyrnnoise")
    folder = bundled if os.path.isdir(bundled) else \
        importlib.util.find_spec("pyrnnoise").submodule_search_locations[0]
    spec = importlib.util.spec_from_file_location("rnnoise_lib", os.path.join(folder, "rnnoise.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VoiceClient:
    """The call itself. The window only changes its settings and reads its messages."""

    def __init__(self, log):
        self.log = log
        self.connected = False
        self.mic_gain = 1.0
        self.vol_gain = 1.0
        self.muted = False
        self.denoise = 1.0          # noise suppression strength, 0 (off) to 1
        self.level = 0              # mic loudness, for the meter
        self.talking = (None, 0.0)  # (speaker id, when last heard)
        self._threads = []

    def connect(self, name, ip, port, room):
        """Raises on failure. Blocks for up to 3 seconds."""
        self.name, self.room = name, room
        self.server = (socket.gethostbyname(ip), port)
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.p = None
        try:
            self.s.settimeout(3)
            self._send(DataType.Handshake, name.encode("utf-8"))
            try:
                data, _ = self.s.recvfrom(1026)
            except OSError:
                raise ConnectionError("No server answered. Check the IP, port and firewall.")
            reply = Protocol(datapacket=data)
            if reply.DataType != DataType.Handshake:
                raise ConnectionError("Unexpected reply from the server.")
            self.p = pyaudio.PyAudio()
            kw = dict(format=pyaudio.paInt16, channels=1, rate=RATE, frames_per_buffer=CHUNK)
            self.speaker = self.p.open(output=True, **kw)
            self.mic = self.p.open(input=True, **kw)
        except Exception:
            if self.p:
                self._send(DataType.Terminate, name.encode("utf-8"))
                self.p.terminate()
            self.s.close()
            raise
        self.s.settimeout(0.3)
        self.connected = True
        self.log(reply.data.decode("utf-8"))
        self._threads = [threading.Thread(target=f, daemon=True) for f in (self._receive, self._capture)]
        for t in self._threads:
            t.start()

    def disconnect(self):
        if not self.connected:
            return
        self.connected = False
        for t in self._threads:
            t.join(1)
        self._send(DataType.Terminate, self.name.encode("utf-8"))
        for stream in (self.mic, self.speaker):
            stream.close()
        self.p.terminate()
        self.s.close()
        self.level = 0

    def _send(self, kind, payload):
        try:
            self.s.sendto(Protocol(dataType=kind, room=self.room, data=payload).out(), self.server)
        except OSError:
            pass

    def _receive(self):
        while self.connected:
            try:
                data, _ = self.s.recvfrom(1026)
                message = Protocol(datapacket=data)
                if message.DataType == DataType.ClientData:
                    self.talking = (message.head, time.time())
                    self.speaker.write(scale(message.data, self.vol_gain))
                else:
                    self.log(message.data.decode("utf-8"))
            except socket.timeout:
                pass
            except Exception:
                time.sleep(0.05)

    def _capture(self):
        preroll = collections.deque(maxlen=PREROLL)
        hang = 0
        rnnoise = state = None
        # raw chunks held back so they line up with the filter's output
        held = collections.deque([np.zeros(CHUNK, dtype=np.int16)] * FILTER_DELAY, maxlen=FILTER_DELAY)
        while self.connected:
            try:
                raw = self.mic.read(CHUNK, exception_on_overflow=False)
                if self.denoise and rnnoise is None:
                    try:
                        rnnoise = load_rnnoise()
                        state = rnnoise.create()
                        self.log("Noise suppression on.")
                    except Exception as err:
                        self.denoise = 0
                        self.log("Noise suppression unavailable: %s" % err)
                frame = np.frombuffer(raw, dtype=np.int16)
                delayed = held[0]
                held.append(frame)
                strength = self.denoise
                if strength > 0:
                    filtered, prob = rnnoise.process_mono_frame(state, frame)
                    clean = blend(delayed, filtered, strength)
                    speech = prob >= SPEECH_PROB
                else:
                    clean = raw
                    speech = np.abs(frame.astype(np.int32)).mean() > 300
                clean = scale(clean, self.mic_gain)
                out = np.frombuffer(clean, dtype=np.int16).astype(np.float32)
                self.level = 0 if self.muted else float(np.sqrt(np.mean(out ** 2)))
                if self.muted:
                    preroll.clear()
                    hang = 0
                    continue
                if speech:
                    hang = HANGOVER
                if hang > 0:
                    hang -= 1
                    for old in preroll:
                        self._send(DataType.ClientData, old)
                    preroll.clear()
                    self._send(DataType.ClientData, clean)
                else:
                    preroll.append(clean)
            except Exception:
                time.sleep(0.05)


class Window:
    def __init__(self, root):
        self.root = root
        self.messages = queue.Queue()
        self.client = VoiceClient(self.messages.put)
        self.screen = screen.ScreenClient(self.messages.put)
        self.server = None
        self.relay = None
        self.viewer = None
        self.shown_id = None
        self.busy = False
        self.settings = load_settings()
        self.pending_save = None
        root.title("Voice chat")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        main = ttk.Frame(root, padding=12)
        main.grid()

        host = ttk.LabelFrame(main, text="Host (only one computer does this)", padding=8)
        host.grid(sticky="ew")
        self.server_button = ttk.Button(host, text="Start server", command=self.toggle_server)
        self.server_button.grid(row=0, column=0)
        ttk.Label(host, text="Port").grid(row=0, column=1, padx=(8, 4))
        self.host_port = tk.StringVar(value="3000")
        self.host_port_entry = ttk.Entry(host, textvariable=self.host_port, width=7)
        self.host_port_entry.grid(row=0, column=2)
        try:
            ips = socket.gethostbyname_ex(socket.gethostname())[2]
        except OSError:
            ips = []
        ttk.Label(host, text="Friends use: " + "  or  ".join(ips)).grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        join = ttk.LabelFrame(main, text="Join", padding=8)
        join.grid(sticky="ew", pady=8)
        self.fields = {}
        defaults = [("Name", str(self.settings.get("name") or os.environ.get("USERNAME", "me"))), ("Server IP", str(self.settings.get("ip") or "127.0.0.1")),
                    ("Port", str(self.settings.get("port", 3000))), ("Room (0-255)", str(self.settings.get("room", 0)))]
        for row, (label, value) in enumerate(defaults):
            ttk.Label(join, text=label).grid(row=row, column=0, sticky="w")
            var = tk.StringVar(value=value)
            ttk.Entry(join, textvariable=var, width=24).grid(row=row, column=1, padx=8, pady=1)
            self.fields[label] = var
        self.connect_button = ttk.Button(join, text="Connect", command=self.toggle_connection)
        self.connect_button.grid(row=4, column=0, columnspan=2, pady=(8, 0))

        sound = ttk.LabelFrame(main, text="Sound", padding=8)
        sound.grid(row=0, column=1, sticky="new", padx=(12, 0))
        self._slider(sound, 0, "Mic level", "mic_gain")
        self._slider(sound, 1, "Volume", "vol_gain")
        self._slider(sound, 2, "Noise suppression", "denoise", top=100)
        ttk.Label(sound, text="Your mic").grid(row=3, column=0, sticky="w")
        self.meter = ttk.Progressbar(sound, length=200, maximum=100)
        self.meter.grid(row=3, column=1, padx=8, pady=4)
        self.mute_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sound, text="Mute (m)", variable=self.mute_var,
                        command=self.apply_toggles).grid(row=4, column=0, sticky="w")

        self.status = ttk.Label(main, text="Not connected")
        self.status.grid(row=1, column=1, sticky="nw", padx=(12, 0))
        self.logbox = tk.Text(main, width=48, height=12, wrap="word", state="disabled")
        self.logbox.grid(row=2, column=1, sticky="nsew", padx=(12, 0))
        self._share_panel(main)
        root.bind("<Key>", self.on_key)
        self.tick()
        self.draw_screen()

    def _slider(self, parent, row, label, attr, top=300):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        value = ttk.Label(parent, text="100%", width=5)
        value.grid(row=row, column=2)

        def changed(v):
            percent = int(round(float(v)))
            setattr(self.client, attr, percent / 100)
            value.config(text="%d%%" % percent)
            if self.settings.get(attr) != percent:
                self.settings[attr] = percent
                self.schedule_save()

        slider = ttk.Scale(parent, from_=0, to=top, length=200, command=changed)
        start = self.settings.get(attr, 100)
        start = min(top, max(0, start)) if isinstance(start, (int, float)) else 100
        slider.set(start)
        changed(start)
        slider.grid(row=row, column=1, padx=8)

    def _share_panel(self, main):
        share = ttk.LabelFrame(main, text="Compartilhar tela", padding=8)
        share.grid(row=2, column=0, sticky="new")
        try:
            self.monitors = screen.monitors()
        except Exception as err:
            self.monitors = []
            self.messages.put("Não achei monitores: %s" % err)
        names = ["Monitor %d (%dx%d)" % (i + 1, m[2], m[3]) for i, m in enumerate(self.monitors)]
        self.monitor_box = ttk.Combobox(share, values=names, state="readonly", width=26)
        if names:
            self.monitor_box.current(0)
        self.monitor_box.grid(sticky="w")
        self.mode_var = tk.StringVar(value=self.settings.get("share_mode", "docs"))
        for value, title, note in (
                ("docs", "1. Documentos / apresentações", "(imagem clara e com pouco impacto em desempenho)"),
                ("video", "2. Jogos e filmes", "(maior taxa de atualização, usa GPU)")):
            ttk.Radiobutton(share, text=title + "\n" + note, value=value, variable=self.mode_var,
                            command=self.mode_changed).grid(sticky="w", pady=(6, 0))
        self.share_button = ttk.Button(share, text="Compartilhar tela", command=self.toggle_share,
                                       state="disabled")
        self.share_button.grid(pady=(8, 0))
        self.sharing_label = tk.Label(share, text="", fg="#c00000", font=("Segoe UI", 9, "bold"))
        self.sharing_label.grid()
        self.view_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(share, text="Mostrar a tela dos outros", variable=self.view_var).grid(sticky="w")

    def mode_changed(self):
        self.settings["share_mode"] = self.mode_var.get()
        self.schedule_save()
        if self.screen.sharing:       # switch while sharing
            self.screen.stop_sharing()
            self.start_share()

    def start_share(self):
        index = self.monitor_box.current()
        if index < 0 or not self.screen.start_sharing(self.monitors[index], self.mode_var.get(), index):
            self.messages.put("Não deu para compartilhar a tela.")

    def toggle_share(self):
        if self.screen.sharing:
            self.screen.stop_sharing()
        else:
            self.start_share()

    def close_viewer(self):
        self.view_var.set(False)

    def draw_screen(self):
        """Show the newest received picture in its own window."""
        picture = self.screen.image
        if picture is None or not self.view_var.get():
            if self.viewer:
                self.viewer.destroy()
                self.viewer = None
        else:
            if not self.viewer:
                self.viewer = tk.Toplevel(self.root)
                self.viewer.title("Tela compartilhada")
                self.viewer.configure(bg="black")
                self.viewer.protocol("WM_DELETE_WINDOW", self.close_viewer)
                width, height = screen.fit(*picture.size, (self.root.winfo_screenwidth() * 4 // 5,
                                                           self.root.winfo_screenheight() * 4 // 5))
                self.viewer.geometry("%dx%d" % (width, height))
                self.viewer_label = tk.Label(self.viewer, bg="black", borderwidth=0)
                self.viewer_label.place(relx=0.5, rely=0.5, anchor="center")
                self.viewer.update_idletasks()
                self.shown_id = None
            box = (max(2, self.viewer.winfo_width()), max(2, self.viewer.winfo_height()))
            wanted = (self.screen.image_id, box)
            if wanted != self.shown_id:
                ratio = min(box[0] / picture.width, box[1] / picture.height)
                size = (max(1, int(picture.width * ratio)), max(1, int(picture.height * ratio)))
                shown = picture if size == picture.size else picture.resize(size, Image.BILINEAR)
                self.photo = ImageTk.PhotoImage(shown)
                self.viewer_label.config(image=self.photo)
                self.shown_id = wanted
        self.root.after(10, self.draw_screen)

    def schedule_save(self):
        """Write once the slider has been still for half a second."""
        if self.pending_save:
            self.root.after_cancel(self.pending_save)
        self.pending_save = self.root.after(500, self.save_now)

    def save_now(self):
        self.pending_save = None
        save_settings(self.settings)

    def on_key(self, event):
        if event.char in ("m", "M") and not isinstance(event.widget, ttk.Entry):
            self.mute_var.set(not self.mute_var.get())
            self.apply_toggles()

    def apply_toggles(self):
        self.client.muted = self.mute_var.get()

    def toggle_server(self):
        if self.server:
            self.stop_server()
            self.messages.put("Server stopped.")
            return
        try:
            port = int(self.host_port.get())
            if not 0 < port < 65536:
                raise ValueError
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as test:
                test.bind(("0.0.0.0", port))
        except (ValueError, OverflowError):
            self.messages.put("Host port must be a number from 1 to 65535.")
            return
        except OSError:
            self.messages.put("Port %d is taken: a server is probably already running." % port)
            return
        try:
            server_class = runpy.run_path(SERVER_SCRIPT, run_name="server_module")["Server"]
            self.server = server_class(port, log=lambda m: self.messages.put("[server] %s" % m))
        except Exception as err:
            self.messages.put("Could not start the server: %s" % err)
            return
        threading.Thread(target=self.server.receiveData, daemon=True).start()
        try:
            self.relay = screen.ScreenRelay(port + 1)
        except (OSError, OverflowError) as err:
            self.messages.put("Sem compartilhamento de tela (porta %d ocupada): %s" % (port + 1, err))
        self.server_button.config(text="Stop server")
        self.host_port_entry.config(state="disabled")
        self.fields["Port"].set(str(port))   # so your own Connect uses the same port

    def stop_server(self):
        if self.server:
            self.server.stop()
            if self.relay:
                self.relay.stop()
                self.relay = None
            self.server = None
            self.server_button.config(text="Start server")
            self.host_port_entry.config(state="normal")

    def toggle_connection(self):
        if self.busy:
            return
        if self.client.connected:
            self.screen.close()
            self.client.disconnect()
            self.connect_button.config(text="Connect")
            self.messages.put("You left the call.")
            return
        try:
            port, room = int(self.fields["Port"].get()), int(self.fields["Room (0-255)"].get())
            if not (0 < port < 65536 and 0 <= room <= 255):
                raise ValueError
        except ValueError:
            self.messages.put("Check the port and room numbers.")
            return
        args = (self.fields["Name"].get().strip() or "me", self.fields["Server IP"].get().strip(), port, room)
        self.apply_toggles()
        self.busy = True
        self.connect_button.config(text="Connecting...", state="disabled")
        threading.Thread(target=self.do_connect, args=args, daemon=True).start()

    def do_connect(self, *args):
        try:
            self.client.connect(*args)
            name, ip, port, room = args
            self.settings.update(name=name, ip=ip, port=port, room=room)   # only what worked is remembered
            save_settings(dict(self.settings))
            try:
                self.screen.connect(ip, port + 1, room)
            except (OSError, OverflowError):
                self.messages.put("Voz ok, mas o servidor não tem compartilhamento de tela.")
        except Exception as err:
            self.messages.put("Could not connect: %s" % err)
        self.busy = False

    def tick(self):
        """Runs on the window's thread: the only place that touches widgets."""
        while not self.messages.empty():
            self.logbox.config(state="normal")
            self.logbox.insert("end", self.messages.get().strip() + "\n")
            self.logbox.see("end")
            self.logbox.config(state="disabled")
        if not self.busy:
            self.connect_button.config(state="normal",
                                       text="Disconnect" if self.client.connected else "Connect")
        speaker, when = self.client.talking
        if not self.client.connected:
            text = "Not connected"
        elif time.time() - when < 0.5:
            text = "Connected  -  user %s is talking" % speaker
        else:
            text = "Connected"
        self.status.config(text=text)
        can_share = self.client.connected and self.screen.sock is not None
        self.share_button.config(state="normal" if can_share else "disabled",
                                 text="Parar de compartilhar" if self.screen.sharing else "Compartilhar tela")
        self.sharing_label.config(text="VOCÊ ESTÁ COMPARTILHANDO A TELA" if self.screen.sharing else "")
        self.meter["value"] = min(100, self.client.level / 40) if self.client.connected else 0
        self.root.after(80, self.tick)

    def close(self):
        self.save_now()
        self.screen.close()
        self.client.disconnect()
        self.stop_server()
        self.root.destroy()


def selftest(path):
    """No window: check the bundled server and noise filter load. Used after building the .exe."""
    server = runpy.run_path(SERVER_SCRIPT, run_name="server_module")["Server"](0, log=lambda m: None)
    server.stop()
    rnnoise = load_rnnoise()
    rnnoise.process_mono_frame(rnnoise.create(), np.zeros(CHUNK, dtype=np.int16))
    pyaudio.PyAudio().terminate()
    import av
    import mss
    mon = screen.monitors()[0]
    area = dict(zip(("left", "top", "width", "height"), mon))
    with mss.MSS() as grabber:
        picture = screen.grab(grabber, area)
    camera = screen.gpu_camera(0, area)
    if camera:
        picture = camera.get_latest_frame()
        camera.stop()
    width, height = screen.fit(mon[2], mon[3], screen.VIDEO_MAX)
    encoder, name = screen.open_encoder(width, height)
    frame = av.VideoFrame.from_ndarray(picture, format="bgra").reformat(width=width, height=height, format="yuv420p")
    frame.pts = 0
    packets = encoder.encode(frame) + encoder.encode(None)
    decoded = av.CodecContext.create("h264", "r")
    frames = [f for p in packets for f in decoded.decode(av.Packet(bytes(p)))] + decoded.decode(None)
    root = tk.Tk()
    root.withdraw()
    ImageTk.PhotoImage(frames[0].to_image())
    root.destroy()
    with open(path, "w") as f:
        f.write("ok, encoder=%s, gpu capture=%s" % (name, bool(camera)))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
        sys.exit()
    root = tk.Tk()
    Window(root)
    root.mainloop()
