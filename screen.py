"""Screen sharing over TCP, next to the voice server (voice port + 1).

Two modes:
  "docs"  - sharp JPEG pictures, only sent when the screen changes (light on the PC)
  "video" - H.264 up to 60 fps, encoded on the NVIDIA GPU when there is one
The relay passes one person's screen to everyone else in the same room.
"""
import collections
import ctypes
import io
import json
import socket
import struct
import sys
import threading
import time
from fractions import Fraction

import numpy as np
from PIL import Image

HEADER = struct.Struct("!IB")          # payload length, message type
HELLO, START, BUSY, STOP, JPEG, H264_KEY, H264 = range(1, 8)
VIDEO = (JPEG, H264_KEY, H264)
MAX_MESSAGE = 8 * 1024 * 1024
DOCS_FPS, DOCS_MAX = 10, (1920, 1080)
VIDEO_FPS, VIDEO_MAX = 60, (1280, 720)


def send_message(sock, kind, payload=b""):
    sock.sendall(HEADER.pack(len(payload), kind) + payload)


def read_exactly(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(min(size - len(data), 1 << 16))
        if not chunk:
            raise ConnectionError("closed")
        data += chunk
    return bytes(data)


def read_message(sock):
    size, kind = HEADER.unpack(read_exactly(sock, HEADER.size))
    if size > MAX_MESSAGE:
        raise ConnectionError("message too large")
    return kind, read_exactly(sock, size)


def close_socket(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


class _Peer:
    """One connected viewer/sharer, with its own send queue so a slow one can't stall the others."""

    def __init__(self, sock):
        self.sock = sock
        self.room = None
        self.queue = collections.deque()
        self.ready = threading.Condition()
        self.need_key = True
        self.open = True
        threading.Thread(target=self._write, daemon=True).start()

    def push(self, kind, payload=b""):
        with self.ready:
            if kind in VIDEO:
                if sum(1 for k, _ in self.queue if k in VIDEO) >= 4:   # too far behind: skip ahead
                    self.queue = collections.deque(m for m in self.queue if m[0] not in VIDEO)
                    self.need_key = True
                if kind == H264 and self.need_key:
                    return                         # useless without the frames before it
                self.need_key = False
            else:
                self.need_key = True
            self.queue.append((kind, payload))
            self.ready.notify()

    def _write(self):
        try:
            while self.open:
                with self.ready:
                    while self.open and not self.queue:
                        self.ready.wait()
                    if not self.open:
                        break
                    kind, payload = self.queue.popleft()
                send_message(self.sock, kind, payload)
        except OSError:
            pass

    def close(self):
        with self.ready:
            self.open = False
            self.ready.notify()
        close_socket(self.sock)


class ScreenRelay:
    def __init__(self, port, log=print):
        self.log = log
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("0.0.0.0", port))
        self.listener.listen()
        self.listener.settimeout(0.5)
        self.peers, self.sharers = set(), {}
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while self.running:
            try:
                sock, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            sock.settimeout(None)
            threading.Thread(target=self._serve, args=(sock,), daemon=True).start()

    def _others(self, peer):
        return [p for p in self.peers if p is not peer and p.room == peer.room]

    def _release(self, peer):
        with self.lock:
            if self.sharers.get(peer.room) is peer:
                del self.sharers[peer.room]
                for other in self._others(peer):
                    other.push(STOP)

    def _serve(self, sock):
        peer = _Peer(sock)
        try:
            kind, payload = read_message(sock)
            if kind != HELLO:
                return
            peer.room = int(json.loads(payload)["room"])
            with self.lock:
                self.peers.add(peer)
            while self.running:
                kind, payload = read_message(sock)
                if kind == START:
                    with self.lock:
                        if self.sharers.setdefault(peer.room, peer) is not peer:
                            peer.push(BUSY)
                elif kind == STOP:
                    self._release(peer)
                elif kind in VIDEO:
                    with self.lock:
                        if self.sharers.get(peer.room) is peer:
                            for other in self._others(peer):
                                other.push(kind, payload)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        finally:
            self._release(peer)
            with self.lock:
                self.peers.discard(peer)
            peer.close()

    def stop(self):
        self.running = False
        self.listener.close()
        with self.lock:
            peers = list(self.peers)
        for peer in peers:
            peer.close()


def monitors():
    """[(left, top, width, height), ...] in real pixels."""
    import mss
    with mss.MSS() as grabber:
        return [(m["left"], m["top"], m["width"], m["height"]) for m in grabber.monitors[1:]]


def fit(width, height, limit):
    """Shrink to fit inside limit, keeping the shape, with even sides (H.264 needs that)."""
    ratio = min(1.0, limit[0] / width, limit[1] / height)
    return int(width * ratio) // 2 * 2, int(height * ratio) // 2 * 2


def grab(grabber, area):
    """One screenshot as a BGRA array, with a dot where the mouse is (capture omits the cursor)."""
    shot = grabber.grab(area)
    return add_cursor(np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4), area)


def add_cursor(frame, area):
    height, width = frame.shape[:2]
    if sys.platform == "win32":
        point = (ctypes.c_long * 2)()
        if ctypes.windll.user32.GetCursorPos(point):
            x, y = point[0] - area["left"], point[1] - area["top"]
            if 0 <= x < width and 0 <= y < height:
                frame = frame.copy()
                frame[max(0, y - 6):y + 6, max(0, x - 6):x + 6] = (0, 0, 0, 255)
                frame[max(0, y - 4):y + 4, max(0, x - 4):x + 4] = (0, 220, 255, 255)
    return frame


_cameras = {}     # kept for the next time: releasing one and making it again can crash


def gpu_camera(index, area):
    """Capture through the graphics card (60 fps); None means use the ordinary way."""
    try:
        import dxcam
        camera = _cameras.get(index)
        if camera is None:
            camera = _cameras[index] = dxcam.create(output_idx=index, output_color="BGRA")
        if (camera.width, camera.height) != (area["width"], area["height"]):
            return None
        camera.start(target_fps=VIDEO_FPS, video_mode=True)
        return camera
    except Exception:
        return None


def open_encoder(width, height):
    import av
    tries = (("h264_nvenc", {"preset": "p3", "tune": "ull", "rc": "cbr", "delay": "0",
                             "zerolatency": "1", "forced-idr": "1"}),
             ("libx264", {"preset": "ultrafast", "tune": "zerolatency"}))
    for name, options in tries:
        try:
            enc = av.CodecContext.create(name, "w")
            enc.width, enc.height, enc.pix_fmt = width, height, "yuv420p"
            enc.time_base, enc.framerate = Fraction(1, VIDEO_FPS), Fraction(VIDEO_FPS, 1)
            enc.bit_rate = 8_000_000
            enc.gop_size = VIDEO_FPS          # a full picture every second, for people who join late
            enc.max_b_frames = 0
            enc.options = options
            enc.open()
            return enc, name
        except Exception:
            if name == "libx264":
                raise


class ScreenClient:
    def __init__(self, log):
        self.log = log
        self.sock = None
        self.sharing = False
        self.image = None          # latest picture received (PIL), None when nobody is sharing
        self.image_id = 0
        self._send_lock = threading.Lock()
        self._sharer = None

    def connect(self, ip, port, room):
        sock = socket.create_connection((ip, port), timeout=3)
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_message(sock, HELLO, json.dumps({"room": room}).encode())
        self.sock = sock
        threading.Thread(target=self._receive, args=(sock,), daemon=True).start()

    def close(self):
        self.stop_sharing()
        sock, self.sock = self.sock, None
        if sock:
            close_socket(sock)
        self.image = None

    def _send(self, kind, payload=b""):
        with self._send_lock:
            send_message(self.sock, kind, payload)

    def _receive(self, sock):
        decoder = None
        try:
            while True:
                kind, payload = read_message(sock)
                if kind == JPEG:
                    picture = Image.open(io.BytesIO(payload))
                    picture.load()
                    self._show(picture)
                elif kind in (H264_KEY, H264):
                    if decoder is None:
                        if kind != H264_KEY:
                            continue
                        import av
                        decoder = av.CodecContext.create("h264", "r")
                        decoder.thread_count = 1
                        decoder.options = {"flags": "low_delay"}
                    try:
                        for frame in decoder.decode(av.Packet(payload)):
                            self._show(frame.to_image())
                    except Exception:
                        decoder = None          # wait for the next full picture
                elif kind == STOP:
                    decoder = None
                    self.image = None
                elif kind == BUSY:
                    self.sharing = False
                    self.log("Alguém já está compartilhando a tela.")
        except (OSError, ValueError):
            if self.sock is sock:
                self.sharing = False
                self.image = None
                self.log("Compartilhamento de tela desconectado.")

    def _show(self, picture):
        self.image = picture
        self.image_id += 1

    def start_sharing(self, monitor, mode, index=0):
        """monitor = (left, top, width, height); mode = "docs" or "video"."""
        if not self.sock or self.sharing:
            return False
        try:
            self._send(START)
        except OSError:
            return False
        self.sharing = True
        self._sharer = threading.Thread(target=self._share, args=(monitor, mode, index), daemon=True)
        self._sharer.start()
        return True

    def stop_sharing(self):
        self.sharing = False
        if self._sharer:
            self._sharer.join(3)
            self._sharer = None

    def _share(self, monitor, mode, index):
        area = dict(zip(("left", "top", "width", "height"), monitor))
        try:
            import mss
            with mss.MSS() as grabber:
                if mode == "docs":
                    self._share_docs(grabber, area)
                else:
                    self._share_video(grabber, area, index)
        except Exception as err:
            self.log("Erro no compartilhamento: %s" % err)
        self.sharing = False
        try:
            self._send(STOP)
        except (OSError, AttributeError):
            pass

    def _share_docs(self, grabber, area):
        previous, sent = None, 0.0
        while self.sharing:
            began = time.perf_counter()
            frame = grab(grabber, area)
            # unchanged screen: send nothing (once a second anyway, for people who join late)
            if previous is None or began - sent >= 1 or not np.array_equal(frame, previous):
                picture = Image.frombuffer("RGB", (area["width"], area["height"]), frame, "raw", "BGRX", 0, 1)
                size = fit(area["width"], area["height"], DOCS_MAX)
                if size != picture.size:
                    picture = picture.resize(size, Image.LANCZOS)
                out = io.BytesIO()
                picture.save(out, "JPEG", quality=85, subsampling=0)   # 4:4:4 keeps text sharp
                self._send(JPEG, out.getvalue())
                previous, sent = frame, began
            time.sleep(max(0.0, 1 / DOCS_FPS - (time.perf_counter() - began)))

    def _share_video(self, grabber, area, index):
        import av
        width, height = fit(area["width"], area["height"], VIDEO_MAX)
        encoder, name = open_encoder(width, height)
        self.log("Vídeo codificado %s." % ("na GPU (NVENC)" if name == "h264_nvenc" else "no processador"))
        camera = gpu_camera(index, area)
        count = 0
        due = time.perf_counter()
        try:
            while self.sharing:
                if camera:
                    picture = add_cursor(camera.get_latest_frame(), area)   # waits for the next one
                else:
                    picture = grab(grabber, area)
                frame = av.VideoFrame.from_ndarray(picture, format="bgra")
                frame = frame.reformat(width=width, height=height, format="yuv420p")
                frame.pts = count
                count += 1
                for packet in encoder.encode(frame):
                    self._send(H264_KEY if packet.is_keyframe else H264, bytes(packet))
                if not camera:
                    due = max(due + 1 / VIDEO_FPS, time.perf_counter())
                    time.sleep(max(0.0, due - time.perf_counter()))
        finally:
            if camera:
                camera.stop()
