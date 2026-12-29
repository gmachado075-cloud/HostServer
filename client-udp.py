#!/usr/bin/python3
"""Voice chat client with RNNoise noise suppression.

Mic -> RNNoise (removes fans, keyboard, room noise) -> speech gate -> UDP -> server.
Needs:  pip install pyaudio numpy pyrnnoise
"""
import collections
import os
import platform
import signal
import socket
import threading

import sys
import time

try:
    import msvcrt            # Windows keyboard polling for the live controls
except ImportError:
    msvcrt = None

import numpy as np
import pyaudio

from protocol import DataType, Protocol

PLAIN = "--plain" in sys.argv   # python client-udp.py --plain  -> no noise suppression
if not PLAIN:
    from pyrnnoise import rnnoise

RATE = 48000                  # RNNoise works at 48 kHz
CHUNK = 480                   # 10 ms
SPEECH_PROB = 0.5            # RNNoise's "this is a voice" confidence needed to transmit
HANGOVER = 25                 # keep sending 250 ms after speech stops (no clipped word ends)
PREROLL = 3                   # send 30 ms from before speech detected (no clipped word starts)


class Client:
    def __init__(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.connected = False
        self.name = input('Enter the name of the client --> ')

        while 1:
            try:
                self.target_ip = input('Enter IP address of server --> ')
                self.target_port = int(input('Enter target port of server --> '))
                self.room = int(input('Enter the id of room  --> '))
                self.server = (self.target_ip, self.target_port)
                self.connect_to_server()
                break
            except Exception as err:
                print(err)
                print("Couldn't connect to server...")

        self.p = pyaudio.PyAudio()
        self.playing_stream = self.p.open(format=pyaudio.paInt16, channels=1, rate=RATE,
                                          output=True, frames_per_buffer=CHUNK)
        self.recording_stream = self.p.open(format=pyaudio.paInt16, channels=1, rate=RATE,
                                            input=True, frames_per_buffer=CHUNK)
        self.denoiser = None if PLAIN else rnnoise.create()
        self.mic_gain = 1.0       # live controls: + / -
        self.vol_gain = 1.0       # live controls: ] / [
        self.muted = False        # live controls: m

        self.s.settimeout(0.5)
        threading.Thread(target=self.receive_server_data, daemon=True).start()
        threading.Thread(target=self.send_data_to_server, daemon=True).start()

        if platform.system() == "Windows":
            signal.signal(signal.SIGBREAK, signal.default_int_handler)
        print("Keys:  + / -  mic level   ] / [  volume   m  mute   q  quit   (or Ctrl+C)")
        try:
            while True:                   # short sleeps so Ctrl+C / Ctrl+Break work on Windows
                if msvcrt is not None and msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('q', 'Q'):
                        raise KeyboardInterrupt   # same clean exit as Ctrl+C
                    self.handle_key(key)
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\033[2KTerminating...")
            message = Protocol(dataType=DataType.Terminate, room=self.room,
                               data=self.name.encode('UTF-8'))
            self.s.sendto(message.out(), self.server)
            os._exit(0)

    @staticmethod
    def scale(pcm, gain):
        """Multiply 16-bit PCM by gain, clipping instead of wrapping around."""
        if gain == 1.0:
            return pcm
        a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * gain
        return np.clip(a, -32768, 32767).astype(np.int16).tobytes()

    def handle_key(self, ch):
        if ch in ('+', '='):
            self.mic_gain = min(3.0, round(self.mic_gain + 0.1, 1))
        elif ch in ('-', '_'):
            self.mic_gain = max(0.0, round(self.mic_gain - 0.1, 1))
        elif ch == ']':
            self.vol_gain = min(3.0, round(self.vol_gain + 0.1, 1))
        elif ch == '[':
            self.vol_gain = max(0.0, round(self.vol_gain - 0.1, 1))
        elif ch in ('m', 'M'):
            self.muted = not self.muted
        else:
            return
        print("\033[2Kmic %d%%   volume %d%%   %s" % (self.mic_gain * 100, self.vol_gain * 100,
                                                      "MUTED" if self.muted else "live"))

    def receive_server_data(self):
        last_talker = None
        while self.connected:
            try:
                data, addr = self.s.recvfrom(1026)
                message = Protocol(datapacket=data)
                if message.DataType == DataType.ClientData:
                    self.playing_stream.write(self.scale(message.data, self.vol_gain))
                    if message.head != last_talker:
                        last_talker = message.head
                        print("User with id %s is talking (room %s)" % (message.head, message.room), end='\r')
                elif message.DataType in (DataType.Handshake, DataType.Terminate):
                    print(message.data.decode("utf-8"))
            except socket.timeout:
                last_talker = None
                print("\033[2K", end="\r")  # clearing line
            except Exception:
                pass

    def connect_to_server(self):
        if self.connected:
            return True
        message = Protocol(dataType=DataType.Handshake, room=self.room,
                           data=self.name.encode('UTF-8'))
        self.s.sendto(message.out(), self.server)
        data, addr = self.s.recvfrom(1026)
        datapack = Protocol(datapacket=data)
        if addr == self.server and datapack.DataType == DataType.Handshake:
            print('Connected to server to room %s successfully!' % datapack.room)
            print(datapack.data.decode("utf-8"))
            self.connected = True
        return self.connected

    def send_data_to_server(self):
        preroll = collections.deque(maxlen=PREROLL)
        hang = 0
        while self.connected:
            try:
                raw = self.recording_stream.read(CHUNK, exception_on_overflow=False)
                frame = np.frombuffer(raw, dtype=np.int16)
                if PLAIN:
                    # simple volume gate instead of RNNoise
                    clean = raw
                    prob = 1.0 if np.abs(frame).mean() > 300 else 0.0
                else:
                    clean, prob = rnnoise.process_mono_frame(self.denoiser, frame)
                    clean = clean.tobytes()
                if self.muted:
                    preroll.clear()
                    hang = 0
                    continue
                clean = self.scale(clean, self.mic_gain)
                if prob >= SPEECH_PROB:
                    hang = HANGOVER
                if hang > 0:
                    hang -= 1
                    for old in preroll:
                        self._send(old)
                    preroll.clear()
                    self._send(clean)
                else:
                    preroll.append(clean)
            except Exception:
                pass

    def _send(self, pcm):
        try:
            self.s.sendto(Protocol(dataType=DataType.ClientData, room=self.room, data=pcm).out(), self.server)
        except Exception:
            pass


client = Client()
