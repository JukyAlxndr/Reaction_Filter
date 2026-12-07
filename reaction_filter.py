"""
Reaction filter untuk video call:
  dua jempol                  -> kembang api di belakang orang
  dua jempol ke bawah         -> awan gelap muncul lalu turun hujan
  dua tangan membentuk love   -> hati merah melayang
  dua tangan metal            -> laser warna-warni di belakang orang

Tombol (klik jendela preview dulu):
  1 kembang api   2 hati   3 laser   4 hujan   q / Esc keluar
"""
import argparse
import itertools
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

FOLDER = Path(__file__).resolve().parent
MODEL_GESTUR = (
    "gesture_recognizer.task",
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task",
)
MODEL_ORANG = (
    "selfie_segmenter_landscape.tflite",
    "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape/"
    "resolve/main/selfie_segmenter_landscape.tflite",
)


# ---------------------------------------------------------------- gestur

def jari_lurus(titik, ujung):
    """Jari dianggap lurus kalau ujungnya jauh lebih jauh dari pergelangan."""
    return (np.linalg.norm(titik[ujung] - titik[0])
            > 1.15 * np.linalg.norm(titik[ujung - 2] - titik[0]))


def tangan_metal(titik):
    """Telunjuk dan kelingking lurus, jari tengah dan manis ditekuk."""
    return [jari_lurus(titik, u) for u in (8, 12, 16, 20)] == [True, False, False, True]


def pasangan_hati(tangan):
    """Cari pasangan tangan berbentuk love. Hasil: daftar titik tengahnya (piksel)."""
    pusat, terpakai = [], set()
    for i, j in itertools.combinations(range(len(tangan)), 2):
        if i in terpakai or j in terpakai:
            continue
        a, b = tangan[i], tangan[j]
        s = (np.linalg.norm(a[9] - a[0]) + np.linalg.norm(b[9] - b[0])) / 2
        telunjuk = np.linalg.norm(a[8] - b[8])
        jempol = np.linalg.norm(a[4] - b[4])
        beda_tinggi = (a[4][1] + b[4][1] - a[8][1] - b[8][1]) / 2  # telunjuk di atas
        pergelangan = np.linalg.norm(a[0] - b[0])
        if (telunjuk < 0.8 * s and jempol < 0.8 * s
                and beda_tinggi > 0.35 * s and pergelangan > 1.2 * s):
            pusat.append((a[4] + b[4] + a[8] + b[8]) / 4)
            terpakai |= {i, j}
    return pusat


def baca_gestur(hasil, lebar, tinggi):
    """Hasil: (nama efek atau None, daftar posisi asal efek 0..1, teks status)."""
    ukuran = np.array([lebar, tinggi])
    tangan = [np.array([(p.x, p.y) for p in t]) * ukuran for t in hasil.hand_landmarks]

    def tangan_dengan(kategori):
        return [i for i, g in enumerate(hasil.gestures)
                if g and g[0].category_name == kategori and g[0].score >= 0.5]

    jempol = len(tangan_dengan("Thumb_Up"))
    bawah = tangan_dengan("Thumb_Down")
    metal = sum(tangan_metal(np.array([(p.x, p.y, p.z) for p in t]))
                for t in hasil.hand_world_landmarks)
    hati = pasangan_hati(tangan)
    asal = []
    if hati:
        nama, asal = "hati", hati
    elif jempol >= 2:
        nama = "kembang_api"
    elif len(bawah) >= 2:  # awan muncul di tengah-tengah kedua tangan
        nama, asal = "hujan", [np.mean([tangan[i][0] for i in bawah], axis=0)]
    elif metal >= 2:
        nama = "laser"
    else:
        nama = None
    status = (f"tangan:{len(tangan)} jempol:{jempol} bawah:{len(bawah)} "
              f"metal:{metal} love:{len(hati)}")
    return nama, [(p[0] / lebar, p[1] / tinggi) for p in asal], status


class Pemicu:
    """Efek keluar kalau gestur ditahan sebentar. Lepas dulu untuk mengulang."""

    def __init__(self, tahan=0.6, toleransi=0.25):
        self.tahan, self.toleransi = tahan, toleransi
        self.kandidat = None
        self.sejak = self.terlihat = 0.0
        self.sudah = False

    def update(self, nama, t, sibuk):
        if nama is None and t - self.terlihat < self.toleransi:
            return None  # abaikan deteksi yang hilang sekejap
        if nama != self.kandidat:
            self.kandidat, self.sejak, self.sudah = nama, t, False
        if nama is None:
            return None
        self.terlihat = t
        if sibuk or self.sudah or t - self.sejak < self.tahan:
            return None
        self.sudah = True
        return nama


# ---------------------------------------------------------------- alat gambar

def pendar(cahaya, kuat):
    """Tambahkan glow pada lapisan cahaya."""
    h, w = cahaya.shape[:2]
    buram = cv2.resize(cahaya, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    buram = cv2.GaussianBlur(buram, (0, 0), 3)
    return cv2.addWeighted(cahaya, 1.0, cv2.resize(buram, (w, h)), kuat, 0)


def taruh_di_belakang(frame, cahaya, latar):
    """Tambahkan cahaya hanya di area latar, jadi terlihat di belakang orang."""
    cahaya = cv2.resize(cahaya, (frame.shape[1], frame.shape[0]))
    if latar is not None:
        cahaya = cv2.multiply(cahaya, latar, scale=1 / 255)
    return cv2.add(frame, cahaya)


class Efek:
    durasi = 5.0
    butuh_masker = False

    def __init__(self, t):
        self.mulai = t

    def aktif(self, t):
        return t - self.mulai < self.durasi

    def kekuatan(self, u, masuk=0.8, keluar=0.8):
        """0..1, naik pelan di awal dan turun pelan di akhir."""
        return float(np.clip(min(u / masuk, (self.durasi - u) / keluar), 0, 1))


# ---------------------------------------------------------------- kembang api

class KembangApi(Efek):
    durasi = 4.6
    butuh_masker = True
    # warna BGR
    PUTIH, EMAS, TOSKA = (225, 240, 255), (60, 195, 255), (180, 235, 70)
    UNGU, HIJAU = (235, 80, 230), (90, 255, 160)
    # (detik, x, y, radius, warna, jumlah percikan)
    JADWAL = [
        (0.10, 0.34, 0.36, 0.09, PUTIH, 220), (0.40, 0.76, 0.24, 0.15, PUTIH, 350),
        (0.75, 0.79, 0.27, 0.34, EMAS, 900), (1.10, 0.68, 0.38, 0.27, TOSKA, 700),
        (1.50, 0.22, 0.32, 0.26, UNGU, 600), (1.90, 0.25, 0.22, 0.33, EMAS, 800),
        (2.30, 0.82, 0.40, 0.25, HIJAU, 600), (2.60, 0.14, 0.42, 0.21, TOSKA, 450),
    ]

    def __init__(self, t):
        super().__init__(t)
        rng = np.random.default_rng()
        self.ledakan = []
        for waktu, x, y, r, warna, n in self.JADWAL:
            sudut = rng.uniform(0, 2 * np.pi, n)
            jarak = r * rng.uniform(0, 1, n) ** 0.55
            arah = np.stack([np.cos(sudut), np.sin(sudut)], 1) * jarak[:, None]
            self.ledakan.append((waktu, np.array([x, y]), r, np.array(warna), arah,
                                 rng.uniform(1.1, 2.0, n), rng.uniform(0, 7, n)))

    def render(self, frame, t, latar):
        u = t - self.mulai
        h, w = frame.shape[0] // 2, frame.shape[1] // 2
        cahaya = np.zeros((h, w, 3), np.uint8)
        for waktu, pusat, r, warna, arah, umur, fase in self.ledakan:
            a = u - waktu
            if not 0 <= a < 2.0:
                continue
            c = pusat * (w, h)
            if a < 0.18:  # kilatan awal
                cv2.circle(cahaya, (int(c[0]), int(c[1])), int(2 + r * h * a),
                           [int(v) for v in warna * (1 - a / 0.18)], -1, cv2.LINE_AA)
            terang = np.clip(1 - (a / umur) ** 2, 0, 1) * (0.75 + 0.25 * np.sin(20 * a + fase))
            for mundur, redup in ((0.09, 0.4), (0.045, 0.65), (0.0, 1.0)):  # ekor
                am = max(a - mundur, 0)
                pos = c + arah * h * (1 - math.exp(-4 * am))
                pos[:, 1] += 0.06 * h * am * am  # gravitasi
                x, y = pos.astype(int).T
                ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (terang > 0.05)
                cahaya[y[ok], x[ok]] = (warna * (terang[ok] * redup)[:, None]).astype(np.uint8)
        cahaya = cv2.dilate(cahaya, np.ones((2, 2), np.uint8))
        gelap = 1 - 0.5 * self.kekuatan(u, 1.0, 1.0)
        frame = cv2.convertScaleAbs(frame, alpha=gelap)
        return taruh_di_belakang(frame, pendar(cahaya, 1.6), latar)


# ---------------------------------------------------------------- hati

def sprite_hati(sisi):
    """Gambar hati merah berkilau + glow. Hasil float32 BGRA (premultiplied)."""
    t = np.linspace(0, 2 * np.pi, 200)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    skala = sisi * 0.62 / 34
    titik = np.stack([sisi / 2 + x * skala, sisi * 0.48 - y * skala], 1).astype(np.int32)
    bentuk = np.zeros((sisi, sisi), np.uint8)
    cv2.fillPoly(bentuk, [titik], 255, cv2.LINE_AA)

    turun = np.clip((np.arange(sisi) / sisi - 0.2) / 0.6, 0, 1)[:, None, None]
    warna = (np.array([75, 70, 255.0]) * (1 - turun) + np.array([30, 20, 225.0]) * turun)
    warna = np.repeat(warna, sisi, axis=1)
    kilau = np.zeros((sisi, sisi), np.uint8)
    cv2.ellipse(kilau, (int(sisi * 0.37), int(sisi * 0.37)), (sisi // 11, sisi // 17),
                -35, 0, 360, 255, -1)
    kilau = cv2.GaussianBlur(kilau, (0, 0), sisi * 0.035)[:, :, None] / 255 * 0.6
    warna = warna * (1 - kilau) + np.array([180, 180, 255.0]) * kilau

    a = bentuk[:, :, None] / 255
    glow = cv2.GaussianBlur(bentuk, (0, 0), sisi * 0.055)[:, :, None] / 255 * 0.85
    glow = glow * (1 - a)
    bgr = warna * a + np.array([45, 35, 255.0]) * glow
    return np.dstack([bgr, (a + glow) * 255]).astype(np.float32)


class Hati(Efek):
    durasi = 4.5

    def __init__(self, t, asal, sprite):
        super().__init__(t)
        self.sprite = sprite
        self.hati = []
        for ax, ay in asal:
            for i in range(10):
                self.hati.append(dict(
                    muncul=i * 0.15 + random.uniform(0, 0.1),
                    x=ax + random.uniform(-0.03, 0.03), y=ay,
                    vx=random.uniform(-0.17, 0.17), vy=-random.uniform(0.2, 0.42),
                    besar=random.uniform(0.13, 0.27), miring=random.uniform(-20, 20),
                    putar=random.uniform(1.0, 3.5), fase=random.uniform(0, 6)))

    def render(self, frame, t, latar):
        u = t - self.mulai
        th, tw = frame.shape[:2]
        keluar = frame.copy()
        tembus = float(np.clip((self.durasi - u) / 0.7, 0, 1))
        for p in self.hati:
            a = u - p["muncul"]
            if a < 0:
                continue
            sisi = p["besar"] * th * min(1.0, 0.25 + 0.9 * a)
            cx = p["x"] * tw + (p["vx"] * a + 0.015 * math.sin(3 * a + p["fase"])) * th
            cy = p["y"] * th + p["vy"] * a * th
            kotak = int(sisi * 1.25) + 2
            x0, y0 = int(cx - kotak / 2), int(cy - kotak / 2)
            x1, y1 = max(x0, 0), max(y0, 0)
            x2, y2 = min(x0 + kotak, tw), min(y0 + kotak, th)
            if x1 >= x2 or y1 >= y2:
                continue
            asal = self.sprite[0] if sisi > 100 else self.sprite[1]
            n = asal.shape[0]
            pipih = 0.3 + 0.7 * abs(math.cos(p["putar"] * a))  # kesan berputar 3D
            m = cv2.getRotationMatrix2D((n / 2, n / 2), p["miring"], 1.0)
            m = np.vstack([m, [0, 0, 1]])
            skala = np.array([[sisi * pipih / n, 0, cx - x1 - sisi * pipih / 2],
                              [0, sisi / n, cy - y1 - sisi / 2],
                              [0, 0, 1]])
            potong = cv2.warpAffine(asal, (skala @ m)[:2], (x2 - x1, y2 - y1),
                                    flags=cv2.INTER_LINEAR)
            area = keluar[y1:y2, x1:x2]
            sisa = 1 - potong[:, :, 3:] / 255 * tembus
            area[:] = np.clip(potong[:, :, :3] * tembus + area * sisa, 0, 255).astype(np.uint8)
        return keluar


# ---------------------------------------------------------------- laser

class Laser(Efek):
    durasi = 6.5
    butuh_masker = True
    WAKTU = [0.0, 1.4, 2.2, 3.0, 3.8, 4.8, 6.5]
    RONA = [285, 325, 362, 390, 418, 475, 560]  # ungu, pink, merah, oranye, kuning, hijau, biru
    ASAL = (0.5, 0.62)

    def __init__(self, t):
        super().__init__(t)
        self.sinar = [(sudut, random.uniform(6, 16), random.uniform(0.8, 1.8),
                       random.uniform(0, 6)) for sudut in np.linspace(-78, 78, 8)]
        self.peta = None

    def render(self, frame, t, latar):
        u = t - self.mulai
        k = self.kekuatan(u)
        th, tw = frame.shape[:2]
        h, w = th // 2, tw // 2
        rona = np.interp(u, self.WAKTU, self.RONA) % 360
        warna = cv2.cvtColor(np.uint8([[[rona / 2, 230, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
        warna = warna.astype(float)
        sx, sy = int(self.ASAL[0] * w), int(self.ASAL[1] * h)

        if self.peta is None:  # cahaya melingkar, cukup dihitung sekali
            yy, xx = np.mgrid[0:h, 0:w]
            d2 = ((xx - sx) ** 2 + (yy - sy) ** 2) / h ** 2
            self.peta = ((np.exp(-d2 * 3.5) * 255).astype(np.uint8),
                         (np.exp(-d2 * 90) * 255).astype(np.uint8))
        lebar_peta, inti = self.peta
        cahaya = cv2.merge([cv2.convertScaleAbs(lebar_peta, alpha=c / 255 * 0.55 * k)
                            for c in warna])
        terang = warna * 0.5 + 127
        cahaya = cv2.add(cahaya, cv2.merge(
            [cv2.convertScaleAbs(inti, alpha=c / 255 * k) for c in terang]))

        ks = k * float(np.clip((u - 0.7) / 0.6, 0, 1))  # sinar muncul belakangan
        if ks > 0:
            lembar = np.zeros_like(cahaya)
            garis = np.zeros_like(cahaya)
            jauh = 2 * (w + h)
            for dasar, ayun, laju, fase in self.sinar:
                sudut = dasar + ayun * math.sin(laju * u * 2 + fase)
                ujung = [(int(sx + jauh * math.sin(math.radians(s))),
                          int(sy - jauh * math.cos(math.radians(s))))
                         for s in (sudut, sudut - 2.5, sudut + 2.5)]
                cv2.fillConvexPoly(lembar, np.array([(sx, sy), ujung[1], ujung[2]], np.int32),
                                   [int(c * 0.22 * ks) for c in warna], cv2.LINE_AA)
                cv2.line(garis, (sx, sy), ujung[0], [int(c * ks) for c in warna],
                         2, cv2.LINE_AA)
            cahaya = cv2.add(cahaya, cv2.add(lembar, pendar(garis, 1.8)))

        semburat = np.full_like(frame, warna.astype(np.uint8))
        frame = cv2.addWeighted(frame, 1 - 0.5 * k, semburat, 0.07 * k, 0)
        return taruh_di_belakang(frame, cahaya, latar)


# ---------------------------------------------------------------- awan & hujan

def derau(lebar, tinggi, sel, rng):
    """Noise lembut bertingkat 0..1, untuk tekstur awan."""
    total = np.zeros((tinggi, lebar), np.float32)
    for i, k in enumerate((1, 2, 4, 8)):
        kecil = rng.random((sel * k * tinggi // lebar + 2, sel * k + 2), np.float32)
        total += cv2.resize(kecil, (lebar, tinggi), interpolation=cv2.INTER_CUBIC) * 0.5 ** i
    return np.clip(total / 1.875, 0, 1)


def sprite_awan(lebar, tinggi, rng):
    """Awan gelap bergumpal. Hasil uint8: warna (premultiplied) dan alpha 3 kanal."""
    w, h = lebar // 2, tinggi // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    warna = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    gelap, terang = np.array([62, 55, 52.0]), np.array([158, 148, 142.0])  # BGR
    # (x, y, radius terhadap tinggi), digambar dari belakang ke depan
    gumpalan = [(0.30, 0.36, 0.27), (0.50, 0.30, 0.31), (0.70, 0.37, 0.27),
                (0.17, 0.52, 0.22), (0.83, 0.53, 0.22), (0.39, 0.48, 0.30),
                (0.61, 0.49, 0.30), (0.27, 0.60, 0.22), (0.50, 0.62, 0.24),
                (0.73, 0.60, 0.22)]
    for px, py, r in gumpalan:
        cx, cy, rad = px * w, py * h, r * h
        jarak = np.sqrt(((xx - cx) / 1.25) ** 2 + (yy - cy) ** 2) / rad
        a = np.clip((1 - jarak) / 0.45, 0, 1)
        t = np.clip(0.45 - (yy - cy) / (1.6 * rad), 0, 1)[:, :, None]  # atas terang
        warna = (gelap + (terang - gelap) * t) * a[:, :, None] + warna * (1 - a[:, :, None])
        alpha = a + alpha * (1 - a)
    # geser piksel secara acak supaya tepinya berserabut
    geser = 0.16 * h
    peta_x = xx + (derau(w, h, 6, rng) - 0.5) * geser * 2
    peta_y = yy + (derau(w, h, 6, rng) - 0.5) * geser * 2
    warna = cv2.remap(warna, peta_x, peta_y, cv2.INTER_LINEAR)
    alpha = cv2.remap(alpha, peta_x, peta_y, cv2.INTER_LINEAR)
    warna *= (0.78 + 0.44 * derau(w, h, 9, rng))[:, :, None]
    warna = cv2.GaussianBlur(warna, (0, 0), 1.5)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 2.5)
    warna = np.minimum(warna, alpha[:, :, None] * 255)
    ukuran = (lebar, tinggi)
    return (cv2.resize(warna.astype(np.uint8), ukuran),
            cv2.resize(cv2.merge([(alpha * 255).astype(np.uint8)] * 3), ukuran))


def tekstur_hujan(w, h, jumlah, rng):
    """Garis-garis hujan yang bisa digulung vertikal tanpa sambungan."""
    kanvas = np.zeros((h, w), np.uint8)
    for _ in range(jumlah):
        x, y = int(rng.integers(w)), int(rng.integers(h))
        panjang = int(h * rng.uniform(0.2, 0.55))
        nilai, tebal = int(rng.integers(100, 250)), int(rng.integers(1, 3))
        for atas in (y, y - h):
            cv2.line(kanvas, (x, atas), (x, atas + panjang), nilai, tebal)
    dobel = cv2.blur(np.vstack([kanvas] * 3), (3, 35))  # lembut, ujungnya memudar
    return dobel[h:2 * h]


class Hujan(Efek):
    durasi = 5.5

    def __init__(self, t, x, lebar, tinggi):
        super().__init__(t)
        rng = np.random.default_rng()
        self.ukuran = (lebar, tinggi)
        self.x = float(np.clip(x, 0.3, 0.7)) * lebar
        self.awan = sprite_awan(int(lebar * 0.62), int(tinggi * 0.40), rng)

        # area hujan: dari bagian bawah awan sampai dasar layar
        self.atas = int(tinggi * 0.20)
        rw, rh = int(lebar * 0.50), tinggi - self.atas
        self.kiri = int(self.x - rw / 2)
        w, h = rw // 2, rh // 2
        tepi = np.clip((1 - np.abs(np.linspace(-1, 1, w))) / 0.35, 0, 1)
        self.lapisan = []
        for jumlah, laju, kuat in ((w // 2, 1.5, 0.65), (w // 3, 2.4, 1.0)):
            tex = (tekstur_hujan(w, h, jumlah, rng) * (tepi * kuat)).astype(np.uint8)
            self.lapisan.append((np.vstack([tex, tex]), laju))
        kolom = (np.arange(lebar) - self.x) / (lebar * 0.24)
        self.bayang = np.repeat((np.exp(-kolom ** 2) * 255).astype(np.uint8)[None, :],
                                tinggi, axis=0)

    def _gelapkan(self, frame, k):
        peta = cv2.convertScaleAbs(self.bayang, alpha=-0.26 * k, beta=255 * (1 - 0.18 * k))
        return cv2.multiply(frame, cv2.cvtColor(peta, cv2.COLOR_GRAY2BGR), scale=1 / 255)

    def _hujan(self, frame, u):
        h, w = self.lapisan[0][0].shape[0] // 2, self.lapisan[0][0].shape[1]
        depan = (u - 0.55) / 0.5                   # ujung bawah hujan turun
        ekor = (u - (self.durasi - 1.6)) / 0.9     # hujan berhenti dari atas
        if depan <= 0 or ekor >= 1:
            return
        gabung = None
        for tex, laju in self.lapisan:
            turun = int(u * laju * h) % h
            potong = tex[h - turun:2 * h - turun]
            gabung = potong if gabung is None else cv2.max(gabung, potong)
        y = np.linspace(0, 1, h)
        profil = (np.clip(y / 0.12, 0, 1) * np.clip((depan * 1.2 - y) / 0.2, 0, 1)
                  * np.clip((y - ekor * 1.2 + 0.2) / 0.2, 0, 1))
        peta = np.repeat((profil * 255).astype(np.uint8)[:, None], w, axis=1)
        a = cv2.multiply(gabung, peta, scale=1 / 255)

        th, tw = frame.shape[:2]
        a = cv2.resize(a, (w * 2, th - self.atas))
        x1, x2 = max(self.kiri, 0), min(self.kiri + w * 2, tw)
        a = cv2.cvtColor(a[:, x1 - self.kiri:x2 - self.kiri], cv2.COLOR_GRAY2BGR)
        area = frame[self.atas:, x1:x2]
        warna = cv2.multiply(a, (192, 183, 176, 0), scale=1 / 255)
        sisa = cv2.multiply(area, 255 - a, scale=1 / 255)
        area[:] = cv2.add(sisa, warna)

    def _awan(self, frame, u):
        k = self.kekuatan(u, 0.6, 0.9)
        warna, alpha = self.awan
        h, w = alpha.shape[:2]
        th, tw = frame.shape[:2]
        x = int(self.x - w / 2 + math.sin(u * 0.9) * tw * 0.012)  # melayang pelan
        y = int(-0.04 * th - (1 - min(u / 0.6, 1)) * 0.08 * th)    # turun saat muncul
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, tw), min(y + h, th)
        potong = (slice(y1 - y, y2 - y), slice(x1 - x, x2 - x))
        area = frame[y1:y2, x1:x2]
        a = cv2.convertScaleAbs(alpha[potong], alpha=k)
        sisa = cv2.multiply(area, 255 - a, scale=1 / 255)
        area[:] = cv2.add(sisa, cv2.convertScaleAbs(warna[potong], alpha=k))

    def render(self, frame, t, latar):
        u = t - self.mulai
        keluar = self._gelapkan(frame, self.kekuatan(u, 0.9, 0.9))
        self._hujan(keluar, u)
        self._awan(keluar, u)  # awan menutupi pangkal hujan
        return keluar


# ---------------------------------------------------------------- model & kamera

def ambil_model(info):
    nama, url = info
    path = FOLDER / nama
    if not path.exists():
        print(f"Mengunduh {nama} (sekali saja)...")
        sementara = path.with_name(nama + ".part")
        try:
            urllib.request.urlretrieve(url, sementara)
            sementara.replace(path)
        except OSError as e:
            sys.exit(f"Gagal mengunduh: {e}\nUnduh manual lewat browser:\n{url}\n"
                     f"lalu simpan sebagai: {path}")
    # dibaca sebagai bytes supaya aman kalau path folder berisi karakter aneh
    return mp.tasks.BaseOptions(model_asset_buffer=path.read_bytes())


def buat_pengenal():
    return mp.tasks.vision.GestureRecognizer.create_from_options(
        mp.tasks.vision.GestureRecognizerOptions(
            base_options=ambil_model(MODEL_GESTUR),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=4))  # cukup untuk dua orang


class PemisahOrang:
    """Memisahkan orang dari latar belakang."""

    def __init__(self):
        self.model = mp.tasks.vision.ImageSegmenter.create_from_options(
            mp.tasks.vision.ImageSegmenterOptions(
                base_options=ambil_model(MODEL_ORANG),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False))
        self.lalu = None

    def latar(self, gambar, ts, ukuran):
        hasil = self.model.segment_for_video(gambar, ts)
        m = np.squeeze(hasil.confidence_masks[-1].numpy_view()).astype(np.float32)
        if self.lalu is not None and self.lalu.shape == m.shape:
            m = 0.7 * m + 0.3 * self.lalu  # haluskan antar frame
        self.lalu = m
        latar = ((1 - np.clip((m - 0.3) / 0.4, 0, 1)) * 255).astype(np.uint8)
        latar = cv2.GaussianBlur(cv2.resize(latar, ukuran), (7, 7), 0)
        return cv2.cvtColor(latar, cv2.COLOR_GRAY2BGR)

    def close(self):
        self.model.close()


def buka_kamera_virtual(lebar, tinggi):
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(width=lebar, height=tinggi, fps=30,
                                  fmt=pyvirtualcam.PixelFormat.BGR)
        print(f"Kamera virtual aktif: {cam.device}")
        return cam
    except Exception as e:  # modul/driver belum ada atau sedang dipakai
        print(f"Kamera virtual tidak aktif ({e}). Jalan mode preview saja.")
        return None


def main():
    p = argparse.ArgumentParser(description="Reaction filter untuk video call")
    p.add_argument("--kamera", type=int, default=0, help="nomor webcam (0, 1, ...)")
    p.add_argument("--lebar", type=int, default=1280)
    p.add_argument("--tinggi", type=int, default=720)
    p.add_argument("--preview", action="store_true", help="tanpa kamera virtual")
    args = p.parse_args()

    kamera = cv2.VideoCapture(args.kamera)
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, args.lebar)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.tinggi)
    ok, frame = kamera.read()
    if not ok:
        sys.exit("Webcam tidak bisa dibuka. Tutup aplikasi lain yang memakainya, "
                 "cek izin kamera, atau coba --kamera 1")
    tinggi, lebar = frame.shape[:2]

    pengenal = buat_pengenal()
    pemisah = PemisahOrang()
    hati = (sprite_hati(256), sprite_hati(128))
    pemicu = Pemicu()
    efek = None
    vcam = None if args.preview else buka_kamera_virtual(lebar, tinggi)

    def buat_efek(nama, t, asal):
        if nama == "hati":
            return Hati(t, asal or [(0.5, 0.8)], hati)
        if nama == "hujan":
            return Hujan(t, asal[0][0] if asal else 0.5, lebar, tinggi)
        return KembangApi(t) if nama == "kembang_api" else Laser(t)

    awal = lalu = time.monotonic()
    ts_lalu, fps = -1, 0.0
    try:
        while ok:
            t = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(t - lalu, 1e-3)
            lalu = t
            ts = max(int((t - awal) * 1000), ts_lalu + 1)  # harus naik terus
            ts_lalu = ts

            gambar = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            nama, asal, status = baca_gestur(
                pengenal.recognize_for_video(gambar, ts), lebar, tinggi)

            if efek and not efek.aktif(t):
                efek = None
            baru = pemicu.update(nama, t, efek is not None)
            if baru:
                efek = buat_efek(baru, t, asal)

            keluar = frame
            if efek:
                latar = None
                if efek.butuh_masker:
                    latar = pemisah.latar(gambar, ts, (lebar, tinggi))
                keluar = efek.render(frame, t, latar)
            if vcam:
                vcam.send(keluar)  # untuk lawan bicara: tidak dicermin

            preview = cv2.flip(keluar, 1)  # untuk kita: seperti ngaca
            ##cv2.putText(preview, f"{status}  fps:{fps:.0f}", (15, 30),
                        ##cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Reaction Effect v0.5", preview)

            tombol = cv2.waitKey(1) & 0xFF
            if tombol in (ord("q"), 27):
                break
            manual = {ord("1"): "kembang_api", ord("2"): "hati",
                      ord("3"): "laser", ord("4"): "hujan"}
            if tombol in manual:
                efek = buat_efek(manual[tombol], time.monotonic(), asal)

            ok, frame = kamera.read()
    except KeyboardInterrupt:
        pass
    finally:
        kamera.release()
        pengenal.close()
        pemisah.close()
        if vcam:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
