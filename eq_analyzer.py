"""
EQ Analyzer - analiza charakterystyki częstotliwościowej utworu i propozycja korekcji.

Wymagania:  pip install numpy scipy matplotlib soundfile sounddevice
Uruchomienie: python eq_analyzer.py
Formaty: WAV, FLAC, OGG, MP3 (przez libsndfile w pakiecie soundfile)
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import soundfile as sf
from scipy import signal
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import sounddevice as sd
except Exception:  # brak biblioteki lub sterownika audio
    sd = None

# Presety docelowej krzywej: nachylenie w dB/oktawę względem szumu różowego
PRESETS = {
    "Uniwersalna muzyka (-1.5 dB/okt.)": -1.5,
    "Neutralna / szum różowy (0 dB/okt.)": 0.0,
    "Jasna, otwarta (-0.5 dB/okt.)": -0.5,
    "Ciepła (-2.5 dB/okt.)": -2.5,
}


# ----------------------------------------------------------------- DSP
def load_audio(path):
    data, sr = sf.read(path, always_2d=True, dtype="float64")
    return data, sr


def third_octave_levels(mono, sr):
    """Uśredniony w czasie poziom (dB) w pasmach 1/3 oktawy."""
    f, p = signal.welch(mono, sr, window="hann", nperseg=32768, noverlap=16384)
    df = f[1] - f[0]
    centers = 1000.0 * 2.0 ** (np.arange(-17, 14) / 3.0)  # ~20 Hz .. ~20 kHz
    centers = centers[(centers >= 25) & (centers <= min(16000, 0.45 * sr))]
    levels = []
    for fc in centers:
        lo, hi = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        m = (f >= lo) & (f < hi)
        if m.sum() >= 1:
            power = p[m].sum() * df
        else:
            power = np.interp(fc, f, p) * (hi - lo)
        levels.append(10 * np.log10(power + 1e-20))
    return centers, np.array(levels)


def peaking_coeffs(fc, gain_db, q, sr):
    """Filtr peaking EQ (RBJ cookbook)."""
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * fc / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    b = np.array([1 + alpha * a_, -2 * cw, 1 - alpha * a_])
    a = np.array([1 + alpha / a_, -2 * cw, 1 - alpha / a_])
    return b / a[0], a / a[0]


def band_response_db(freqs, fc, gain_db, q, sr):
    b, a = peaking_coeffs(fc, gain_db, q, sr)
    _, h = signal.freqz(b, a, worN=freqs, fs=sr)
    return 20 * np.log10(np.abs(h) + 1e-12)


def compute_difference(centers, measured, target):
    """Różnica target - measured, wyrównana poziomem w zakresie 100 Hz - 8 kHz."""
    mask = (centers >= 100) & (centers <= 8000)
    offset = np.median(target[mask] - measured[mask])
    diff = target - measured - offset
    padded = np.pad(diff, 1, mode="edge")
    return np.convolve(padded, np.ones(3) / 3, mode="valid")


def suggest_bands(centers, diff, sr, n_bands=6, strength=0.8, q=1.4,
                  max_gain=6.0, min_gain=0.8):
    """Zachłanne dopasowanie filtrów peaking do krzywej różnicowej."""
    residual = diff.copy()
    bands = []
    used = set()
    for _ in range(n_bands):
        masked = np.abs(residual).copy()
        masked[list(used)] = 0  # nie stawiaj dwóch filtrów w tym samym miejscu
        idx = int(np.argmax(masked))
        used.add(idx)
        gain = float(np.clip(residual[idx] * strength, -max_gain, max_gain))
        if abs(gain) < min_gain:
            break
        fc = float(centers[idx])
        bands.append((fc, gain, q))
        residual = residual - band_response_db(centers, fc, gain, q, sr)
    bands.sort(key=lambda x: x[0])
    return bands


def total_curve(freqs, bands, sr):
    curve = np.zeros_like(freqs, dtype=float)
    for fc, g, q in bands:
        curve += band_response_db(freqs, fc, g, q, sr)
    return curve


def apply_eq(data, sr, bands):
    out = data.copy()
    for fc, g, q in bands:
        b, a = peaking_coeffs(fc, g, q, sr)
        sos = np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]])
        out = signal.sosfilt(sos, out, axis=0)
    peak = np.max(np.abs(out))
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def describe(fc, g):
    action = "podnieś" if g > 0 else "obniż"
    if fc < 120:
        zone = "bas / sub"
    elif fc < 500:
        zone = "dół / ciepło"
    elif fc < 2000:
        zone = "średnie"
    elif fc < 6000:
        zone = "górny środek / obecność"
    else:
        zone = "góra / powietrze"
    return f"{action} ({zone})"


# ----------------------------------------------------------------- GUI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EQ Analyzer - analiza i korekcja charakterystyki")
        self.geometry("1100x760")

        self.data = None
        self.sr = None
        self.path = None
        self.ref_levels = None
        self.ref_name = None
        self.bands = []

        # odtwarzanie
        self.play_data = None   # oryginał (max 2 kanały, float32)
        self.proc = None        # po korekcji
        self.gain_b = 1.0       # wyrównanie głośności wersji B
        self.pos = 0
        self.playing = False
        self.finished = False
        self.seeking = False
        self.stream = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._tick)

    def _build_ui(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")

        ttk.Button(top, text="Otwórz utwór…", command=self.open_file).grid(row=0, column=0, padx=4)
        ttk.Button(top, text="Utwór referencyjny…", command=self.open_ref).grid(row=0, column=1, padx=4)
        ttk.Button(top, text="Wyczyść ref.", command=self.clear_ref).grid(row=0, column=2, padx=4)
        self.lbl = ttk.Label(top, text="Nie wczytano pliku")
        self.lbl.grid(row=0, column=3, padx=10, sticky="w")

        opts = ttk.Frame(self, padding=(8, 0))
        opts.pack(fill="x")
        ttk.Label(opts, text="Krzywa docelowa:").grid(row=0, column=0, padx=4)
        self.preset = ttk.Combobox(opts, values=list(PRESETS), state="readonly", width=34)
        self.preset.current(0)
        self.preset.grid(row=0, column=1, padx=4)

        ttk.Label(opts, text="Liczba pasm:").grid(row=0, column=2, padx=(14, 4))
        self.n_bands = tk.IntVar(value=6)
        ttk.Spinbox(opts, from_=1, to=10, width=4, textvariable=self.n_bands).grid(row=0, column=3)

        ttk.Label(opts, text="Siła korekcji [%]:").grid(row=0, column=4, padx=(14, 4))
        self.strength = tk.IntVar(value=80)
        ttk.Scale(opts, from_=10, to=100, variable=self.strength, length=130,
                  command=lambda v: self.strength.set(int(float(v)))).grid(row=0, column=5)
        ttk.Label(opts, textvariable=self.strength, width=4).grid(row=0, column=6)

        ttk.Label(opts, text="Q:").grid(row=0, column=7, padx=(14, 4))
        self.q = tk.DoubleVar(value=1.4)
        ttk.Spinbox(opts, from_=0.5, to=4.0, increment=0.1, width=5, textvariable=self.q).grid(row=0, column=8)

        ttk.Button(opts, text="Analizuj", command=self.analyze).grid(row=0, column=9, padx=14)
        ttk.Button(opts, text="Zapisz po korekcji (WAV)…", command=self.export).grid(row=0, column=10)

        pb = ttk.LabelFrame(self, text="Odsłuch A/B", padding=6)
        pb.pack(fill="x", padx=8, pady=(6, 0))
        self.btn_play = ttk.Button(pb, text="▶ Odtwarzaj", width=14, command=self.toggle_play)
        self.btn_play.grid(row=0, column=0, padx=4)
        ttk.Button(pb, text="■ Stop", width=8, command=self.stop_play).grid(row=0, column=1, padx=4)

        self.ab_var = tk.StringVar(value="A")
        ttk.Radiobutton(pb, text="A: przed korekcją", variable=self.ab_var, value="A").grid(row=0, column=2, padx=(14, 4))
        ttk.Radiobutton(pb, text="B: po korekcji", variable=self.ab_var, value="B").grid(row=0, column=3, padx=4)

        self.match_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(pb, text="Wyrównaj głośność A/B", variable=self.match_var,
                        command=self._update_gain).grid(row=0, column=4, padx=14)

        self.seek_var = tk.DoubleVar(value=0)
        self.seek = ttk.Scale(pb, from_=0, to=1000, variable=self.seek_var, length=260)
        self.seek.grid(row=0, column=5, padx=4)
        self.seek.bind("<ButtonPress-1>", lambda e: setattr(self, "seeking", True))
        self.seek.bind("<ButtonRelease-1>", self._seek_release)
        self.time_lbl = ttk.Label(pb, text="0:00 / 0:00", width=12)
        self.time_lbl.grid(row=0, column=6, padx=4)
        if sd is None:
            self.btn_play.state(["disabled"])
            ttk.Label(pb, text="(brak biblioteki sounddevice - odsłuch wyłączony)").grid(row=1, column=0, columnspan=7, sticky="w")

        self.fig = Figure(figsize=(10, 5), dpi=100)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212, sharex=self.ax1)
        self.fig.tight_layout(pad=2.0)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)

        cols = ("nr", "freq", "gain", "q", "opis")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=7)
        for c, t, w in zip(cols, ("#", "Częstotliwość [Hz]", "Wzmocnienie [dB]", "Q", "Zalecenie"),
                           (40, 150, 150, 60, 300)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="x", padx=8, pady=(0, 8))

    # ---- akcje
    def open_file(self):
        p = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.flac *.ogg *.mp3"), ("Wszystkie", "*.*")])
        if not p:
            return
        try:
            self.data, self.sr = load_audio(p)
        except Exception as e:
            messagebox.showerror("Błąd", f"Nie można wczytać pliku:\n{e}")
            return
        self.stop_play()
        self.pos = 0
        self.play_data = np.ascontiguousarray(self.data[:, :2], dtype=np.float32)
        self.proc = None
        self.path = p
        dur = len(self.data) / self.sr
        self.lbl.config(text=f"{p.split(chr(92))[-1]}  |  {self.sr} Hz  |  {dur:.0f} s")
        self.analyze()

    def open_ref(self):
        p = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.flac *.ogg *.mp3"), ("Wszystkie", "*.*")])
        if not p:
            return
        try:
            d, sr = load_audio(p)
            _, self.ref_levels = third_octave_levels(d.mean(axis=1), sr)
            self.ref_name = p.split("/")[-1].split("\\")[-1]
            self.ref_sr = sr
        except Exception as e:
            messagebox.showerror("Błąd", f"Nie można wczytać referencji:\n{e}")
            return
        if self.data is not None:
            self.analyze()

    def clear_ref(self):
        self.ref_levels = None
        self.ref_name = None
        if self.data is not None:
            self.analyze()

    def analyze(self):
        if self.data is None:
            messagebox.showinfo("Info", "Najpierw wczytaj utwór.")
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            mono = self.data.mean(axis=1)
            centers, measured = third_octave_levels(mono, self.sr)

            if self.ref_levels is not None and len(self.ref_levels) == len(centers):
                target = self.ref_levels
                tname = f"Referencja: {self.ref_name}"
            else:
                tilt = PRESETS[self.preset.get()]
                target = tilt * np.log2(centers / 1000.0)
                tname = self.preset.get()

            diff = compute_difference(centers, measured, target)
            self.bands = suggest_bands(
                centers, diff, self.sr, n_bands=int(self.n_bands.get()),
                strength=self.strength.get() / 100.0, q=float(self.q.get()))

            self._render_proc()
            self._plot(centers, measured, target, diff, tname)
            self._fill_table()
        finally:
            self.config(cursor="")

    def _plot(self, centers, measured, target, diff, tname):
        mask = (centers >= 100) & (centers <= 8000)
        off_m = np.median(measured[mask])
        off_t = np.median(target[mask])
        m = measured - off_m
        t = target - off_t

        freqs = np.geomspace(20, min(20000, 0.49 * self.sr), 600)
        curve = total_curve(freqs, self.bands, self.sr)

        self.ax1.clear()
        self.ax2.clear()
        self.ax1.semilogx(centers, m, "o-", label="Twój utwór (1/3 okt.)", color="#1f77b4")
        self.ax1.semilogx(centers, t, "--", label=tname, color="#2ca02c")
        self.ax1.set_ylabel("Poziom względny [dB]")
        self.ax1.set_title("Charakterystyka częstotliwościowa")
        self.ax1.grid(True, which="both", alpha=0.3)
        self.ax1.legend(loc="lower left", fontsize=8)

        self.ax2.semilogx(centers, diff, "o", color="#999999", label="Potrzebna korekta")
        self.ax2.semilogx(freqs, curve, "-", color="#d62728", lw=2, label="Proponowany EQ")
        for fc, g, q in self.bands:
            self.ax2.annotate(f"{fc:.0f} Hz\n{g:+.1f} dB", (fc, g), textcoords="offset points",
                              xytext=(0, 10 if g > 0 else -24), ha="center", fontsize=7)
        self.ax2.axhline(0, color="k", lw=0.6)
        self.ax2.set_xlabel("Częstotliwość [Hz]")
        self.ax2.set_ylabel("Korekta [dB]")
        self.ax2.set_xlim(20, 20000)
        self.ax2.grid(True, which="both", alpha=0.3)
        self.ax2.legend(loc="upper right", fontsize=8)
        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

    def _fill_table(self):
        self.tree.delete(*self.tree.get_children())
        if not self.bands:
            self.tree.insert("", "end", values=("-", "-", "-", "-", "Charakterystyka bliska docelowej - korekta zbędna"))
            return
        for i, (fc, g, q) in enumerate(self.bands, 1):
            self.tree.insert("", "end", values=(i, f"{fc:.0f}", f"{g:+.1f}", f"{q:.1f}", describe(fc, g)))

    # ---- odsłuch
    def _render_proc(self):
        if self.play_data is None:
            return
        if self.bands:
            out = apply_eq(self.play_data.astype(np.float64), self.sr, self.bands)
            self.proc = out.astype(np.float32)
        else:
            self.proc = self.play_data.copy()
        self._update_gain()

    def _update_gain(self):
        """Wyrównanie RMS wersji B do A, żeby nie oceniać po samej głośności."""
        self.gain_b = 1.0
        if self.proc is None or not self.match_var.get():
            return
        rms_a = np.sqrt(np.mean(self.play_data.astype(np.float64) ** 2)) + 1e-12
        rms_b = np.sqrt(np.mean(self.proc.astype(np.float64) ** 2)) + 1e-12
        peak_b = np.max(np.abs(self.proc)) + 1e-12
        self.gain_b = float(min(rms_a / rms_b, 0.99 / peak_b))

    def _callback(self, outdata, frames, time_info, status):
        use_b = self.ab_var.get() == "B" and self.proc is not None
        buf = self.proc if use_b else self.play_data
        g = self.gain_b if use_b else 1.0
        pos = self.pos
        chunk = buf[pos:pos + frames]
        n = len(chunk)
        outdata[:n] = chunk * g
        if n < frames:
            outdata[n:] = 0
            self.pos = len(buf)
            self.finished = True
            raise sd.CallbackStop
        self.pos = pos + n

    def toggle_play(self):
        if sd is None or self.play_data is None:
            messagebox.showinfo("Info", "Najpierw wczytaj utwór.")
            return
        if self.playing:
            self._close_stream()
            self.playing = False
            self.btn_play.config(text="▶ Odtwarzaj")
            return
        if self.pos >= len(self.play_data):
            self.pos = 0
        self.finished = False
        try:
            self.stream = sd.OutputStream(
                samplerate=self.sr, channels=self.play_data.shape[1],
                dtype="float32", callback=self._callback)
            self.stream.start()
        except Exception as e:
            messagebox.showerror("Błąd odtwarzania", str(e))
            self.stream = None
            return
        self.playing = True
        self.btn_play.config(text="⏸ Pauza")

    def stop_play(self):
        self._close_stream()
        self.playing = False
        self.pos = 0
        if hasattr(self, "btn_play"):
            self.btn_play.config(text="▶ Odtwarzaj")
            self.seek_var.set(0)

    def _close_stream(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def _seek_release(self, _event):
        if self.play_data is not None:
            self.pos = int(self.seek_var.get() / 1000.0 * len(self.play_data))
        self.seeking = False

    def _tick(self):
        if self.play_data is not None:
            total = len(self.play_data)
            if self.finished and self.playing:
                self.stop_play()
                self.finished = False
            if not self.seeking and total:
                self.seek_var.set(self.pos / total * 1000.0)
            fmt = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"
            self.time_lbl.config(text=f"{fmt(self.pos / self.sr)} / {fmt(total / self.sr)}")
        self.after(100, self._tick)

    def _on_close(self):
        self._close_stream()
        self.destroy()

    def export(self):
        if self.data is None or not self.bands:
            messagebox.showinfo("Info", "Brak danych lub korekcji do zastosowania.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV 24-bit", "*.wav")])
        if not p:
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            out = apply_eq(self.data, self.sr, self.bands)
            sf.write(p, out, self.sr, subtype="PCM_24")
            messagebox.showinfo("Gotowe", f"Zapisano:\n{p}")
        except Exception as e:
            messagebox.showerror("Błąd", str(e))
        finally:
            self.config(cursor="")


if __name__ == "__main__":
    App().mainloop()
