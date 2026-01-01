import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from pathlib import Path

work_dir = Path(__file__).parent.parent
data_dir = work_dir / "data"


FS = 1000_000        # sampling rate (Hz)
BW = 125_000        # LoRa bandwidth
SF = 12
NS = int(FS * (2**SF) / BW)   # samples per symbol = 8192



# ===============================
# 1️⃣ FFT 分析（整体频谱）
# ===============================
def plot_fft(iq, fs):
    N = len(iq)
    spec = np.fft.fftshift(np.fft.fft(iq))
    freq = np.fft.fftshift(np.fft.fftfreq(N, d=1/fs))

    plt.figure(figsize=(8,4))
    plt.plot(freq/1e3, 20*np.log10(np.abs(spec)+1e-12))
    plt.xlabel("Frequency (kHz)")
    plt.ylabel("Magnitude (dB)")
    plt.title("FFT Spectrum")
    plt.grid()
    plt.tight_layout()
    plt.show()

# ===============================
# 2️⃣ STFT / Spectrogram（看 chirp）
# ===============================
def plot_stft(iq, fs):
    f, t, Zxx = stft(
        iq,
        fs=fs,
        nperseg=1024,
        noverlap=768,
        return_onesided=False
    )

    plt.figure(figsize=(10,4))
    plt.pcolormesh(
        t,
        np.fft.fftshift(f)/1e3,
        20*np.log10(np.abs(np.fft.fftshift(Zxx, axes=0))+1e-12),
        shading='gouraud'
    )
    plt.ylabel("Frequency (kHz)")
    plt.xlabel("Time (s)")
    plt.title("STFT / Spectrogram")
    plt.colorbar(label="Magnitude (dB)")
    plt.tight_layout()
    plt.show()

# ===============================
# 3️⃣ 瞬时相位 & 瞬时频率
# ===============================
def plot_inst_phase_freq(iq, fs):
    phase = np.unwrap(np.angle(iq))
    inst_freq = np.diff(phase) * fs / (2*np.pi)

    t = np.arange(len(inst_freq)) / fs

    fig, axs = plt.subplots(2, 1, figsize=(10,5), sharex=True)

    axs[0].plot(np.arange(len(phase))/fs, phase)
    axs[0].set_ylabel("Phase (rad)")
    axs[0].set_title("Instantaneous Phase")

    axs[1].plot(t, inst_freq/1e3)
    axs[1].set_ylabel("Frequency (kHz)")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_title("Instantaneous Frequency")

    axs[0].grid()
    axs[1].grid()
    plt.tight_layout()
    plt.show()

# ===============================
# 运行分析
# ===============================
if __name__ == "__main__":
    iq = np.fromfile(data_dir / "20251225_00" / "0.5m" / "iq.cfile", dtype=np.complex64)
    start = 82000
    iq_seq = iq[start + NS: start + NS * 2]
    iq_seq.astype(np.complex64).tofile(data_dir / "iq_seq.cfile")
    plot_fft(iq_seq, FS)
    plot_stft(iq_seq, FS)
    plot_inst_phase_freq(iq_seq, FS)