from pathlib import Path
from scipy.signal import correlate,fftconvolve
import matplotlib.pyplot as plt
import numpy as np

work_dir = Path(__file__).parent.parent
data_dir = work_dir / "data"

def generate_upchirp(fs, bw, sf, is_up=True):
    M = 2 ** sf
    Ts = M / bw
    N = int(fs * Ts)

    t = np.arange(N) / fs
    if is_up:
        k = bw / Ts  # chirp rate
        phase = 2 * np.pi * ( -bw/2 * t + 0.5 * k * t**2 )
    else:
        k = -bw / Ts  # chirp rate
        phase = 2 * np.pi * ( bw/2 * t + 0.5 * k * t**2 )
    upchirp = np.exp(1j * phase)

    return upchirp, t

def move_freq(sig, t, freq_shift_hz):
    shifted_sig = sig * np.exp(1j * 2 * np.pi * freq_shift_hz * t)
    return shifted_sig

if __name__ == "__main__":
    FS = 1e6
    BW = 125e3
    SF = 12

    UPCHIRP, t = generate_upchirp(FS, BW, SF, is_up=True)
    FrequencyShiftHz = 20_000
    peak_abs_list = []
    for i in range(FrequencyShiftHz):
        shifted_upchirp = move_freq(UPCHIRP, t, i)
        corr = fftconvolve(shifted_upchirp, np.conj(UPCHIRP[::-1]), mode='valid')
        peak_index = np.argmax(np.abs(corr))
        peak_abs_list.append(np.abs(corr[peak_index]))

    add_peak_iq = UPCHIRP + move_freq(UPCHIRP, t, 20000)
    add_peak_iq.astype(np.complex64).tofile(data_dir / "add_peak_iq.cfile")
    
    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(0, int(FrequencyShiftHz)), peak_abs_list)
    plt.title("Peak Absolute Correlation vs Frequency Shift")
    plt.xlabel("Frequency Shift (Hz)")
    plt.ylabel("Peak Absolute Correlation")
    plt.grid(True)
    plt.show()