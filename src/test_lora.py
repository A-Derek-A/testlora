import numpy as np
from numpy.fft import fft
from pathlib import Path
from scipy.signal import correlate,fftconvolve
import matplotlib.pyplot as plt

work_dir = Path(__file__).parent.parent
data_dir = work_dir / "data"

def generate_upchirp(fs, bw, sf):
    M = 2 ** sf
    Ts = M / bw
    N = int(fs * Ts)

    t = np.arange(N) / fs
    k = bw / Ts  # chirp rate

    phase = 2 * np.pi * ( -bw/2 * t + 0.5 * k * t**2 )
    upchirp = np.exp(1j * phase)

    return upchirp

# def detect_preamble(iq, upchirp, threshold=0.5):
#     N = len(upchirp)
#     metric = []
    
#     for i in range(0, len(iq) - N, N):
#         sym = iq[i:i+N]
#         corr = np.abs(np.vdot(sym, upchirp))
#         metric.append(corr)

#     metric = np.array(metric)
#     metric /= metric.max()
#     print(metric)

#     # 连续 >= 8 个高相关
#     idx = np.where(metric > threshold)[0]

#     for i in range(len(idx) - 7):
#         if np.all(np.diff(idx[i:i+8]) == 1):
#             return idx[i] * N

#     return None

def detect_preamble_correlate(iq, upchirp):
    corr = correlate(iq, upchirp, mode='full')
    # corr = fftconvolve(iq, np.conj(upchirp[::-1]), mode='valid')
    # corr = correlate(iq, upchirp, mode='full')
    for peak_idx in range(len(corr) - 8 * len(upchirp)):
        segment = corr[peak_idx: peak_idx + 8 * len(upchirp)]
        # 检查每个符号间隔处的相关值是否都很高
        symbol_peaks = segment[::len(upchirp)]
        if np.all(np.abs(symbol_peaks) > 0.7 * np.max(np.abs(corr))):
            print(f"signal 长度:{len(iq)},  首个前导符号索引:{peak_idx}")
            return peak_idx, corr

    return None, corr

def detect_preamble_correlate(iq, upchirp, threshold=0.95):
    # corr = correlate( upchirp,iq, mode='full')
    print(f"testing fftconvolve...")
    corr = fftconvolve(iq, np.conj(upchirp[::-1]), mode='valid')
    # corr = correlate(iq, upchirp, mode='full')
    idx_list = np.where(np.abs(corr) > threshold * np.max(np.abs(corr)))[0]
    max_cor_abs = np.max(np.abs(corr))
    print(len(idx_list))
    for i in range(len(idx_list) - 7):
        if abs(corr[idx_list[i]]) > threshold * max_cor_abs:
            print(f"{idx_list[i]=},{corr[idx_list[i]]=}, {max_cor_abs=}")
            check_list = corr[idx_list[i]: idx_list[i] + 8 * len(upchirp): len(upchirp)]
            print(f"{check_list=}")
            if np.all(np.abs(check_list) > threshold * max_cor_abs):
                print(f"signal 长度:{len(iq)},  首个前导符号索引:{idx_list[i]}")
                return idx_list[i], corr

    return None, corr

if __name__ == "__main__":
    # ===== LoRa PHY parameters =====
    FS = 1e6         
    BW = 125e3            
    SF = 12
    M = 2 ** SF             
    TSYM = M / BW           
    NS = int(FS * TSYM)

    print("Samples per symbol:", NS)
    UPCHIRP = generate_upchirp(FS, BW, SF)
    

    UPCHIRP.astype(np.complex64).tofile(data_dir / "upchirp.cfile")

    
    DOWNCHIRP = np.conj(UPCHIRP)

    iq = np.fromfile(data_dir /"20251225_00" / "0.5m" / "iq.cfile", dtype=np.complex64)

    iq = iq[int(FS * 0.2):int(300e4)]


    start, corr = detect_preamble_correlate(iq, UPCHIRP, threshold=0.7)
    plt.figure(figsize=(12, 6))
    plt.plot(np.abs(corr))
    plt.title("Correlation of Preamble")
    plt.xlabel("Sample Index")
    plt.ylabel("Correlation Magnitude")
    plt.grid(True)
    plt.show()
    if start is None:
        raise RuntimeError("No preamble found")
    add_iq = iq[start:start + len(UPCHIRP) * 8] + np.tile(UPCHIRP, 8)
    add_iq.astype(np.complex64).tofile(data_dir / "add_iq.cfile")

    print("Preamble start sample:", start)
    iq[start:start + 8 * len(UPCHIRP)].astype(np.complex64).tofile(data_dir / "preamble.cfile")
    iq[:start].astype(np.complex64).tofile(data_dir / "preamble_start.cfile")
    
    

