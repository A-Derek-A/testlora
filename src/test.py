# -*- coding: utf-8 -*-
"""
LoRa 未解调信号信噪比（SNR）估计完整工具
作者：ChatGPT-o1 (2025版)
支持格式：.cfile / .npy / .bin(float32 I/Q交错) / .iq
"""

import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import os
from pathlib import Path

def read_iq_file(filepath):
    """自动识别并读取常见IQ文件格式"""
    filepath = Path(filepath)
    ext = filepath.suffix.lower()

    if ext == '.npy':
        x = np.load(filepath)
    elif ext in ['.cfile', '.iq', '.bin']:
        x = np.fromfile(filepath, dtype=np.complex64)
        if x.size == 0:
            # 有些文件是 float32 I/Q 交错
            raw = np.fromfile(filepath, dtype=np.float32)
            if raw.size % 2 != 0:
                raw = raw[:-1]
            x = raw[0::2] + 1j * raw[1::2]
    else:
        raise ValueError("不支持的文件格式")

    if x.ndim > 1:
        x = x.flatten()
    print(f"读取样本数: {len(x):,}")
    return x

def remove_dc_and_lowfreq(x, fs, cutoff_hz=2000):
    """高通滤波 + 频域削DC尖峰，双保险"""
    # 1. 高通滤波
    sos = signal.butter(6, cutoff_hz, btype='high', fs=fs, output='sos')
    x_filt = signal.sosfiltfilt(sos, x)

    # 2. 频域再削一次DC（防止滤波器残留）
    N = len(x_filt)
    X = np.fft.fft(x_filt)
    f_res = fs / N
    dc_bin = 0
    nyq_bin = N // 2
    # 把 ±5个bin 以内强行置0
    X[:5] = 0
    X[-5:] = 0
    if N % 2 == 0:
        X[nyq_bin] = 0
    x_clean = np.fft.ifft(X)
    return x_clean.astype(np.complex64)

def freq_shift(x, fs, freq_offset_hz):
    """数字下变频"""
    t = np.arange(len(x)) / fs
    x_shifted = x * np.exp(-1j * 2 * np.pi * freq_offset_hz * t)
    return x_shifted

def detect_lora_packet(x_bb, fs, BW=125000):
    """滑动能量检测 + 自动确定SF"""
    # 粗搜索：10ms滑动窗
    win_samples = int(0.01 * fs)
    energy = np.convolve(np.abs(x_bb)**2, np.ones(win_samples), mode='valid')
    pkt_start = np.argmax(energy)

    # 精确定位：取能量最高的前后一段作为包
    margin = int(0.1 * fs)  # 前后各100ms余量
    pkt_start = max(0, pkt_start - margin)
    pkt_end = min(len(x_bb), pkt_start + int(2 * fs))  # 最多取2秒
    packet = x_bb[pkt_start:pkt_end]

    # 在包内搜索最强的单个chirp符号，自动试SF=7~12
    best_energy = 0
    best_symbol = None
    best_sf = 0

    for SF in range(7, 13):
        symb_len = 2**SF
        if len(packet) < symb_len:
            continue
        conv = np.convolve(np.abs(packet)**2, np.ones(symb_len), mode='valid')
        max_idx = np.argmax(conv)
        if conv[max_idx] > best_energy:
            best_energy = conv[max_idx]
            best_symbol = packet[max_idx:max_idx + symb_len]
            best_sf = SF

    return packet, pkt_start, best_symbol, best_sf

def estimate_noise_power(x_bb, pkt_start, pkt_end, fs):
    """优先使用包前或包后纯噪声段"""
    noise_before = x_bb[:max(0, pkt_start - int(0.05*fs))]
    noise_after  = x_bb[pkt_end + int(0.05*fs):]

    if len(noise_before) > 50000:
        noise_seg = noise_before
    elif len(noise_after) > 50000:
        noise_seg = noise_after
    else:
        # 退化：用带外噪声
        N = 2**20
        X = np.fft.fftshift(np.fft.fft(x_bb, N))
        Pxx = np.abs(X)**2 / N
        f = np.linspace(-fs/2, fs/2, N)
        idx = (np.abs(f) > 200e3) & (np.abs(f) < 1e6)
        Pn = np.mean(Pxx[idx])
        return Pn

    Pn = np.var(noise_seg)   # 复高斯噪声功率
    return Pn

# ========================= 主程序 =========================
def estimate_lora_snr(filepath,
                       fs,                    # 你的采样率，例如 1e6 或 2e6
                       center_freq=868.1e6,   # LoRa中心频率
                       BW=125000):
    
    # 1. 读数据
    x = read_iq_file(filepath)

    # 2. 去除DC
    print("去除DC...")
    x = remove_dc_and_lowfreq(x, fs, cutoff_hz=1500)

    # 3. 数字下变频到基带
    freq_offset = center_freq % fs
    if freq_offset > fs/2:
        freq_offset -= fs
    print(f"频率偏移量: {freq_offset/1e3:.3f} kHz")
    x_bb = freq_shift(x, fs, freq_offset)

    # 4. 检测LoRa包并提取最强符号
    print("检测LoRa包...")
    packet, pkt_start, best_symbol, SF = detect_lora_packet(x_bb, fs, BW)

    Ps = np.mean(np.abs(best_symbol)**2)
    print(f"检测到最强符号 SF={SF}，信号功率 Ps = {10*np.log10(Ps):.2f} dBFS")

    # 5. 噪声功率
    pkt_end = pkt_start + len(packet)
    Pn = estimate_noise_power(x_bb, pkt_start, pkt_end, fs)
    print(f"噪声功率 Pn = {10*np.log10(Pn):.2f} dBFS")

    # 6. SNR
    SNR_linear = Ps / Pn
    SNR_dB = 10 * np.log10(SNR_linear)
    print(f"\n{'='*50}")
    print(f"  LoRa SNR 估计结果")
    print(f"{'='*50}")
    print(f"  文件       : {Path(filepath).name}")
    print(f"  采样率     : {fs/1e6:.3f} Msps")
    print(f"  SF         : {SF}")
    print(f"  信号功率   : {10*np.log10(Ps):6.2f} dBFS")
    print(f"  噪声功率   : {10*np.log10(Pn):6.2f} dBFS")
    print(f"  SNR        : {SNR_dB:6.2f} dB")
    print(f"{'='*50}")

    # 可选：画图
    plt.figure(figsize=(12,8))
    plt.subplot(2,1,1)
    t = np.arange(len(x_bb))/fs
    plt.plot(t[:int(0.5*fs)], np.abs(x_bb[:int(0.5*fs)]))
    plt.title("Baseband Magnitude (first 0.5s)")
    plt.xlabel("Time (s)")
    plt.ylabel("|x|")

    plt.subplot(2,1,2)
    f_axis = np.linspace(-fs/2, fs/2, 2**20)
    X = np.fft.fftshift(np.fft.fft(x_bb, 2**20))
    Pxx = 10*np.log10(np.abs(X)**2)
    plt.plot(f_axis/1e3, Pxx)
    plt.xlim(-500,500)
    plt.title("Power Spectrum")
    plt.xlabel("Frequency (kHz)")
    plt.tight_layout()
    plt.show()

    return SNR_dB

# ========================= 使用示例 =========================
if __name__ == "__main__":
    # 请修改下面三行参数
    data_dir = Path(__file__).parent.parent / "data"
    
    
    FILE_PATH   = data_dir / f"20251120_19" / "0.5m" / "iq.cfile"   # 改成你的文件路径
    SAMPLE_RATE = 1_000_000                   # 你的实际采样率（Hz）
    CENTER_FREQ = 868.1e6                     # LoRa中心频率

    snr = estimate_lora_snr(str(FILE_PATH.absolute()), 
                            fs=SAMPLE_RATE,
                            center_freq=CENTER_FREQ,
                            BW=125000)