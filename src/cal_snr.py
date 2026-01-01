import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

work_dir = Path(__file__).parent.parent
data_dir = work_dir / "data"

def calculate_lora_snr(iq_samples, sample_rate, center_freq=868.1e6, lora_bw=125e3):
    """
    从 IQ 数据计算 LoRa 信号的 SNR（单位 dB）

    Parameters:
        iq_samples (np.array): 复数 IQ 采样
        sample_rate (float): 采样率（Hz）
        center_freq (float): LoRa 信号中心频率（Hz）
        lora_bw (float): LoRa 带宽（Hz）
    """

    # 1. FFT 分析
    fft_size = min(4096, len(iq_samples))
    window = np.hanning(fft_size)
    spectrum = np.fft.fftshift(np.fft.fft(iq_samples[:fft_size] * window))
    psd = np.abs(spectrum)**2

    # 2. 构建真实频率轴（Hz）
    freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1/sample_rate))

    # 3. 构建信号频带 mask（±BW/2）
    signal_mask = np.abs(freqs) <= (lora_bw / 2)

    # 4. 噪声频带 mask（避开信号带）
    noise_mask = np.abs(freqs) > (lora_bw / 2)

    # 5. 计算功率
    signal_power = np.mean(psd[signal_mask])
    noise_power = np.mean(psd[noise_mask])

    # 6. SNR 计算
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

def plot_lora_psd(iq_samples, sample_rate, lora_bw=125e3):
    """
    画出IQ数据的功率谱密度，并标注LoRa信号频带和噪声频带
    """
    # ---- FFT ----
    fft_size = min(4096, len(iq_samples))
    window = np.hanning(fft_size)
    spectrum = np.fft.fftshift(np.fft.fft(iq_samples[:fft_size] * window))
    psd = 20 * np.log10(np.abs(spectrum)**2 + 1e-12)  # dB scale

    # ---- 真实频率轴（基带）----
    freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1/sample_rate))

    # ---- 频带 mask ----
    signal_mask = np.abs(freqs) <= (lora_bw / 2)
    noise_mask = np.abs(freqs) > (lora_bw / 2)

    # ---- 绘图 ----
    plt.figure(figsize=(10, 6))
    plt.plot(freqs, psd, color='black', linewidth=1, label="PSD")

    # 填充信号带
    plt.fill_between(freqs, psd, where=signal_mask, color='orange', alpha=0.4, label="LoRa Signal Band")

    # 填充噪声带
    plt.fill_between(freqs, psd, where=noise_mask, color='skyblue', alpha=0.3, label="Noise Band")

    # ---- 图形修饰 ----
    plt.title("LoRa Power Spectrum Density (PSD)")
    plt.xlabel("Frequency (Hz, baseband)")
    plt.ylabel("Power (dB)")
    plt.grid(True)
    plt.legend()

    plt.show()

if __name__ == "__main__":
    iq_data = np.fromfile(str((data_dir / "20251120_19" / "0.5m" / "iq.cfile").absolute()), dtype=np.complex64)
    iq_data = iq_data - np.mean(iq_data)

    samp_rate = 1e6            # 1 MHz sampling
    center = 868.1e6           # LoRa 频段
    bw = 125e3                 # LoRa 带宽

    snr_db = calculate_lora_snr(iq_data, sample_rate=samp_rate, center_freq=center, lora_bw=bw)
    print("LoRa SNR =", snr_db, "dB")
    plot_lora_psd(iq_data, samp_rate, bw)



