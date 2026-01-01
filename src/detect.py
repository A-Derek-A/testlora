import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal

work_dir = Path(__file__).parent.parent
data_dir = work_dir / "data"


sf = 12
bw = 125e3
fs = 1e6
preamble_len = 8

def generate_chirp(sf, bw, fs, up=True):
    """生成一个基础的 LoRa Chirp 信号 (Up-chirp 或 Down-chirp)"""
    n_samples = int((2**sf / bw) * fs)
    t = np.linspace(0, (2**sf / bw), n_samples, endpoint=False)
    f0 = -bw / 2
    k = bw / (2**sf / bw) # 频率变化率
    
    if up:
        phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    else:
        # Down-chirp 用于同步字/帧结束检测
        phase = 2 * np.pi * ((-f0) * t - 0.5 * k * t**2)
        
    return np.exp(1j * phase)


# ... 之前的参数定义保持不变 ...

if __name__ == "__main__":
    # 1. 生成参考信号并取共轭（互相关要求其中一个信号取共轭并反转，fftconvolve 处理反转）
    base_upchirp = generate_chirp(sf, bw, fs, up=True)
    template = np.conj(base_upchirp[::-1]) 

    # 2. 读取数据
    data_path = data_dir / "20251225_00" / "0.5m" / "iq.cfile"
    rx_signal = np.fromfile(data_path, dtype=np.complex64)
    

    print(f"正在进行 FFT 相关计算...")
    
    correlation = np.abs(signal.fftconvolve(rx_signal, template, mode='valid'))
    
    peak_index = np.argmax(correlation)
    print(f"检测到最强信号起始位置: {peak_index}")

    plot_range = slice(max(0, peak_index - 5000), min(len(correlation), peak_index + 50000))
    
    plt.figure(figsize=(12, 6))
    plt.plot(correlation[plot_range])
    plt.title("Correlation Peaks (Zoomed)")
    plt.show()
