from math import ceil
from uhd.usrp import MultiUSRP, StreamArgs
from uhd import types
import numpy as np
from pathlib import Path
from datetime import datetime
import json

work_dir = Path(__file__).parent.parent
data_dir = work_dir / "data"

def main():
    distance = 0.5
    freq = 868.1e6
    samp_rate = 1e6
    rx_bw = 500e3
    gain = 0
    channel = 0
    duration = 10 # seconds

    usrp = MultiUSRP()
    usrp.set_clock_source("internal")
    usrp.set_time_now(types.TimeSpec(0.0))

    usrp.set_rx_rate(samp_rate)
    usrp.set_rx_freq(freq)
    usrp.set_rx_gain(gain)
    usrp.set_rx_bandwidth(rx_bw)


    stream_args = StreamArgs("fc32", "sc16")
    stream_args.channels = [channel]
    rx_stream = usrp.get_rx_stream(stream_args)

    out_path = data_dir / datetime.now().strftime("%Y%m%d_%H")
    out_path.mkdir(parents = True, exist_ok = True)
    out_path_meter = out_path / f"{distance}m"
    out_path_meter.mkdir(parents=True, exist_ok=True)

    metadata = types.RXMetadata()

    BUF_LEN = 100000
    buffer = np.zeros(BUF_LEN, dtype=np.complex64)

    total_samples = int(samp_rate * duration)
    received = 0

    cmd = types.StreamCMD(types.StreamMode.start_cont)
    cmd.stream_now = True
    rx_stream.issue_stream_cmd(cmd)


    with open(out_path_meter / "iq.cfile", "wb") as f:
        while received < total_samples:
            n = rx_stream.recv(buffer, metadata)
            if metadata.error_code != metadata.error_code.none:
                print("RX ERROR:", metadata.strerror())
                continue

            f.write(buffer[:n].tobytes())
            received += n
            print(f"\rReceived: {received}/{total_samples}", end="")
    cmd = types.StreamCMD(types.StreamMode.stop_cont)
    rx_stream.issue_stream_cmd(cmd)

    meta = {
        "freq": freq,
        "sample_rate": samp_rate,
        "distance": distance,
        "rx_bw": usrp.get_rx_bandwidth(0),
        "rx_gain": gain,
        "rx_channel": channel,
        "duration": duration,
        "total_samples": total_samples,
    }
    with open(out_path_meter / "meta.json", "w") as f:
        json.dump(meta, f, indent=4)
    print("\nDone. Saved to", out_path)
    # num_of_samps_per_segment = int(6e7) # num_samps

    # round = ceil(samp_rate * duration / num_of_samps_per_segment)
    # out_dir = data_dir / f"{arrow.now().format('YYYY-MM-DD_HH:mm:ss')}"
    # out_dir.mkdir(parents=True, exist_ok=True)
    # meta = {
    #     "freq": freq,
    #     "sample_rate": samp_rate,
    #     "rx_bw": usrp.get_rx_bandwidth(0),
    #     "rx_gain": gain,
    #     "rx_channel": channel,
    #     "duration": duration,
    #     "num_of_samples_per_segment": num_of_samps_per_segment,
    #     "segments": [],
    # }
    # # rx_stream.start()
    # print(f"rx_bw: {usrp.get_rx_bandwidth(0)}")
    # for i in range(round):
    #     start = arrow.now()
    #     samps = usrp.recv_num_samps(
    #         num_of_samps_per_segment,  # Number of samples
    #         freq,  # Frequency in Hz
    #         samp_rate,  # Sampling rate
    #         [channel],  # Receive on channel 1
    #         gain,
    #         streamer=rx_stream,
    #     )
    #     end = arrow.now()
    #     samps.tofile(f"{out_dir}/{start.format('HH:mm:ss')}.cfile")
    #     meta["segments"].append(
    #         {
    #             "start_timestamp": start.timestamp(),
    #             "end_timestamp": end.timestamp(),
    #             "start_human": start.format(),
    #             "end_human": end.format(),
    #         }
    #     )
    # with open(out_dir / "meta.json", "wt") as f:
    #     f.write(json.dumps(meta, indent=4))

if __name__ == "__main__":
    main()
