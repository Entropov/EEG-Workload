import numpy as np
from scipy.signal import butter, filtfilt
from scipy import signal
from sklearn.decomposition import FastICA
import matplotlib.pyplot as plt
import mne

def preprocess_eeg(data, fs):
    """
    Introduction:
        对eeg信号进行预处理：1-70Hz带通滤波器->50Hz陷波滤波器->ICA去除眼动
    Args:
        data:channels * samples EEG data
        fs:采样率
    Returns:
        processed_data:预处理过的EEG数据
    """
    filtered_data = butterworth_filter(data, fs, lcf=1, hcf=70)
    notched_data = notch_filter(filtered_data, fs)
    processed_data = ica_eeg(notched_data)
    return processed_data


def butterworth_filter(data, fs, lcf=1, hcf=70, order=4):
    """
    Introduction:
        n阶巴特沃斯带通滤波器
    Args:
        data: 二维数组channels*times
        fs: 采样频率
        lcf: 高通滤波频率
        hcf: 低通滤波频率
        order: 阶数，默认为6阶
    """
    channels, times = data.shape
    if hcf > fs / 2:
        print("hcf > fs / 2, setting hcf = fs / 2")
        hcf = fs / 2

    if lcf <= 0 or lcf > fs / 2 or lcf >= hcf:
        print("lcf <= 0 or > fs / 2 or >= hcf, setting lcf = 2")
        lcf = 2

    cf1 = lcf / (fs / 2)
    cf2 = hcf / (fs / 2)
    B, A = butter(order, [cf1, cf2], "bandpass")

    for channel in range(channels):
        data[channel, :] = filtfilt(B, A, data[channel, :])

    return data

def notch_filter(data, fs, notch_freq=50, Q=30):
    """
    Introduction:
        陷波滤波器
    Args:
        notch_freq: 陷波频率
        Q: 陷波质量
        data: 滤波信号
        fs:采样率
    """

    Chans, Samples = data.shape
    data = data.T
    w0 = notch_freq/(fs/2)
    b, a = signal.iirnotch(w0=w0, Q=Q)
    data = signal.filtfilt(b, a, data.reshape(-1, Chans), axis=0).T
#     .reshape(-1,Samples,Chans)
    return data


def ica_eeg(data):
    """
    Introduction:
        特别指对nwpu-confused数据进行的处理，去除了第5个组件
        对eeg信号进行ICA去伪迹
    Args:
        data:channels * samples EEG data
    Returns:
        icaed_data:ICA处理过的EEG数据
    """
#     channels = data.shape[0]
    ica = FastICA(n_components=2, random_state=0, max_iter=9000, tol=0.0001)
    ica_Component = ica.fit_transform(data.T)
#     ica.mixing_对应的混合矩阵
#     Sr = np.transpose(ica_Component)
    icaed_data = np.dot(ica_Component[:, [0, 1]], ica.mixing_.T[[
                        0, 1], :]).T
    return icaed_data

def down_sampling(fs, new_fs, data):
    if fs == new_fs:
        return data

    factor = fs // new_fs
    return data[:, ::factor]


def vis_data(data, name="eeg"):
    data = data.T
    plt.figure(figsize=(12, 6))
    for i in range(data.shape[1]):
        plt.plot(data[:,i], alpha=0.5)
    plt.title("Time Series Data Visualization")
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.savefig(f"vis/test/{name}.png")

def load_bdf(path):
    raw = mne.io.read_raw_bdf(path, preload=True)
    # raw.plot()
    events, _event_id = mne.events_from_annotations(raw)
    # print(events, event_id)
    ch_names = raw.ch_names
    print(ch_names)
    # eeg_channels = ['Fpz','Fz']
    # data = raw.pick(eeg_channels).get_data()
    data = raw.get_data()
    # print(data.shape)
    return data, events


def slide_window_cut(raw_data, window_size=256, stride=128):
    channels_num = raw_data.shape[0]
    data = np.empty((0, window_size))
    for i in range(0, raw_data.shape[1] - window_size + 1, stride):
        data = np.vstack((data, raw_data[:, i:i + window_size]))
    # print(f"data shape: {data.shape}")
    return data.reshape(-1, channels_num, window_size)

if __name__ == '__main__':
    sub = 3
    root = "/mnt/datadisk/workload/MATB"
    path = f"{root}/Subject{sub}/脑电数据/{sub}.bdf"
    data, events = load_bdf(path)[:10, :]  # channels * samples
    # vis_data(data, f'{sub}_raw')

    data = preprocess_eeg(data, 1000)
    
    # low = data[events[0,0] : events[1,0]]
    # mid = data[events[2,0] : events[3,0]]
    # high = data[events[4,0] : events[5,0]]
    
    data = down_sampling(1000, 128, data)
    # vis_data(data, f'{sub}_processed')
    
    data = slide_window_cut(data, window_size=256, stride=128)
    print(data.shape)  # (samples, channels, times)