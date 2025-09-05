from preprocess import load_bdf, preprocess_eeg, down_sampling, slide_window_cut
import torch
from torch.utils.data import Dataset

def load_data(sub):
    root = "/mnt/datadisk/workload/MATB"
    path = f"{root}/Subject{sub}/脑电数据/{sub}.bdf"
    data, events = load_bdf(path)
    data = data[:10, :]
    # low = data[events[0,0] : events[1,0]]
    # mid = data[events[2,0] : events[3,0]]
    # high = data[events[4,0] : events[5,0]]
    seg_list = []
    for i in range(0, 6, 2):
        seg = data[:, events[i, 0]:events[i+1, 0]]
        seg = preprocess_eeg(seg, fs=1000)
        seg = down_sampling(1000, 250, seg)
        seg = slide_window_cut(seg, window_size=1250, stride=1000)
        print(f"Segment {i//2} shape: {seg.shape}")
        seg_list.append(seg)
    return seg_list


class EEGDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def compose_dataset(seg_list):
    low_labels = torch.zeros(seg_list[0].shape[0], dtype=torch.long)
    mid_labels = torch.ones(seg_list[1].shape[0], dtype=torch.long)
    high_labels = torch.full((seg_list[2].shape[0],), 2, dtype=torch.long)
    labels = torch.cat((low_labels, mid_labels, high_labels), dim=0)
    data = torch.tensor(seg_list[0], dtype=torch.float32).cuda(0)
    data = torch.cat((data, torch.tensor(seg_list[1], dtype=torch.float32).cuda(0)), dim=0)
    data = torch.cat((data, torch.tensor(seg_list[2], dtype=torch.float32).cuda(0)), dim=0)
    data = data.view(-1, 1, 10, 1250)
    # print(f"Data shape: {data.shape}, Labels shape: {labels.shape}")
    return data, labels

if __name__ == "__main__":
    data= labels = None
    for sub in  range(3, 33):
        seg_list = load_data(sub)
        if data is None:
            data, labels = compose_dataset(seg_list)
        else:
            new_data, new_labels = compose_dataset(seg_list)
            data = torch.cat((data, new_data), dim=0)
            labels = torch.cat((labels, new_labels), dim=0)
    
    torch.save(data, "dataset/eeg_workload_data_5s.pt")
    torch.save(labels, "dataset/eeg_workload_labels_5s.pt")
    print(f"Final dataset shape: {data.shape}, Labels shape: {labels.shape}")