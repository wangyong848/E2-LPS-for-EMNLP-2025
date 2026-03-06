import pickle

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


def collate_fun(batch_list):
    input_ids = torch.cat([item[0] for item in batch_list])
    attention_mask = torch.cat([item[1] for item in batch_list])
    labels = [item[2] for item in batch_list]
    lengths = [len(item[0]) for item in batch_list]
    posts = [item[3] for item in batch_list]
    return input_ids, attention_mask, lengths, labels, posts


class EriskData(Dataset):
    def __init__(self, hparams, disease, flag='train'):
        self.hparams = hparams
        assert flag in ['train', 'val', 'test'], 'ERROR!'
        self.inputs, self.labels, self.attention_mask, self.posts = [], [], [], []

        if disease != "SMHD":
            with open(f"/home/yuzhezi/Data/GradThesis/{flag}-2048MiniLM{disease}.pkl", "rb") as f:
                data = pickle.load(f)['depression']
                mappings = data[f"{flag}_mappings"]
                self.labels = data[f"{flag}_labels"]
                inputs = data[f"{flag}_inputs"]
                input_ids = inputs['input_ids']
                attention_mask = inputs['attention_mask']
                posts = data[f"{flag}_top_posts"]
                for i, (mapping) in enumerate(zip(mappings)):
                    self.inputs.append(input_ids[mapping][-256:])
                    self.attention_mask.append(attention_mask[mapping][-256:])
                    self.posts.append(posts[mapping[0][0]:mapping[0][-1] + 1][-256:])
        else:
            with open(f"/home/yuzhezi/Data/GradThesis/{flag}-2048MiniLMSMHD.pkl", "rb") as f: # /home/yuzhezi/Master/EarlyDec/eRisk/CLP/{flag}-2048CLP.pkl
                data = pickle.load(f)['depression']
                mappings = data[f"{flag}_mappings"]
                self.labels = data[f"{flag}_labels"]
                inputs = data[f"{flag}_inputs"]
                input_ids = inputs['input_ids']
                attention_mask = inputs['attention_mask']
                posts = data[f"{flag}_top_posts"]
                for i, (mapping) in enumerate(zip(mappings)):
                    self.inputs.append(input_ids[mapping][-128:])
                    self.attention_mask.append(attention_mask[mapping][-128:])
                    self.posts.append(posts[mapping[0][0]:mapping[0][-1] + 1][-128:])
        tokenizer = AutoTokenizer.from_pretrained('/home/yuzhezi/Models/all-MiniLM-L6-v2')
        self.posts_encoded = [
            tokenizer(item, padding=True, truncation=True, max_length=64, return_tensors='pt')
            for item in self.posts
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.inputs[index], self.attention_mask[index], self.labels[index], self.posts_encoded[index]
