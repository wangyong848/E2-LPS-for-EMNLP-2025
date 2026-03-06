import pickle
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from transformers import BertTokenizer

diseases = ['depression']

flag = 'test'
k = 2048 # 用最大长度，还用原始数据

# /home/yuzhezi/Data/SumLLM/Erisk2018/2018.pkl  /home/yuzhezi/Data/Erisk2017/2017.pkl
with open(f"/home/yuzhezi/Data/SumLLM/Erisk2018/2018.pkl", "rb") as f:
    data = pickle.load(f)

results = {
    disease: {f"{flag}_mappings": [], f"{flag}_labels": [], f"{flag}_inputs": [], f"{flag}_top_posts": []} for disease in diseases
}

model = SentenceTransformer('/home/yuzhezi/Models/all-MiniLM-L6-v2')

scales = {
    'depression': [
        "I feel depressed.",
        "I am diagnosed with depression.",
        "I am treating my depression.",
        "I feel sad.",
        "I am discouraged about my future.",
        "I always fail.",
        "I don’t get pleasure from things.",
        "I feel quite guilty.",
        "I expected to be punished."
        "I am disappointed in myself.",
        "I always criticize myself for my faults.",
        "I have thoughts of killing myself.",
        "I always cry.",
        "I am hard to stay still.",
        "It’s hard to get interested in things.",
        "I have trouble making decisions.",
        "I feel worthless.",
        "I don’t have energy to do things.",
        "I have changes in my sleeping pattern.",
        "I am always irritable.",
        "I have changes in my appetite.",
        "I feel hard to concentrate on things.",
        "I am too tired to do things.",
        "I have lost my interest in sex.",
    ]
}

# Encode the comparison list
comparison_embeddings = {
    'depression': model.encode(scales['depression'], convert_to_tensor=True),
}

results_data = {
    disease: {f"{flag}_mappings": [], f"{flag}_labels": [], f"{flag}_inputs": [], f"{flag}_top_posts": []} for disease in diseases
}

for disease in diseases:
    disease_data = results_data[disease]
    mappings = data[f"{flag}_mappings"]
    posts = data[f"{flag}_posts"]
    for item in tqdm(mappings, desc=f"Re-rank {disease}"):
        post_embeddings = model.encode(posts[item[0]:item[-1]+1], convert_to_tensor=True)
        cosine_similarities = util.pytorch_cos_sim(post_embeddings, comparison_embeddings[disease])
        cosine_similarities, _ = torch.max(cosine_similarities, dim=1)

        start_index = len(disease_data[f"{flag}_top_posts"])
        # 获取 top indices
        top_indices = np.argsort(cosine_similarities.cpu().numpy())[-k:]
        top_indices_sorted = np.sort(top_indices)  # 对获取的索引进行排序以保持原顺序
        # 遍历排序后的索引，按照原始顺序选择数据
        for idx in top_indices_sorted:
            disease_data[f"{flag}_top_posts"].append(posts[item[0]:item[-1] + 1][idx])
        disease_data[f"{flag}_mappings"].append(list(range(start_index, start_index + len(top_indices))))
    disease_data[f"{flag}_labels"] = data[f"{flag}_labels"]

bert_tokenizer = BertTokenizer.from_pretrained('/home/yuzhezi/Models/bert-base-uncased')
for disease in diseases:
    disease_data = results_data[disease]
    if len(disease_data[f"{flag}_top_posts"]) != 0:
        disease_data[f"{flag}_inputs"] = bert_tokenizer(
            disease_data[f"{flag}_top_posts"],
            max_length=128,  # 填充 & 截断长度
            padding="max_length",
            truncation=True,
            return_tensors='pt'
        )

# Save the results
with open(f"/home/yuzhezi/Data/GradThesis/{flag}-{k}MiniLM2018-2048.pkl", "wb") as f:
    pickle.dump(results_data, f)