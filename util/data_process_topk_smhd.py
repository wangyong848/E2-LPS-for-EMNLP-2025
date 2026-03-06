import pickle
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import BertTokenizer

# diseases = ['adhd', 'autism', 'eating', 'schizophrenia', 'depression', 'anxiety', 'ptsd', 'bipolar', 'ocd', 'control']
diseases = ['depression']
# diseases = ['depression']
flag = 'test'
k = 2048 # 用最大长度，还用原始数据

bert_tokenizer = BertTokenizer.from_pretrained('/home/yuzhezi/Models/bert-base-uncased')
# Load the data
with open(f"/home/yuzhezi/Data/GradThesis/smhd_data/{flag}_data.pkl", "rb") as f:
    data = pickle.load(f)

# Initialize a dictionary to hold posts, mappings, and labels for each disease
results = {
    disease: {f"{flag}_mappings": [], f"{flag}_labels": [], f"{flag}_inputs": [], f"{flag}_top_posts": []} for disease in diseases
}

# Load Sentence-BERT model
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
    # 'control': model.encode(scales['depression'], convert_to_tensor=True),
    'depression': model.encode(scales['depression'], convert_to_tensor=True),
}

# Populate results for each disease
for item in data:
    for disease in diseases:
        if disease in item['diseases']:
            disease_data = results[disease]
            start_index = len(disease_data[f"{flag}_top_posts"])
            post_embeddings = model.encode(item['posts'], convert_to_tensor=True)
            cosine_similarities = util.pytorch_cos_sim(post_embeddings, comparison_embeddings[disease])
            cosine_similarities, _ = torch.max(cosine_similarities, dim=1)
            top_indices = np.argsort(cosine_similarities.cpu().numpy())[-k:]
            for idx in np.sort(top_indices):
                disease_data[f"{flag}_top_posts"].append(item['posts'][idx])

            disease_data[f"{flag}_mappings"].append(list(range(start_index, start_index + len(top_indices))))
            disease_data[f"{flag}_labels"].append(1)
            break

# 9099
train_count = {'control': 16824, 'depression': 2482, 'adhd': 1882, 'anxiety': 1780, 'bipolar': 1080, 'ocd': 600, 'autism': 578, 'ptsd': 321,
               'schizophrenia': 272, 'eating': 104, 'total': 9099}
# 1211
test_count = {'control': 2054, 'depression': 327, 'adhd': 242, 'anxiety': 238, 'bipolar': 156, 'ocd': 80, 'autism': 73, 'ptsd': 39,
              'schizophrenia': 39, 'eating': 17, 'total': 1211}

count = train_count if flag == 'train' else test_count
total = sum([count[item] for item in diseases])
index = 0
for item in data:
    if len(item['diseases']) == 0:
        disease_data = results[diseases[0]]
        start_index = len(disease_data[f"{flag}_top_posts"])
        post_embeddings = model.encode(item['posts'], convert_to_tensor=True)
        cosine_similarities = util.pytorch_cos_sim(post_embeddings, comparison_embeddings[diseases[0]])
        cosine_similarities, _ = torch.max(cosine_similarities, dim=1)
        top_indices = np.argsort(cosine_similarities.cpu().numpy())[-k:]
        for idx in np.sort(top_indices):
            disease_data[f"{flag}_top_posts"].append(item['posts'][idx])

        disease_data[f"{flag}_mappings"].append(list(range(start_index, start_index + len(top_indices))))
        disease_data[f"{flag}_labels"].append(0)
        index += 1
    if index == 4964:
        break

    # print(int((count[diseases[index]] / count['total']) * count['control']) + count[diseases[index]])
    # if len(results[diseases[index]][f"{flag}_labels"]) == int((count[diseases[index]] / total) * count['control']) + count[diseases[index]]:
    #     index += 1
    # if index >= len(diseases):
    #     break

for disease in diseases:
    disease_data = results[disease]
    if len(disease_data[f"{flag}_top_posts"]) != 0:
        disease_data[f"{flag}_inputs"] = bert_tokenizer(
            disease_data[f"{flag}_top_posts"],
            max_length=64,  # 填充 & 截断长度
            padding="max_length",
            truncation=True,
            return_tensors='pt'
        )

# Save the results
# with open(f"/home/yuzhezi/Data/GradThesis/smhd_data/{flag}_data_process_top16.pkl", "wb") as f:
#     pickle.dump(results, f)
with open(f"/home/yuzhezi/Data/GradThesis/{flag}-{k}MiniLMSMHD.pkl", "wb") as f:
    pickle.dump(results, f)
