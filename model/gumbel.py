import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import BertModel, BertTokenizer, AutoTokenizer, AutoModel

scale = [  # ZhangZhiLin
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


def masked_softmax(logits, mask, dim=-1):
    max_logits = torch.max(logits, dim=dim, keepdim=True).values
    stabilized_logits = logits - max_logits
    exp_logits = torch.exp(stabilized_logits) * mask
    sum_exp_logits = torch.sum(exp_logits, dim=dim, keepdim=True) + 1e-9
    softmax = exp_logits / sum_exp_logits
    return softmax


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()

    def forward(self, q, k, v, mask=None):
        """
        :param q: Queries (batch_size, num_heads, seq_len, d_k)
        :param k: Keys (batch_size, num_heads, seq_len, d_k)
        :param v: Values (batch_size, num_heads, seq_len, d_k)
        :param mask: Masking for padding or future tokens (batch_size, 1, 1, seq_len)
        :return: Context and attention weights
        """

        # # 计算注意力分数 (scaled dot-product attention)
        # energy = torch.einsum("nqd,nkd->nqk", queries, keys)  # (N, query_len, key_len)
        #
        # # if mask is not None:
        # #     energy = energy - (mask.unsqueeze(1).expand(-1, energy.size(1), -1) * -1e9)
        # # attention = F.softmax(energy / (self.embed_size ** 0.5), dim=-1)
        #
        # attention = masked_softmax(energy / (self.embed_size ** 0.5), mask.unsqueeze(1).expand(-1, energy.size(1), -1))  # (N, query_len, key_len)
        # # attention = F.softmax(energy / (self.embed_size ** 0.5), dim=-1)
        # # 加权求值
        # out = torch.einsum("nqk,nkd->nqd", attention, values)  # (N, query_len, embed_size)

        d_k = q.size(-1)  # Dimension of the key
        scores = torch.matmul(q, k.transpose(-2, -1)) / d_k ** 0.5  # Scaled dot product
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)
            # scores = scores.masked_fill(mask == 0, -1e9)  # Apply mask (e.g., padding mask)
            scores = scores + ((1 - mask) * -1e9)
        attn_weights = F.softmax(scores, dim=-1)  # Normalize attention scores
        # attn_weights = masked_softmax(scores, mask)
        context = torch.matmul(attn_weights, v)  # Weighted sum of values
        return context, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimensionality of each head
        self.d_model = d_model

        # Learnable weight matrices for Q, K, V
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # Final linear layer to combine the heads
        self.fc = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention()

    def forward(self, queries, keys, values, mask=None):
        batch_size, seq_len, _ = values.size()

        # Linear projections for Q, K, V
        q = self.w_q(queries)  # (batch_size, seq_len, d_model)
        k = self.w_k(keys)
        v = self.w_v(values)

        # Split into multiple heads
        q = q.view(batch_size, queries.size(1), self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
        k = k.view(batch_size, keys.size(1), self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, values.size(1), self.num_heads, self.d_k).transpose(1, 2)

        # Apply scaled dot-product attention
        context, attn_weights = self.attention(q, k, v, mask)  # (batch_size, num_heads, seq_len, d_k)

        # Concatenate heads and apply final linear layer
        context = context.transpose(1, 2).contiguous().view(batch_size, queries.size(1), self.d_model)  # (batch_size, seq_len, d_model)
        output = self.fc(context)  # (batch_size, seq_len, d_model)
        return output


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)  # (batch_size, seq_len, d_ff)
        x = F.relu(x)  # Apply ReLU activation
        x = self.dropout(x)  # Apply dropout
        x = self.linear2(x)  # (batch_size, seq_len, d_model)
        return x


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.layer_norm_1 = nn.LayerNorm(d_model)
        self.layer_norm_2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention sub-layer
        attn_output = self.self_attn(x, x, x, mask)  # (batch_size, seq_len, d_model)
        x = self.layer_norm_1(x + self.dropout(attn_output))  # Add & Norm

        # Feed-forward sub-layer
        ff_output = self.feed_forward(x)  # (batch_size, seq_len, d_model)
        x = self.layer_norm_2(x + self.dropout(ff_output))  # Add & Norm
        return x


class GumbelMask(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
        self.embed_size = embed_size
        self.tokenizer = AutoTokenizer.from_pretrained('/home/yuzhezi/Models/all-MiniLM-L6-v2')
        self.model = AutoModel.from_pretrained('/home/yuzhezi/Models/all-MiniLM-L6-v2').to(self.device)
        self.gumbel_linear = nn.Linear(self.embed_size, 1)  # 量表融在这里

        self.scale_encoded = self.tokenizer(scale, padding=True, truncation=True, return_tensors='pt')

        # scale_emb = self.get_emb(self.scale_encoded.to(self.device))
        # self.scale_param = nn.Parameter(torch.randn(*scale_emb.shape), requires_grad=True)
        # nn.init.xavier_uniform_(self.scale_param)

        # 冻结模型参数
        # for param in self.model.parameters():
        #     param.requires_grad = False

    def get_emb(self, encoded_input):
        def mean_pooling(model_output, attention_mask):
            token_embeddings = model_output[0]  # First element of model_output contains all token embeddings
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        # Tokenize sentences
        # encoded_input = self.tokenizer(sentences, padding=True, truncation=True, return_tensors='pt').to(self.device)
        # Perform pooling
        sentence_embeddings = mean_pooling(self.model(**encoded_input), encoded_input['attention_mask'])
        # Normalize embeddings
        sentence_embeddings = F.normalize(sentence_embeddings, p=2)
        return sentence_embeddings

    def forward(self, posts, mask):
        scale_emb = self.get_emb(self.scale_encoded.to(self.device))
        # scale_emb = self.scale_param
        post_emb = self.get_emb(posts[0].to(self.device))

        cos_sim = torch.nn.functional.cosine_similarity(scale_emb.unsqueeze(1), post_emb.unsqueeze(0), dim=2)
        choose_scores = torch.max(cos_sim, dim=0).values.unsqueeze(0)
        # choose_scores = torch.softmax(sim, dim=1)
        threshold = torch.quantile(choose_scores, q=0.40, dim=1, keepdim=True) # 0.9375  875 0.75
        # threshold_value = torch.tensor([0.5]).to(self.device)
        threshold = threshold.squeeze()
        hard_choose_scores = (choose_scores >= threshold).float().detach()
        hard_choose_scores = choose_scores + (hard_choose_scores - choose_scores.detach())
        return hard_choose_scores

    def save(self, save_dictionary):
        self.model.save_pretrained(save_dictionary)
        self.tokenizer.save_pretrained(save_dictionary)


class Gumbel(nn.Module):
    def __init__(self, hparams):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
        self.output_size, self.hidden_size, self.embedding_size = 1, 512, 768

        # /home/yuzhezi/Models/bert-base-uncased /home/yuzhezi/Models/Bert-Tiny /home/yuzhezi/Models/Mental-Bert
        self.bert = BertModel.from_pretrained("/home/yuzhezi/Models/bert-base-uncased")
        self.bert_tokenizer = BertTokenizer.from_pretrained("/home/yuzhezi/Models/bert-base-uncased")

        self.query = nn.Parameter(torch.Tensor(1, self.embedding_size), requires_grad=True)
        nn.init.xavier_uniform_(self.query)
        self.attention = MultiHeadAttention(self.embedding_size, 1)

        self.gumbel_mask = GumbelMask(self.embedding_size)

        self.transformer_encoder = TransformerEncoderLayer(
            d_model=self.embedding_size,
            num_heads=8,
            d_ff=self.embedding_size,
        )

        self.score = nn.Sequential(
            nn.Linear(self.embedding_size, self.hidden_size),
            nn.SELU(),
            # nn.Dropout(0.1),
            nn.Linear(self.hidden_size, self.output_size),
            nn.Sigmoid(),
        )

    def forward(self, input_ids, attention_mask, lengths, disease, posts):
        X = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :] # .last_hidden_state[:, 0, :] ['pooler_output']
        # scale_embedding = self.bert(**self.query_embeddings[disease].to(self.device))['pooler_output']

        cumulative_lengths = torch.cumsum(torch.tensor([0] + lengths), dim=0)
        sequences = [X[start:end] for start, end in zip(cumulative_lengths[:-1], cumulative_lengths[1:])]
        padded_sequences = pad_sequence(sequences, batch_first=True)

        seq_len, d_model = padded_sequences.size(1), padded_sequences.size(2)
        key_padding_mask = torch.ones(padded_sequences.size(0), seq_len).to(self.device)
        for i, mask in enumerate(lengths):
            key_padding_mask[i, mask:] = 0

        hard_choose_scores = self.gumbel_mask(
            posts,
            key_padding_mask
        )

        key_padding_mask = key_padding_mask * hard_choose_scores

        padded_sequences = self.transformer_encoder(padded_sequences, mask=key_padding_mask)

        X = self.attention(
            self.query.expand(padded_sequences.size(0), 1, -1),
            padded_sequences,
            padded_sequences,
            mask=key_padding_mask
        )

        return self.score(X.squeeze()), hard_choose_scores

    def save(self, save_dictionary):
        self.gumbel_mask.save(save_dictionary)