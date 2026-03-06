import importlib

import torch
import torch.nn.functional as F
from lightning import LightningModule
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

class MInterface(LightningModule):
    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.gold_labels, self.pre_labels = [[], [], []], [[], [], []]

        self.save_hyperparameters()
        self.model = self.load_model()

    @rank_zero_only
    def save_model_and_tokenizer(self, save_directory):
        self.model.save(save_directory)

    @rank_zero_only
    def save_model(self, save_directory):
        torch.save(self.model, save_directory)

    @rank_zero_only
    def print_line(self):
        print()

    def training_step(self, batch, batch_idx):
        self.model.train()
        input_ids, attention_mask, lengths, labels, posts = batch
        labels = torch.tensor(labels).float().cuda()

        if self.hparams.model_name == 'gumbel':
            score, mask = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                lengths=lengths,
                disease=0,
                posts=posts,
            )
            loss = F.binary_cross_entropy(score.view(-1), labels)# - torch.sum(mask) * self.hparams.beta
        else:
            score, cossim, log_prob_k = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                lengths=lengths,
                disease='depression',
            )
            self.update_policy(log_prob_k, score.view(-1).clone().detach())
            loss = F.binary_cross_entropy(score.view(-1), labels)
        # self.log('sum', torch.sum(mask), on_step=True, on_epoch=False, prog_bar=True, batch_size=self.hparams.batch_size, sync_dist=True)
        self.log('loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=self.hparams.batch_size, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx):
        self.model.eval()
        input_ids, attention_mask, lengths, labels, posts = batch
        score, mask = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            lengths=lengths,
            disease=dataloader_idx,
            posts=posts,
        )
        # print(torch.sum(mask))
        self.gold_labels[dataloader_idx].extend(list(labels))
        self.pre_labels[dataloader_idx].extend([1 if x > 0.5 else 0 for x in score])

    def on_validation_epoch_end(self):
        labels = [(0, 'F-17', 'R-17'), (1, 'F-18', 'R-18'), (2, 'F-C', 'R-C')]

        for index, f1_name, auc_name in labels:
            # Calculate precision, recall, F1 score
            precision, recall, f1, support = precision_recall_fscore_support(
                self.pre_labels[index],
                self.gold_labels[index],
                zero_division=0.0,
                average='binary'
            )
            self.log(f1_name, f1, on_step=False, on_epoch=True, prog_bar=True,
                     batch_size=self.hparams.batch_size, sync_dist=True)

            # Check if the labels are not all the same
            if len(set(self.gold_labels[index])) > 1:
                auc_score = roc_auc_score(self.gold_labels[index], self.pre_labels[index])
            else:
                auc_score = -1

            self.log(auc_name, recall, on_step=False, on_epoch=True, prog_bar=True, batch_size=self.hparams.batch_size, sync_dist=True)
        # 清理预测和真实标签
        for index in range(len(self.pre_labels)):
            self.pre_labels[index].clear()
            self.gold_labels[index].clear()
        # self.save_model_and_tokenizer(f"/home/yuzhezi/Master/GradThesis/Disorder/models_hub/s-bert-{self.current_epoch}-SMHD")
        self.print_line()

    def configure_optimizers(self):
        bert_params = list(self.model.bert.parameters())
        gumbel_params = list(self.model.gumbel_mask.parameters())

        all_params = list(self.model.parameters())
        other_params = [
            p for p in all_params
            if id(p) not in {id(bp) for bp in bert_params} and id(p) not in {id(tp) for tp in gumbel_params}
        ]

        param_groups = [
            {'params': bert_params, 'lr': self.hparams['bert_lr']},  # BERT parameters
            {'params': gumbel_params, 'lr': self.hparams['gumbel_lr']},  # Gumbel parameters
            {'params': other_params, 'lr': self.hparams['lr']}  # Other parameters
        ]

        optimizer = torch.optim.AdamW(param_groups)

        # 添加指数衰减学习率调度器
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)

        return {'optimizer': optimizer} # , 'lr_scheduler': scheduler

    def load_model(self):
        name = self.hparams.model_name
        camel_name = ''.join([i.capitalize() for i in name.split('_')])
        try:
            Model = getattr(importlib.import_module('.' + name, package=__package__), camel_name)
        except:
            raise ValueError(f'Invalid Module File Name or Invalid Class Name {name}.{camel_name}!')
        return Model(self.hparams)
