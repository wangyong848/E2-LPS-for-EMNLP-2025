import importlib

from lightning import LightningDataModule
from torch.utils.data import DataLoader

from .erisk_data import collate_fun


class DInterface(LightningDataModule):

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.data_module = None
        self.save_hyperparameters()
        self.load_data_module()

    def setup(self, stage=None):
        pass

    def train_dataloader(self):
        return DataLoader(self.data_module(flag='train', hparams=self.hparams, disease='SMHD'), batch_size=self.hparams.batch_size,
                       collate_fn=collate_fun, shuffle=True, num_workers=2)

    def val_dataloader(self):
        return [
            DataLoader(self.data_module(flag='test', hparams=self.hparams, disease='2017'), batch_size=self.hparams.batch_size,
                       collate_fn=collate_fun, shuffle=False, num_workers=2),
            DataLoader(self.data_module(flag='test', hparams=self.hparams, disease='2018'), batch_size=self.hparams.batch_size,
                       collate_fn=collate_fun, shuffle=False, num_workers=2),
            DataLoader(self.data_module(flag='test', hparams=self.hparams, disease='SMHD'), batch_size=self.hparams.batch_size,
                       collate_fn=collate_fun, shuffle=False, num_workers=2),
        ]

    def load_data_module(self):
        name = self.hparams.dataset
        camel_name = ''.join([i.capitalize() for i in name.split('_')])
        try:
            self.data_module = getattr(importlib.import_module('.' + name, package=__package__), camel_name)
        except:
            raise ValueError(f'Invalid Dataset File Name or Invalid Class Name data.{name}.{camel_name}')
