import random
from argparse import ArgumentParser

import lightning as pl
import numpy as np
import torch
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.strategies import DDPStrategy

from data import DInterface
from model import MInterface
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('high')
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(args):
    pl.seed_everything(args.seed)
    set_seed(args.seed)
    data_module = DInterface(**vars(args))
    model = MInterface(**vars(args))
    logger = TensorBoardLogger("~/Logs", name=args.model_name)
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        logger=logger,
        callbacks=[
            # pl.pytorch.callbacks.ModelCheckpoint(every_n_epochs=1, save_top_k=-1),
            # pl.pytorch.callbacks.ModelCheckpoint(every_n_train_steps=220, save_top_k=-1)
        ],
        strategy=DDPStrategy(find_unused_parameters=True),
        log_every_n_steps=5,
        # accumulate_grad_batches=2,
    )
    trainer.fit(model, data_module, ckpt_path=args.checkpoint_path)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--seed', default=3407, type=int)
    parser.add_argument('--lr', default=5e-5, type=float)
    parser.add_argument('--bert_lr', default=1e-6, type=float)
    parser.add_argument('--gumbel_lr', default=1e-6, type=float)
    parser.add_argument('--dataset', default='summary_data', type=str)
    parser.add_argument('--model_name', default='bart', type=str)
    parser.add_argument('--loss', default='bce', type=str)
    parser.add_argument('--log_dir', default='lightning_logs', type=str)
    parser.add_argument('--aug_prob', default=0.5, type=float)
    parser.add_argument('--max_epochs', default=10, type=int)
    parser.add_argument('--test', default='anxiety', type=str)
    parser.add_argument('--checkpoint_path', default=None, type=str)
    parser.add_argument('--beta', default=0.1, type=float)
    main(parser.parse_args())
