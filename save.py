import argparse
import os

# 导入你的模型和数据接口类
# 请确保你的 model.py 文件是可访问的，并且其中定义了 MInterface 类
from model import MInterface
TOKENIZERS_PARALLELISM=False

# DInterface 数据接口在这个加载场景下不需要导入

# 定义与训练脚本相同的 ArgumentParser
# 这是为了让 load_from_checkpoint 能够正确地初始化 MInterface
# 因为 MInterface 的 __init__ 方法可能需要这些参数
def get_common_args():
    parser = argparse.ArgumentParser()
    # 复制训练脚本中的所有参数定义
    # parser.add_argument('--batch_size', default=32, type=int)
    # parser.add_argument('--seed', default=3407, type=int)
    # parser.add_argument('--lr', default=5e-5, type=float)
    # parser.add_argument('--bert_lr', default=1e-6, type=float)
    # parser.add_argument('--gumbel_lr', default=1e-6, type=float)
    # parser.add_argument('--dataset', default='summary_data', type=str)
    # parser.add_argument('--model_name', default='bart', type=str)
    # parser.add_argument('--loss', default='bce', type=str)
    # parser.add_argument('--log_dir', default='lightning_logs', type=str)
    # parser.add_argument('--aug_prob', default=0.5, type=float)
    # parser.add_argument('--max_epochs', default=10, type=int)
    # parser.add_argument('--test', default='anxiety', type=str)
    # checkpoint_path 这个参数名在原始脚本中用于 trainer.fit 的断点恢复
    # 为了加载一个已完成训练的checkpoint，我们通常会使用一个不同的参数名
    # 但为了兼容性，我们先保留它，同时增加一个专门用于加载的参数
    # parser.add_argument('--checkpoint_path', default="/home/yuzhezi/Logs/gumbel/2017/checkpoints/epoch=0-step=243.ckpt", type=str, help="Original arg, potentially used for resuming training or just defined.")

    parser.add_argument('--beta', default=0.1, type=float)

    # 添加专门用于加载和保存的参数
    parser.add_argument('--load_checkpoint_file', default="/home/yuzhezi/Logs/gumbel/2018-888/checkpoints/epoch=1-step=888.ckpt",
                        help='Path to the PyTorch Lightning .ckpt file to load.')
    parser.add_argument('--save_hf_directory', default="/home/yuzhezi/Logs/gumbel/2018-888/models/3",
                        help='Directory where the Hugging Face model and tokenizer should be saved by save_model_and_tokenizer.')

    return parser


def load_and_save_model(args):
    # 确保checkpoint文件存在
    if not os.path.exists(args.load_checkpoint_file):
        print(f"Error: Checkpoint file not found at {args.load_checkpoint_file}")
        return

    # 确保保存目录存在
    if not os.path.exists(args.save_hf_directory):
        print(f"Creating save directory: {args.save_hf_directory}")
        os.makedirs(args.save_hf_directory)
    elif not os.path.isdir(args.save_hf_directory):
        print(f"Error: Save directory {args.save_hf_directory} is not a directory.")
        return

    print(f"Loading model from checkpoint: {args.load_checkpoint_file}")
    try:
        # 使用 load_from_checkpoint 类方法加载模型
        # load_from_checkpoint 会调用 MInterface 的 __init__ 方法来构建模型结构
        # 然后加载 checkpoint 中的状态字典。
        # 因此，需要将 MInterface 的 __init__ 所需的参数传递进去。
        # **vars(args) 将所有的命令行参数作为一个字典传递
        model = MInterface.load_from_checkpoint(
            checkpoint_path=args.load_checkpoint_file,
            **vars(args)  # 传递初始化 MInterface 所需的参数
        )
        print("Model loaded successfully.")

    except Exception as e:
        print(f"Error loading model from checkpoint: {e}")
        # 如果加载失败，可以打印更详细的错误信息或退出
        # import traceback
        # traceback.print_exc()
        return

    # Optional: 将模型设置为评估模式 (如果需要的话，尽管保存通常不依赖此)
    # model.eval()

    # Optional: 将模型移动到 CPU (如果模型在 GPU 上且你想在 CPU 上保存)
    # model.cpu()

    # 调用模型中的 save_model_and_tokenizer 方法
    print(f"Calling model.save_model_and_tokenizer to save to {args.save_hf_directory}")
    try:
        model.save_model_and_tokenizer(args.save_hf_directory)
        print(f"Model and tokenizer successfully saved to {args.save_hf_directory}")
    except AttributeError:
        print("Error: The loaded MInterface object does not have a 'save_model_and_tokenizer' method.")
    except Exception as e:
        print(f"An unexpected error occurred while calling save_model_and_tokenizer: {e}")


if __name__ == '__main__':
    parser = get_common_args()
    args = parser.parse_args()

    load_and_save_model(args)
