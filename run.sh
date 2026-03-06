export TMPDIR=/home/yuzhezi/Tmp  # Linux/Mac
ulimit -n 8192
gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
export OMP_NUM_THREADS=4

# 随机选择 10 个种子  2510
for seed in $(shuf -i 0-9999 -n 10)
do
    echo "Running with seed=${seed}"
    torchrun --standalone --nnodes=1 --nproc-per-node=$gpu_count \
        main.py \
        --model_name gumbel \
        --lr 2e-5 \
        --bert_lr 1e-5 \
        --gumbel_lr 1e-5 \
        --batch_size 1 \
        --dataset erisk_data \
        --beta 0.6 \
        --max_epochs 5 \
        --seed $seed
done