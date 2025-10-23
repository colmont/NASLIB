#!/bin/bash

# sbatch params
ntasks="1"
time="1:00:00"
mem_per_cpu="22G"
gpus="1"
gres="gpumem:21g"

# activate the naslib environment
source /home/miniconda3/etc/profile.d/conda.sh
conda activate naslib

# bo params
num_seeds=20
PREDICTORS=(gpwl gp_heat)
DATASETS=(cifar10 cifar10 cifar100 ImageNet16-120)
SEARCHSPACES=(nasbench101 nasbench201 nasbench201 nasbench201)
TRAIN_SIZE_SINGLE_VALUES=(25 50 100 200)

for seed in $(seq 1 $num_seeds); do
    for i in $(seq 0 $((${#DATASETS[@]} - 1))); do
        for train_size_single in "${TRAIN_SIZE_SINGLE_VALUES[@]}"; do
            for predictor in "${PREDICTORS[@]}"; do
                cmd="naslib/runners/predictors/runner.py predictor=$predictor train_size_single=$train_size_single$ \
                        seed=$seed search_space=${SEARCHSPACES[$i]} dataset=${DATASETS[$i]} debug=false"
                sbatch --wrap="$cmd" --ntasks=$ntasks --time=$time --mem-per-cpu=$mem_per_cpu \
                    --gpus=$gpus --gres=$gres --output="log.out"
            done
        done
    done
done
