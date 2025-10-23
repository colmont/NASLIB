#!/bin/bash

# sbatch params
ntasks="1"
time="2:00:00"
mem_per_cpu="22G"
gpus="1"
gres="gpumem:21g"

# activate the naslib environment
source /home/miniconda3/etc/profile.d/conda.sh
conda activate naslib

# bo params
num_seeds=20
PREDICTORS=(gpwl gp_heat)
DATASETS=(cifar10 cifar100 ImageNet16-120)
SEARCHSPACES=(nasbench201 nasbench201 nasbench201)

for i in $(seq 0 $((${#DATASETS[@]} - 1))); do
    for seed in $(seq 1 $num_seeds); do
        for predictor in "${PREDICTORS[@]}"; do
            cmd="python naslib/runners/nas_predictors/runner.py search.predictor_type=$predictor \
                    seed=$seed search_space=${SEARCHSPACES[$i]} dataset=${DATASETS[$i]} debug=false"
            sbatch --wrap="$cmd" --ntasks=$ntasks --time=$time --mem-per-cpu=$mem_per_cpu \
                --gpus=$gpus --gres=$gres --output="log.out"
        done
    done
done
