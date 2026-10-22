#!/bin/bash
source ~/.bashrc
source ~/miniconda3/bin/activate verl_2511
export script_dir=$(pwd)
export dir_name=$(basename "$PWD")
export parent_dir_name=$(basename "$(dirname "$(pwd)")")
export grandparent_dir_name=$(basename "$(dirname "$(dirname "$PWD")")")



SCRIPT_DIR=$(cd $(dirname ${BASH_SOURCE[0]}); pwd)
cd $SCRIPT_DIR

# rm /tmp/ray
uuid=$(cat /proc/sys/kernel/random/uuid)
mkdir -p $TRITON_CACHE_DIR

export TORCH_COMPILE_DISABLE=1
export TORCH_COMPILE_BACKEND=eager
export TRITON_MAX_CONCURRENT_COMPILATIONS=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export SWANLAB_MODE=local
export SWANLAB_LOG_DIR=./code/verl_agent/scripts/swanlog
export RAY_worker_register_timeout_seconds=600

project_name=multi_agent_rl
experiment_name=${dir_name}
bash_path=./run_multi_turn_grpo.sh
SCRIPTS="${bash_path} ${project_name} ${experiment_name}"

echo $RANK
if [ "$RANK" == '' ]; then
    RANK='0'
fi

ray stop

if [ $RANK == '0' ]; then
    echo start create ray head...
    ray start --head --num-cpus 80 --num-gpus 8 --dashboard-host=0.0.0.0
    sleep 45
    ray status
    
    bash $SCRIPTS 2>&1 | tee ray_train.log
    
else
    sleep 30
    echo sleep for 10 sec, start create ray workers...
    ray start --address=$MASTER_ADDR:6379 --num-cpus 80 --num-gpus 8

    for i in {1..1000}; do
        sleep 10h
        # echo "ray worker node-$RANK has slept for $i*10 min..."
    done
fi


# sleep 6000