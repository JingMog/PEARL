#! /bin/bash
export dir_name=$(basename "$PWD")
export parent_dir_name=$(basename "$(dirname "$PWD")")
export grandparent_dir_name=$(basename "$(dirname "$(dirname "$PWD")")")


NNODES=1
# 将数据集划分成NNODE份
current_dir=$(pwd)
dataset_output_dir=${current_dir}/data
mkdir -p ${dataset_output_dir}
dataset=./dataset/Teacher_RM_train_data/xiaochu_[open_math]_[purchase]_[kouti_qieti]_[search_source]_[GSM8k]_[junior_data]_[primary_data].json
exist_file=None
# exist_file=None

python ./code/Agent_infer/tools/split_dataset.py \
     --output_dir ${dataset_output_dir} \
     --dataset_path ${dataset} \
     --exist_file ${exist_file} \
     --num_node ${NNODES}


for (( i=0; i<${NNODES}; i++ )); do

bash_path=sample.sh
log_path=RANK_[${i}].log
dataset=${dataset_output_dir}/sample_dataset_${i}.json
output_dir=./experiment/Agent_infer/dialogue_construct/${grandparent_dir_name}/${parent_dir_name}/${dir_name}/${i}/
mkdir -p ${output_dir}

${bash_path} ${dataset} ${output_dir} ${i}

done

