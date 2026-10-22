source ~/.bashrc
export script_dir=$(pwd)
export dir_name=$(basename "$PWD")
export parent_dir_name=$(basename "$(dirname "$(pwd)")")
export grandparent_dir_name=$(basename "$(dirname "$(dirname "$PWD")")")
conda activate verl_2511

set -x

dataset_path=$1
output_dir=$2
RANK=$3


same_student_teacher=0
if [ "$same_student_teacher" -eq 1 ]; then
    teacher_model_path=./pretrained_models/Qwen3-235B-A22B-Instruct-2507/
    student_model_path=./pretrained_models/Qwen3-235B-A22B-Instruct-2507/
    tp_size=8
    teacher_port=9876
    student_port=9876

    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    # nohup vllm serve ${teacher_model_path} --tensor-parallel-size ${tp_size} --api-key token-123456 --max-model-len 32768 --enable-prefix-caching --gpu-memory-utilization 0.8 --port ${teacher_port} > ${output_dir}/vllm_server_teacher_[${RANK}].log 2>&1 &
    nohup python -m sglang.launch_server --model-path ${teacher_model_path} --port ${teacher_port} --tensor-parallel-size ${tp_size} --trust-remote-code --cuda-graph-max-bs 64 --attention-backend fa3 --log-level debug --model-loader-extra-config '{"enable_multithread_load":true, "num_threads":8}' > ./server_teacher_[${RANK}].log 2>&1 &
else

    # ===================== Teacher Model =====================
    teacher_model_path=./pretrained_models/Qwen3-4B-Instruct-2507/
    tp_size=4
    teacher_port=9876
    CHECK_URL="http://localhost:${teacher_port}/v1/models"
    
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    # nohup vllm serve ${teacher_model_path} --tensor-parallel-size ${tp_size} --api-key token-123456 --max-model-len 32768 --enable-prefix-caching --gpu-memory-utilization 0.8 --port ${teacher_port} > ${output_dir}/vllm_server_teacher_[${RANK}].log 2>&1 &
    nohup python -m sglang.launch_server --model-path ${teacher_model_path} --port ${teacher_port} --tensor-parallel-size ${tp_size} --trust-remote-code --cuda-graph-max-bs 64 --attention-backend fa3 --log-level debug --model-loader-extra-config '{"enable_multithread_load":true, "num_threads":8}' > ./server_teacher_[${RANK}].log 2>&1 &

    sleep 20s
    # =========================================================

    
    # ===================== Student Model =====================
    student_model_path=./pretrained_models/Qwen3-235B-A22B-Instruct-2507/
    tp_size=4
    student_port=9877
    export CUDA_VISIBLE_DEVICES=4,5,6,7
    # nohup vllm serve ${student_model_path} --tensor-parallel-size ${tp_size} --api-key token-123456 --max-model-len 32768 --enable-prefix-caching --gpu-memory-utilization 0.8 --port ${student_port} > ${output_dir}/vllm_server_student_[${RANK}].log 2>&1 &
    nohup python -m sglang.launch_server --model-path ${student_model_path} --port ${student_port} --tensor-parallel-size ${tp_size} --trust-remote-code --cuda-graph-max-bs 64 --attention-backend fa3 --log-level debug --model-loader-extra-config '{"enable_multithread_load":true, "num_threads":8}' > ./server_student_[${RANK}].log 2>&1 &
    # =========================================================
fi


sleep 100s
CHECK_URL="http://localhost:${teacher_port}/v1/models"
# ===================== Waiting For vllm =====================
echo "Checking vLLM server on port ${teacher_port}..."
while true; do
    RESPONSE=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer token-123456" "${CHECK_URL}")
    echo ${RESPONSE}
    if [ "$RESPONSE" -eq 200 ]; then
        echo "vLLM server on port ${teacher_port} is up and running (HTTP 200 OK)."
        break
    else
        echo "vLLM server on port ${teacher_port} returned unexpected HTTP code: $RESPONSE. Waiting..."
        sleep 10s # 等待一段时间再重试
    fi
done


echo "Checking vLLM server on port ${student_port}..."
CHECK_URL="http://localhost:${student_port}/v1/models"
while true; do
    RESPONSE=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer token-123456" "${CHECK_URL}")
    echo ${RESPONSE}
    if [ "$RESPONSE" -eq 200 ]; then
        echo "vLLM server on port ${student_port} is up and running (HTTP 200 OK)."
        break
    else
        echo "vLLM server on port ${student_port} returned unexpected HTTP code: $RESPONSE. Waiting..."
        sleep 10s # 等待一段时间再重试
    fi
done
# =========================================================



# ===================== Verify Model =====================
verified_model_path=./pretrained_models/xVerify-3B-Ia/
tp_size=4
judge_port=9878

# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# nohup python -m sglang.launch_server --model-path ${verified_model_path} --port ${judge_port} --tensor-parallel-size ${tp_size} --trust-remote-code --cuda-graph-max-bs 64 --attention-backend fa3 --log-level debug --model-loader-extra-config '{"enable_multithread_load":true, "num_threads":8}' > ./server_verified_[${RANK}].log 2>&1 &
# sleep 100s

# echo "Checking vLLM server on port ${judge_port}..."
# CHECK_URL="http://localhost:${judge_port}/v1/models"
# while true; do
#     RESPONSE=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer token-123456" "${CHECK_URL}")
#     echo ${RESPONSE}
#     if [ "$RESPONSE" -eq 200 ]; then
#         echo "vLLM server on port ${judge_port} is up and running (HTTP 200 OK)."
#         break
#     else
#         echo "vLLM server on port ${judge_port} returned unexpected HTTP code: $RESPONSE. Waiting..."
#         sleep 10s # 等待一段时间再重试
#     fi
# done
# =========================================================




cd ./code/Agent_infer
set -x
nvidia-smi
export PYTHONPATH=$(pwd) # 确定pythonpath

# 模型参数
key=token-123456
simulator_type=cogsim
student_url=http://127.0.0.1:${student_port}/v1
teacher_url=http://127.0.0.1:${teacher_port}/v1
verify_url=http://127.0.0.1:${judge_port}/v1

# 推理参数
temperature=1.0
top_p=1.0
top_k=50
max_tokens=8192
max_turns=20
num_workers=64

python ./agent/conversation_main.py \
    --dataset ${dataset_path} \
    --exist_file None \
    --save_path ${output_dir} \
    --student_url ${student_url} \
    --student_key ${key} \
    --student_model ${student_model_path} \
    --simulator_type ${simulator_type} \
    --teacher_url ${teacher_url} \
    --teacher_key ${key} \
    --teacher_model ${teacher_model_path} \
    --verify_url ${verify_url} \
    --verify_key ${key} \
    --verify_model ${verified_model_path} \
    --temperature ${temperature} \
    --top_p ${top_p} \
    --top_k ${top_k} \
    --max_tokens ${max_tokens} \
    --max_turns ${max_turns} \
    --num_workers ${num_workers} \
    --continue_sample True \
    --inference False


# ps aux | grep vllm | grep -v grep | awk '{print $2}' | xargs kill
# 合并推理结果
python ./code/Agent_infer/tools/sample_dataset_combine.py --output_dir ${output_dir}







