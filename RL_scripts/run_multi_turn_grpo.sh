#!/bin/bash
source ~/.bashrc
source ~/miniconda3/bin/activate verl_2511

ulimit -n 65535

export TORCH_COMPILE_DISABLE=1
export TORCH_COMPILE_BACKEND=eager
export TRITON_MAX_CONCURRENT_COMPILATIONS=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export NCCL_DEBUG=WARN
# export MASTER_PORT=$(shuf -i 20000-65000 -n 1)  # or any free port
export MASTER_PORT=29500
export SWANLAB_MODE=local
export SWANLAB_LOG_DIR=./code/verl_agent/scripts/swanlog
export RAY_worker_register_timeout_seconds=600

project_name=$1
experiment_name=$2
default_local_dir=./experiment/ray/${project_name}/${experiment_name}
mkdir -p ${default_local_dir}
CONFIG_PATH=./code/verl_agent/scripts/config
# interaction_config_path=${CONFIG_PATH}/interaction_config/gsm8k_interaction_config.yaml
backend=megatron # fsdp, fsdp2, megatron


# ===================================== Algorithm =====================================
adv_estimator=grpo
loss_mode=gspo

clip_ratio_low=3e-4
clip_ratio_high=4e-4

actor_lr=1e-6
critic_lr=2e-6
gae_gamma=1.0
gae_lam=0.95

# ===================================== Data/Model =====================================
DATA_ROOT=./dataset
MODEL_ROOT=./pretrained_models
train_files=$DATA_ROOT/RL_dataset/teacher_student_data/train.parquet
test_files=$DATA_ROOT/RL_dataset/teacher_student_data/test.parquet
knowledge_graph_path=./experiment/Agent_infer/knowledge_extract/offline_knowledge_extract/knowledge_graph.jsonl
# teacher_model_path=${MODEL_ROOT}/Qwen3-4B-Instruct-2507
# student_model_path=${MODEL_ROOT}/Qwen3-4B-Instruct-2507
# teacher_model_path=${MODEL_ROOT}/Qwen3-32B
# student_model_path=${MODEL_ROOT}/Qwen3-32B
teacher_model_path=./experiment/Teacher_SFT/Teacher_SFT_260113_MoE/train_v1/checkpoint-656
student_model_path=${MODEL_ROOT}/Qwen3-30B-A3B-Instruct-2507
student_server_ratio=0.75


max_prompt_length=$((1024 * 3))
max_response_length=$((1024 * 6))
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 6))


debug=0
if [[ $debug == 0 ]]; then
    # training config
    # num_steps_per_round=20
# ppo_mini_batch_size=32 # update num querys per step
    # group_num=8
    # save_freq=2
    # test_freq=4
    # infer_worker=32

    num_steps_per_round=1
    ppo_mini_batch_size=32 # update num querys per step
    group_num=8
    save_freq=50
    test_freq=25
    infer_worker=32
else
    # debug config
    num_steps_per_round=1
    ppo_mini_batch_size=16 # update num querys per step
    group_num=4
    save_freq=20
    test_freq=20
    infer_worker=8
fi

(( train_batch_size = $num_steps_per_round * $ppo_mini_batch_size )) # total replay buffer size.
n_resp_per_prompt_val=2 # val group num


# ===================================== Training =====================================
ppo_max_token_len_per_gpu=$((1024 * 16))
# ppo_max_token_len_per_gpu=$(((max_prompt_length + max_response_length)))

# Actor model config
ACTOR_CONFIG="
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.model.path=$teacher_model_path \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ppo_max_token_len_per_gpu"
STUDENT_CONFIG="
    actor_rollout_ref.rollout.multi_agent.enable=True \
    actor_rollout_ref.rollout.multi_agent.max_turns=15 \
    actor_rollout_ref.rollout.multi_agent.student_model_path=$student_model_path \
    actor_rollout_ref.rollout.multi_agent.student_server_ratio=$student_server_ratio \
    actor_rollout_ref.rollout.multi_agent.knowledge_graph_path=$knowledge_graph_path \
    actor_rollout_ref.rollout.agent.num_workers=$infer_worker \
    actor_rollout_ref.rollout.agent.default_agent_loop=teacher_student_agent"
ACTOR_CONFIG="$ACTOR_CONFIG $STUDENT_CONFIG"

# Megatron parallelism config
TP_SIZE=4
CP_SIZE=1
PP_SIZE=1
EP_SIZE=8
VPP_SIZE=null
ACTOR_MEGATRON_CONFIG="
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$TP_SIZE \
    actor_rollout_ref.actor.megatron.context_parallel_size=$CP_SIZE \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$PP_SIZE \
    actor_rollout_ref.actor.megatron.virtual_pipeline_model_parallel_size=$VPP_SIZE \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=$EP_SIZE \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1 \
    actor_rollout_ref.actor.megatron.param_offload=True \
    actor_rollout_ref.actor.megatron.grad_offload=True \
    actor_rollout_ref.actor.megatron.optimizer_offload=True \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.masked_softmax_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_activation_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_dropout_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype=fp32"
TP_SIZE=8
ACTOR_FSDP_CONFIG="
    actor_rollout_ref.actor.fsdp_config.strategy=$backend \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=$TP_SIZE"


if [[ $backend == "megatron" ]]; then
    CONFIG_NAME=gsm8k_multiturn_megatron_grpo_teacher_student
        ACTOR_CONFIG="$ACTOR_CONFIG $ACTOR_MEGATRON_CONFIG"
else
    # fsdp, fsdp2
    # CONFIG_NAME=gsm8k_multiturn_grpo_w_interaction
    CONFIG_NAME=gsm8k_multiturn_grpo_teacher_student
    ACTOR_CONFIG="$ACTOR_CONFIG $ACTOR_FSDP_CONFIG"
fi




# ===================================== Rollout =====================================
infer_tp=2 # infer tp >= 4
gpu_memory_utilization=0.8
ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.multi_turn.enable=true \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.n=$group_num \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val"

# ===================================== Reward =====================================
RM_infer_tp=8
# RM_MODEL_PATH=./pretrained_models/Qwen3-32B
# RM_MODEL_PATH=./pretrained_models/Qwen3-4B-Instruct-2507
RM_MODEL_PATH=./experiment/RM_SFT/RM_SFT_260129_Megatron_packing_data_v3.1_RM_Gemini/v0-20260129-150451/checkpoint-680
RM_MODEL_PATH=./code/swift_sft_v3.11.0/z_script_RM_sft/RM_SFT_260130_Megatron_packing_data_v3.2_RM_Gemini/v0-20260131-194451/checkpoint-1186
REWARD_CONFIG="
    reward_model.enable=true \
    reward_model.use_reward_loop=True \
    reward_model.model.path=$RM_MODEL_PATH \
    reward_model.model.trust_remote_code=true \
    reward_model.rollout.name=sglang \
    reward_model.rollout.tensor_model_parallel_size=$RM_infer_tp \
    reward_model.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    reward_model.num_workers=$infer_worker \
    reward_model.teacher_student_prompt_version=RM_all \
    reward_model.discretize_subjective=True \
    reward_model.discretize_objective=True \
    reward_model.turn_decay_enabled=True \
    reward_model.min_decay_rounds=6 \
    reward_model.turn_decay_gamma=0.98 \
    reward_model.use_advantage_aggregation=True \
    reward_model.score_mode=combined \
    reward_model.launch_reward_fn_async=False"
# subjective_only, objective_only, combined



NNODES=1
NGPUS=8

# gsm8k_multiturn_megatron_grpo
# gsm8k_multiturn_grpo
# gsm8k_multiturn_megatron_grpo_w_interaction

set -x

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name="$CONFIG_NAME" \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=${gae_gamma} \
    algorithm.lam=${gae_lam} \
    data.train_files=${train_files} \
    data.val_files=${test_files} \
    data.return_raw_chat=True \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=32 \
    data.truncation='error' \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.default_local_dir=${default_local_dir} \
    trainer.rollout_data_dir=${default_local_dir} \
    trainer.n_gpus_per_node=${NGPUS} \
    trainer.nnodes=${NNODES} \
    trainer.val_before_train=False \
    +trainer.validation_data_dir=${default_local_dir} \
    trainer.save_freq=${save_freq} \
    trainer.test_freq=${test_freq} \
    trainer.total_epochs=100 \
    $ACTOR_CONFIG \
    $ROLLOUT_CONFIG \
    $REWARD_CONFIG


    # $@



