# 🌟 PEARL: Training Socratic Tutors with Pedagogically Aligned Reinforcement Learning

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.12](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)


> 📄 Official implementation of the paper *"PEARL: Training Socratic Tutors with Pedagogically Aligned Reinforcement Learning"*.

## 📖 Overview

**PEARL** (**PE**dagogically **A**ligned **R**einforcement **L**earning) is a unified framework for training Socratic tutoring agents that guide students through progressive, scaffolded interaction rather than simply providing answers. It combines a controllable student simulator, a pedagogically grounded multidimensional reward model, and stable multi-objective reinforcement learning.

Across four mathematics and tutoring benchmarks, PEARL improves the independent external-evaluator score of its Qwen3-30B-A3B backbone from **69.1** to **84.2**. It achieves the strongest overall result among the evaluated open-source models and narrows the gap to proprietary LLMs. Blind teacher comparisons and evaluations with alternative student simulators provide complementary evidence of pedagogical quality and cross-simulator robustness.


### 🎯 Three Core Challenges Addressed

| Challenge | Solution |
|-----------|----------|
| 🧠 Weakly controllable student simulation | Prerequisite-aware mastery tracking and cognition-decision decoupling |
| 📏 Under-specified pedagogical reward modeling | Generative reward model with eight trajectory-level evaluation dimensions |
| ⚖️ Unstable multi-objective optimization | Within-dimension reward processing and cross-dimension advantage aggregation |

## ✨ Key Features

- 🎭 **Controllable Student Simulator** — Explicitly tracks mastery in a prerequisite-aware knowledge network and separates knowledge state and a five-dimensional cognitive profile from intent planning and response realization
- 📊 **Generative Reward Model** — Evaluates complete tutoring trajectories across eight dimensions spanning correctness, pedagogical process, and affective support
- 🔄 **Multi-Objective RL** — Aggregates and discretizes rewards within each dimension, applies a turn-count penalty, and combines normalized advantages across dimensions
- 🚀 **Cold-Start SFT** — Initializes tutor policy with fundamental tutoring skills before RL
- 📈 **Multi-View Validation** — Uses an independent external evaluator, blind teacher comparisons, simulator analyses, and cross-simulator evaluation

## 🏗️ Framework Architecture

PEARL consists of three tightly integrated components:

```
┌─────────────────────────────────────────────────────────────┐
│                    🎓 PEARL Framework                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │
│  │ 🧠 Student   │  │ 📊 Generative │  │ ⚙️ Multi-Obj │   │
│  │  Simulator    │  │  Reward Model │  │  RL Training  │   │
│  │               │  │               │  │               │   │
│  │ • Knowledge   │  │ • 8-dim eval  │  │ • Cold-start  │   │
│  │   network     │  │ • Correctness │  │   SFT         │   │
│  │ • Mastery +   │  │ • Pedagogy    │  │ • Reward      │   │
│  │   profile     │  │   process     │  │   processing  │   │
│  │ • Intent +    │  │ • Affective   │  │ • Advantage   │   │
│  │   realization │  │   support     │  │   aggregation │   │
│  └───────────────┘  └───────────────┘  └───────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 📊 Main Results

### Independent External Evaluation

Gemini-3.1-Pro independently evaluates complete tutoring trajectories. PEARL improves its backbone by **15.1 points** on average and performs best among the evaluated open-source models.

| Model | Acc | Leak | Complete | Load | Guide | Meta | Adaptive | Emotion | **Avg.** | Rounds |
|-------|-----|------|----------|------|-------|------|----------|---------|----------|--------|
| GPT-5.1 | 94.1 | 51.6 | 95.2 | 94.2 | 85.5 | 80.6 | 90.0 | 94.6 | 85.7 | 6.2 |
| Gemini-3-Flash | 97.1 | 80.4 | 98.6 | 98.2 | 95.4 | 57.8 | 97.3 | 98.3 | 90.4 | 6.0 |
| DeepSeek-V3.2 | 81.6 | 61.6 | 94.1 | 89.6 | 84.3 | 45.1 | 80.9 | 91.6 | 78.6 | 6.8 |
| Kimi-K2-Instruct | 76.1 | 44.6 | 87.4 | 85.8 | 73.2 | 33.7 | 71.6 | 83.4 | 69.5 | 5.2 |
| Qwen3-235B-A22B | 83.7 | 32.2 | 93.2 | 86.5 | 68.3 | 35.8 | 72.0 | 92.4 | 70.5 | 5.2 |
| MuduoLLM-14B | 58.8 | 33.6 | 72.4 | 58.4 | 50.4 | 31.3 | 47.2 | 69.4 | 52.7 | 5.7 |
| InnoSpark-plus-72B | 58.1 | 22.1 | 67.6 | 50.5 | 38.7 | 34.0 | 40.4 | 64.9 | 47.1 | 5.2 |
| Qwen3-30B-A3B (Base) | 85.7 | 41.1 | 92.2 | 72.3 | 73.1 | 37.0 | 60.9 | 90.7 | 69.1 | 5.3 |
| **🏆 PEARL-30B (Ours)** | 88.6 | 76.5 | 94.7 | 86.9 | 77.3 | 82.6 | 73.5 | 93.3 | **84.2** | 6.9 |

### Blind Teacher Comparison

All values are percentages. Preference is computed as `Win + 0.5 × Tie`; values above 50 favor PEARL.

| Compared Tutor | Win | Tie | Loss | PEARL Preference |
|----------------|-----|-----|------|------------------|
| GPT-5.1 | 38.32 | 9.24 | 52.45 | 42.94 |
| Gemini-3-Flash | 38.10 | 6.10 | 55.80 | 41.15 |
| InnoSpark-plus-72B | 81.49 | 3.66 | 14.86 | 83.31 |
| MuduoLLM-14B | 77.74 | 3.57 | 18.69 | 79.52 |
| Qwen3-30B-A3B | 64.10 | 4.73 | 31.17 | 66.47 |

### Cross-Simulator Robustness

Under PEARL-RM evaluation, PEARL retains substantial gains when tested with alternative student simulators:

| Student Simulator | Base | PEARL | Gain |
|-------------------|------|-------|------|
| MathDial Student | 82.3 | 93.3 | +11.0 |
| SocraticLM Student | 78.6 | 93.5 | +14.9 |
| Our Simulator | 79.6 | 92.9 | +13.3 |

## 📂 Repository Structure

```
.
├── 📁 Agent_infer/              # Multi-agent dialogue sampling module
│   ├── agent/                   # Agent implementations (Teacher, Student)
│   └── inference/               # Inference utilities and reward model input
├── 📁 agent_sample_sh/          # Shell scripts for dialogue sampling
├── 📁 RL_scripts/               # Reinforcement learning training scripts
├── 📁 verl/                     # VERL framework integration
│   ├── experimental/
│   │   └── agent_loop/          # Teacher-student agent loop
│   ├── trainer/                 # PPO/GSPO trainer and configs
│   ├── workers/                 # Distributed workers (actor, rollout)
│   └── utils/                   # Utilities for reward scoring, datasets
├── 📁 experiment/               # Experiment configurations
└── 📁 pretrained_models/        # Directory for model checkpoints
```

## 🛠️ Installation

### Prerequisites

- Python 3.12
- CUDA 11.8+ (for GPU support)
- 8× NVIDIA H200 GPUs for the reported full RL training setup
- Under the reported settings, tutor, student, and reward-model inference can each run on a single NVIDIA A100 GPU


## 🚀 Quick Start

### 1️⃣ Multi-Agent Dialogue Sampling

Generate teacher-student tutoring dialogues:

```bash
cd agent_sample_sh
bash submit_bon_policy.sh
```

**Configuration** in `sample.sh`:
- `teacher_model_path` / `student_model_path` — model paths
- `simulator_type` — choose `cogsim` (full cognitive simulation), `freedom`, or `simplesim`
- Inference params: temperature, top_p, max_tokens, max_turns

### 2️⃣ Reinforcement Learning Training

Train the tutor agent with multi-objective RL:

```bash
cd RL_scripts
bash run_ray.sh
```

Key hyperparameters:
- Group size: G = 8
- Learning rate: 1e-6
- Clipping: ε_high = 4e-4, ε_low = 3e-4
- Turn-count decay: γ = 0.98
- Max generation length: 6,144 tokens
- Max interaction turns: 15

## 🧠 Student Simulator

Our controllable student simulator uses **cognition-decision decoupling**:

1. **Knowledge Decomposition** — Extracts and normalizes the knowledge units required by a problem and its reference solution, then organizes them into a directed graph using fixed prerequisite rules
2. **Mastery and Cognitive State** — Tracks node-level mastery over turns and models five profile dimensions: activeness, perseverance, comprehension, expression, and attention
3. **Response Generation** — Predicts a latent behavioral intent before generating and checking a profile-conditioned natural-language response

The simulator supports three modes:
- 🔬 `cogsim` — Full cognitive simulation with behavior prediction (most realistic)
- 🆓 `freedom` — Direct multi-turn conversation (faster)
- 📝 `simplesim` — Simplified simulation with student portrait

## 📏 Evaluation Dimensions

The generative reward model evaluates tutoring across **8 pedagogical dimensions**:

| Dimension | Description |
|-----------|-------------|
| 🎯 **Accuracy** | Mathematical and logical correctness of guidance |
| 🔒 **Leak Control** | Avoidance of answer leakage |
| ✅ **Completion** | Whether the tutoring process is complete |
| 🧩 **Cognitive Load** | Clarity and manageability of information |
| 💡 **Socratic Guidance** | Promotion of active student participation |
| 🪞 **Metacognition** | Encouragement of self-reflection |
| 🔄 **Adaptivity** | Adjustment to student's learning state |
| 💚 **Affective Support (Emotion)** | Positive and supportive learning environment |

## 📋 Dataset Format

### Input Dataset

```json
[
  {
    "id": "example_001",
    "question": "What is 2x + 3 = 7?",
    "answer": "x = 2",
    "solution": "Subtract 3 from both sides...",
    "difficulties": "Easy"
  }
]
```

### Generated Dialogue Output

```json
{
  "id": "example_001",
  "teacher_info": { "question": "...", "answer": "...", "solution": "..." },
  "student_portrait": "...",
  "conversation": [
    {"role": "teacher", "content": "..."},
    {"role": "student", "content": "..."}
  ],
  "rounds": 5,
  "final_answer": "...",
  "is_correct": true
}
```

## 📚 Benchmarks

We evaluate on multiple benchmarks covering diverse difficulty levels:

- 📐 **GSM8K** — Middle-school mathematics
- 📏 **MATH-500** — High-school mathematics
- 🎓 **MathTutorBench** — Education-oriented tutoring evaluation
- 💬 **MathDial** — Mathematical dialogue assessment

## 🙏 Acknowledgments

- Built on the [VERL](https://github.com/volcengine/verl) framework
- Uses [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang) for efficient inference
- Base model: [Qwen3-30B-A3B-Instruct-2507](https://github.com/QwenLM/Qwen3)
