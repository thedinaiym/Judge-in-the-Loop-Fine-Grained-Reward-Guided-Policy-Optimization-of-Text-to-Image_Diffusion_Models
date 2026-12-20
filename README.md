# Judge-in-the-Loop

**Fine-Grained Reward-Guided Policy Optimization of Text-to-Image Diffusion Models**  
[Dinaiym Dubanaeva](https://github.com/thedinaiym) · [AIST 2026 · Computer Vision, CCIS](https://aistconf.org/program/accepted/)

[LoRA adapter](https://huggingface.co/thedinaiym/judge-in-the-loop-flux-lora) · [Run configuration](results/config_final.yaml) · [Training log](results/train.log) · [Step metrics](results/metrics.jsonl)

**FLUX.1-dev** generates three images per prompt. A frozen **Q-Judger** scores them, and Group Relative Policy Optimization (GRPO) uses those scores to update a rank-64 LoRA adapter. The generator and judge take turns on one 80 GB NVIDIA A100.

> **Preliminary result** — All 30 images received a usable reward in 10 training steps over 1.86 hours. Mean reward rose from 21.00 to 44.44, but each step used a different prompt. The run cannot establish whether image quality improved.

[Check the results](#check-the-results-without-a-gpu) · [Run training](#run-the-training-loop) · [Cite this work](#citation)

## How the training loop works

1. **Generate.** [The policy](src/policy.py) samples three 512 × 512 images using six noisy Euler steps. It saves the latent trajectories and their log probabilities.
2. **Score.** [The judge](src/judger.py) uses the prompt's `dims_en` annotations to select relevant dimensions. It scores each image while the generator is in CPU memory.
3. **Aggregate.** [The scoring code](src/qjudger_official/score_utils.py) maps grades 0, 1 and 2 to 0, 60 and 100. It averages available scores within categories, then within dimensions, then across dimensions. A zero counts. A missing score is excluded.
4. **Update.** [The trainer](src/trainer.py) compares each image's scalar reward with the other rewards for that prompt. It recomputes trajectory log probabilities, applies the clipped GRPO objective with a reference penalty, and updates only the adapter.

[Qwen-Image-Bench](https://arxiv.org/abs/2605.28091) defines 56 criteria across five dimensions. The run used equal weights for the available dimensions. Training with custom weights for individual criteria remains an open experiment.

## What the run showed

| Measurement | Observed value |
| --- | ---: |
| Prompts × samples per prompt | 10 × 3 |
| Images with a usable total reward | 30 / 30 |
| Mean ± sample SD of the 10 step means | 32.11 ± 11.62 |
| Trainable parameters | 74,711,040 (0.624%) |
| Gradient norm before clipping | 331.7–763.8 |
| Mean time per step, excluding initial loading | 670 seconds |

### How much does a reward gap matter?

For each prompt, the trainer computes `(reward - group_mean) / (group_std + 1e-6)` using the population standard deviation. Two groups from the log show what this changes.

| Step | Image rewards | Range | Normalized advantages |
| ---: | --- | ---: | --- |
| 4 | 49.00, 51.67, 51.67 | 2.67 | −1.414, +0.707, +0.707 |
| 7 | 6.67, 54.17, 55.00 | 48.33 | −1.414, +0.689, +0.725 |

The reward range at step 7 was **18 times as wide**, yet the lowest-scoring images received almost identical advantages. The actual parameter updates also depend on the trajectory gradients.

### What does a successful parse mean?

A usable total can hide missing dimensions. At step 7, the reported dimension means average to **23.33**, while the image rewards average to **38.61**. This can happen when different images have different valid dimensions. The logs omit the per-image validity masks needed to reconstruct each average.

## Check the results without a GPU

Clone the repository and run the following commands in Bash. The analysis uses only the Python standard library.

```bash
git clone https://github.com/thedinaiym/Judge-in-the-Loop-Fine-Grained-Reward-Guided-Policy-Optimization-of-Text-to-Image_Diffusion_Models.git judge-in-the-loop
cd judge-in-the-loop
```

The [reported revision](https://github.com/thedinaiym/Judge-in-the-Loop-Fine-Grained-Reward-Guided-Policy-Optimization-of-Text-to-Image_Diffusion_Models/tree/ec088c79454a326ae643289d79ccfbe3182e3797) contains five earlier step-zero records. The final ten rows of `metrics.jsonl` match the complete run in `train.log`.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from statistics import mean, stdev

lines = Path("results/metrics.jsonl").read_text(encoding="utf-8").splitlines()
rows = [json.loads(line) for line in lines if line.strip()][-10:]
assert [row["step"] for row in rows] == list(range(10))

rewards = [row["mean_reward"] for row in rows]
seconds = sum(row["step_sec"] for row in rows)
parsed = sum(round(3 * row["parse_rate"]) for row in rows)
print(f"Mean and sample SD: {mean(rewards):.2f} +/- {stdev(rewards):.2f}")
print(f"Usable rewards: {parsed}/30")
print(f"Training time: {seconds / 3600:.2f} hours")
PY
```

Expected output for the ten-step run

```text
Mean and sample SD: 32.11 +/- 11.62
Usable rewards: 30/30
Training time: 1.86 hours
```

## Run the training loop

The recorded run used **one 80 GB A100**, bfloat16 model weights, and enough system RAM to move the inactive model to the CPU. Even a three-step smoke test loads both models.

### 1. Prepare the environment

From the repository root, create an isolated environment. Use a PyTorch build compatible with your GPU and CUDA setup. The [adapter card](https://huggingface.co/thedinaiym/judge-in-the-loop-flux-lora) records PyTorch 2.12.0+cu130, Diffusers 0.39.0, Transformers 5.13.0 and PEFT 0.19.1. The [requirements file](requirements.txt) specifies minimum versions for several packages.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Configure the models and data

Obtain access to [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and download the generator and [Q-Judger](https://huggingface.co/Qwen/Qwen-Image-Bench) checkpoints. Copy the recorded configuration so that your edits leave the original intact.

```bash
cp results/config_final.yaml config.local.yaml
```

Edit these fields in `config.local.yaml`.

| Field | What to set |
| --- | --- |
| `policy.model` | Local FLUX.1-dev directory containing the Diffusers pipeline |
| `judger.model` | Local Q-Judger model and processor directory |
| `output.dir` | A fresh directory for each run, such as `./outputs/grpo-01` |

Keep `prompts.dataset` set to `Qwen/Qwen-Image-Bench`. Check the startup log for **1,000 prompts** from the [benchmark test split](https://huggingface.co/datasets/Qwen/Qwen-Image-Bench). If loading fails, [the training script](src/train.py) falls back to example prompts. A fallback run uses different data.

### 3. Start a run

For a three-step smoke test, run

```bash
python src/train.py --config config.local.yaml --smoke
```

For the ten-step experiment, choose a fresh `output.dir` first. The logger appends to an existing metrics file. Use a new path for the console log as well.

```bash
set -o pipefail
python -u src/train.py --config config.local.yaml 2>&1 | tee grpo-01.log
```

The output directory contains `metrics.jsonl`, periodic adapter checkpoints and the final `lora_final/` directory. The console log captures the individual rewards and gradient norms.

### Reference settings

| Component | Value |
| --- | --- |
| Seed | 42 |
| LoRA | Rank 64, alpha 64, dropout 0 |
| Attention projections | `to_q`, `to_k`, `to_v`, `to_out.0` |
| Generation | 512 × 512, 6 steps, guidance 3.5, noise scale 0.15 |
| Judge | Frozen Q-Judger (Qwen3.6-27B), 512 new tokens per call |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01 |
| GRPO | Ratio clip 0.2, reference coefficient 0.04, gradient norm limit 1.0 |

## Evaluation limits

`mean_kl` averages the log-probability difference between the current and reference policies on three sampled trajectories. It fell from 213.3 at step 4 to zero at step 5. A zero estimate on three samples does not establish that the policies are identical.

The training prompts came from a benchmark test split. A fair follow-up would compare the frozen generator, the current adapter and an adapter trained with targeted weights on the same unseen prompts and seeds. Blinded human comparisons and [GenEval](https://arxiv.org/abs/2310.11513) could assess quality independently of Q-Judger.

## Citation

```bibtex
@misc{dubanaeva2026judgeintheloop,
  author = {Dubanaeva, Dinaiym},
  title  = {Judge-in-the-Loop: Fine-Grained Reward-Guided Policy Optimization of Text-to-Image Diffusion Models},
  year   = {2026},
  url    = {https://github.com/thedinaiym/Judge-in-the-Loop-Fine-Grained-Reward-Guided-Policy-Optimization-of-Text-to-Image_Diffusion_Models},
  note   = {Code and training logs, revision ec088c7}
}
```

## References and licenses

The implementation draws on [LoRA](https://arxiv.org/abs/2106.09685), [GRPO](https://arxiv.org/abs/2402.03300), [Flow-GRPO](https://arxiv.org/abs/2505.05470) and [DanceGRPO](https://arxiv.org/abs/2505.07818).

The [Qwen scoring utilities](src/qjudger_official/) come from [Qwen-Image-Bench](https://github.com/QwenLM/Qwen-Image-Bench) under Apache 2.0. See [third-party notices](third_party/) and the [FLUX.1-dev model terms](https://huggingface.co/black-forest-labs/FLUX.1-dev) for the applicable conditions.
