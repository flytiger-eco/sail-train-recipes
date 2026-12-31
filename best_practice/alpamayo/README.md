# Alpamayo on Zhenwu M890

| Model and training loop | Trainable parameters | Cards | Guide |
|---|---|---|---|
| Alpamayo R1 10B | Stage 1 VLM, then Stage 2 trajectory expert | 4 tested | [R1 fine-tuning](alpamayo1/Alpamayo1SFT/README.md) |
| Alpamayo R1 and 1.5 open-loop GRPO | Discrete action tokens with motion reward or joint reasoning and motion reward | 5 assigned on 8 visible cards | [Cosmos-RL configuration](alpamayo1_x/OpenLoopRL/README.md) |
| Alpamayo 1.5 navigation SFT | Stage 1 VLM, then Stage 2 trajectory expert | 8 | [Navigation fine-tuning](alpamayo1.5/Alpamayo1.5SFT/README.md) |
| Alpamayo 2 Edge driving SFT | Joint VLM and trajectory expert | 8 | [Joint fine-tuning](alpamayo2/Alpamayo2Edge/README.md) |
| Alpamayo 1.5 10B with AlpaGym | Diffusion expert and action projections. The VLM stays frozen. | 4 policy, 1 rollout, 1 renderer | [Build NuRec and run Flow-GRPO](alpamayo1.5/Alpamayo.AlpaGym/README.md) |
| Alpamayo 2 Super 34B | Stage-1 supervised VLM fine-tuning. The diffusion expert stays frozen. | 8 or 16 | [Build the SFT image and launch ZeRO-3](alpamayo2/Alpamayo2Super/README.md) |

Run the commands in each guide from the repository root unless indicated otherwise. Build a separate image per recipe. The navigation and Edge launchers track [NVlabs revision 3676cab](https://github.com/NVlabs/alpamayo-recipes/tree/3676cab55a1ea8f33cd0629b3dbe2d235b04e0f6). They use SDK PyTorch 2.10 and vendor attention libraries in place of the upstream PyTorch 2.8 CUDA wheels. The commands below describe a test protocol. Only tables with recorded runs represent measured performance.

## Other upstream workflows

The [upstream recipe tree](https://github.com/NVlabs/alpamayo-recipes/tree/3676cab55a1ea8f33cd0629b3dbe2d235b04e0f6/recipes) also includes the following workflows. None of these rows has a measured M890 run in this update.

| Directory | Scope |
|---|---|
| `alpamayo_distillation` | 1 and 1.5 student distillation with optional expert SFT and RL |
| `alpamayo1_5_speculative_decoding` | Domino and DFlash2 draft training |
| `alpamayo2edge_robotics_sft` | Robotics waypoint tuning |
| `alpamayo2edge_moe` | Edge mixture of experts |
| `alpamayo1_5_quant` | Quantization |
| `alpamayo1_x_edgellm`, `alpamayo2edge_edgellm`, `alpamayo2edge_cpp` | Deployment and inference |

AlpaGym comes from a separate [closed-loop simulation project](https://github.com/NVlabs/alpagym). Its rewards and throughput cannot be compared directly with offline GRPO. The navigation example also leaves other 1.5 tasks such as LingoQA untested.

## Four-card measurements

These are 12-update integration tests. Each uses BF16, seed 42, one sample per card, gradient accumulation 1 and two loader workers per rank. Training includes scheduler warmup. Median step time is measured between consecutive Docker loss log timestamps, excluding the first update and intervals crossing evaluation. Data loading and host stalls count. These short windows are sensitive to storage and CPU contention.

| M890 run | Train loss reported by Trainer | Median seconds/update | Samples/s | Timed intervals |
|---|---:|---:|---:|---:|
| R1 VLM | 1.792628 | 1.902710 | 2.102 | 11 |
| R1 expert | 0.788984 | 0.650214 | 6.152 | 11 |
| 1.5 navigation VLM | 2.125163 | 1.796502 | 2.227 | 11 |
| 1.5 navigation expert | 0.911442 | 0.652180 | 6.133 | 11 |
| 2 Edge joint | 2.021794 | 1.019137 | 3.925 | 9 |

R1 uses PAI chunk 0 for training with chunk 1 configured for validation. Navigation uses 20 overfit examples from 19 clips. The compact archives retain selected camera and egomotion records from the original PAI chunks. Edge uses a small navigation and reasoning split with 15 training and 4 validation events. Edge validation loss at steps 0, 4, 8 and 12 was 2.274125, 2.273776, 2.268663 and 2.270972. No held-out trajectory accuracy was established. Stage 2 starts from the corresponding host's step-12 Stage 1 checkpoint.

To reproduce the short schedule with the eight-card examples, expose four devices only and pass `-e CARDS=4 -e OMP_NUM_THREADS=4` to Docker. Use fresh run names. For navigation append these Hydra arguments to each stage, with STAGE1_CKPT pointing at checkpoint-12 for Stage 2.

```bash
short=(++trainer.max_steps=12 ++trainer.disable_tqdm=true trainer.logging_steps=1
       trainer.gradient_accumulation_steps=1 trainer.dataloader_num_workers=2
       trainer.save_steps=12 ++trainer.save_only_model=true)
run_nav 1 nav-short "${short[@]}"
STAGE1_CKPT=/runs/nav-short/checkpoint-12 run_nav 2 expert-short "${short[@]}"
run_edge edge-short trainer.max_steps=12 "${short[@]:1}" trainer.eval_on_start=true \
  trainer.eval_strategy=epoch trainer.save_strategy=steps
```

Keep the container or capture timestamped logs before removal. Edge saves trainer_state.json directly under its run directory. For the two-stage examples use the checkpoint directory.

```bash
docker logs --timestamps "$CONTAINER" >train.log 2>&1
python3 best_practice/alpamayo/sft_metrics.py "$STATE" train.log --global-batch 4
```

## Paired SFT runs

H200 is the reference host label in this comparison. Its physical SKU is unverified. On this host nvidia-smi reports NVIDIA L20X with 143771 MiB and compute capability 8.9 while PyTorch reports 9.0. Both hosts ran identical short schedules on matching input files. NVIDIA used the 26.01 PyTorch container, its native kernels and an isolated nvtx 0.2.17 package to support DeepSpeed range annotations.

| Task | H200 host median seconds | M890 samples/s over timed intervals | H200 host samples/s over timed intervals | Maximum absolute logged loss difference |
|---|---:|---:|---:|---:|
| R1 VLM | 1.826774 | 2.1063 | 2.0304 | 0.0047 |
| R1 expert | 0.493266 | 6.1514 | 2.4916 | 0.0053 |
| 1.5 navigation VLM | 1.791676 | 1.9294 | 1.7789 | 0.0063 |
| 1.5 navigation expert | 0.833616 | 4.0174 | 2.1947 | 0.0080 |
| 2 Edge joint | 1.512852 | 3.4091 | 1.9749 | 0.0255 |

These rates divide total timed samples by total interval seconds. Slow batches matter here. In the reference R1 expert run the 11 intervals range from 0.398 to 4.114 seconds. A comparison based on the median alone reverses the ordering for this task. Repeat on dedicated hosts with identical data staging before attributing differences to hardware. The last Edge validation loss on the reference was 2.280558. Its initial loss was 2.278293, already different from the M890 starting point.

## Comparing two hosts

Use the same source revisions, initial weight hashes, processor, clip IDs, timestamps, cameras, seed, optimizer schedule, global batch and update count. Capture the resolved configuration and the output of `ppu-smi` or `nvidia-smi` alongside `torch.cuda.get_device_properties(0)` in the container. Resolve inconsistent hardware labels before publishing a comparison.

For SFT, record the training loss by optimizer step. Evaluate each checkpoint on the same held-out events and report trajectory displacement errors where supported. An overfit demo checks training only. For AlpaGym, replay the same scenes and seeds, then compare per-scene reward, completion and collision metrics. Keep rollout count and the policy, rollout and renderer allocation fixed.

For throughput, exclude startup, evaluation and checkpoint writes. Report the median step time, number of timed steps and peak memory per card. SFT samples/s equals cards × microbatch × gradient accumulation divided by seconds per optimizer update. Compare the same attention and recomputation settings first and report hardware-tuned runs separately.
