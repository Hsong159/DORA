# DoRA the Explorer

## 1. Introduction

This repository contains our CS 4782/5782 project re-implementing and extending **DoRA: Weight-Decomposed Low-Rank Adaptation** by Liu et al. (2024). DoRA improves parameter-efficient fine-tuning by decomposing pretrained weights into magnitude and direction, then applying low-rank updates to the direction while separately tuning magnitude.

## 2. Chosen Result

We aimed to reproduce the paper's commonsense reasoning comparison between LoRA and DoRA, centered on **Table 1** of the original paper. This result matters because it tests the paper's main claim that weight decomposition can narrow the performance gap between LoRA-style PEFT and full fine-tuning.

## 3. GitHub Contents

`code/` contains the commonsense, diffusion, RLHF/DPO, and weight-decomposition notebooks. `data/` stores local commonsense JSON datasets and Chinese ink-wash images, while `results/` is split into `Commonsense-Results/`, `Diffusion-Chinese-painting-results/`, and `RLHF-results/`.

## 4. Re-implementation Details

We re-implemented DoRA with a custom `DoRALinear` layer that freezes the original LLaMA weights and trains only a low-rank directional update plus a separate magnitude vector. Experiments use LLaMA-family models, LoRA/DoRA ranks 16 and 32, modules `q_proj`, `k_proj`, `v_proj`, `up_proj`, and `down_proj`, and eight commonsense datasets: BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, and OBQA.

Due to compute limits, we used reduced training/evaluation subsets rather than the full paper-scale setup. We also added two extensions: SDXL Chinese ink-wash style tuning with DoRA on U-Net attention layers, and RLHF-style comparison of LoRA and DoRA using DPO on Anthropic HH-RLHF.

## 5. Reproduction Steps

Install the main dependencies:

```bash
pip install torch transformers==4.44.2 accelerate==0.34.2 datasets==2.21.0 peft sentencepiece safetensors tqdm pandas matplotlib seaborn
```

Run `code/DoRA_Reimplementation.ipynb` for commonsense reasoning, `code/Complete_Pipeline_Diffusion_DoRA_Small_Set_Chinese_Paintings.ipynb` for the diffusion extension, and `code/RLHF_ManualDPO_LoRA_vs_CustomDoRA.ipynb` for the DPO/RLHF extension. A CUDA GPU is required for practical reproduction; we used Colab G4 and H100 GPUs, where G4 costs about 8.71 compute units/hour and H100 costs about 18 compute units/hour.

Training one base model across both DoRA ranks 16 and 32 can take about 5-8 hours depending on the model and evaluation choice. H100 is roughly 20% faster than G4 in our runs, but it also consumes more Colab compute units per hour.

In `DoRA_Reimplementation.ipynb`, choose exactly one base model by uncommenting one `BASE_MODEL` line: `yahma/llama-13b-hf`, `meta-llama/Llama-2-7b-hf`, `meta-llama/Meta-Llama-3-8B`, or `yahma/llama-7b-hf`. When changing the model, also update the scheduler learning rates in `EXPERIMENTS`: LLaMA-7B uses DoRA r16 `2e-4` and r32 `1e-4`; LLaMA-13B uses r16 `3e-4` and r32 `2e-4`; LLaMA2-7B uses both ranks at `2e-4`; LLaMA3-8B uses both ranks at `1e-4`.

The notebook includes two evaluation paths: our NLL candidate-scoring evaluation and the paper-style generation/parsing evaluation. Run only one of these evaluation sections before the main experiment loop, because both define `predict_example`, `evaluate_task`, and `evaluate_all_tasks`, and the later cell will overwrite the earlier functions.

For formal runs with `MAX_TRAIN_SAMPLES = 10000` and `MAX_EVAL_SAMPLES = 200`, skip the `SMOKE_TEST_MODE` configuration cell or set `SMOKE_TEST_MODE = False`. If the smoke-test cell is run as written, it overrides the experiment to `MAX_TRAIN_SAMPLES = 64`, `MAX_EVAL_SAMPLES = 16`, one epoch, and rank 16 only.

For diffusion with DoRA, run `code/Complete_Pipeline_Diffusion_DoRA_Small_Set_Chinese_Paintings.ipynb`. Put your selected training images into directories as specified in the notebook file and install dependencies following instructions of the corresponding cells. Modify instance prompts to fit your images for both training and inference.

For `code/RLHF_ManualDPO_LoRA_vs_CustomDoRA.ipynb`, the provided `results/RLHF-results/rlhf_dpo_results.csv` was produced using LLaMA-7B with 5,000 training samples and 1,000 test samples. This RLHF/DPO run took about 2 hours on a Colab G4 GPU.


Run `DoRA_weight_decomposition.ipynb` to reproduce the weight decomposition analysis and the Figure 2-style trajectory plots.

Before running the notebook:

1. Put the whole repository in Colab or Google Drive and set `DORA_ROOT` to the folder that contains `datasets/`, `WD_figure2_5k/`, and `dora_weight_decomposition_analysis.py`.
2. Choose one `BASE_MODEL` in the configuration cell. The notebook currently defaults to `meta-llama/Meta-Llama-3-8B`, but you can switch to the same gated LLaMA checkpoints used in the main reproduction if you have access.
3. For a full run, skip the smoke-test override cell or set `SMOKE_TEST_MODE = False`; otherwise the notebook will drop to 64 train samples, 16 eval samples, one epoch, and DoRA rank 16 only.
4. Log in to Hugging Face before loading gated base models such as `meta-llama/Llama-2-7b-hf` or `meta-llama/Meta-Llama-3-8B`.


## 6. Results/Insights

Under our constrained setup, DoRA was generally competitive with LoRA and often improved average commonsense accuracy at higher rank: for LLaMA-13B, LoRA reached 76.4 average accuracy, DoRA-r16 reached 77.1, and DoRA-r32 reached 77.9. For LLaMA-3-8B, DoRA-r32 reached 81.5 average accuracy compared with LoRA's 81.2.

In the diffusion extension, DoRA better supported global style adaptation to Chinese ink-wash painting. In the DPO extension, `results/RLHF-results/rlhf_dpo_results.csv` shows LoRA-r32 with the highest reward accuracy and DoRA-r32 with the strongest reward margin, while reward-based metrics were more informative than raw log probability.

## 7. Conclusion

Our re-implementation supports the main intuition behind DoRA: separating direction and magnitude can make PEFT more expressive than standard LoRA under similar parameter budgets. The project also showed that compute constraints affect reproduction fidelity, but scaled experiments and extensions can still reveal useful differences between adaptation methods.

## 8. References

Liu, S. Y., Wang, C. Y., Yin, H., Molchanov, P., Wang, Y. C. F., Cheng, K. T., & Chen, M. H. (2024). **DoRA: Weight-Decomposed Low-Rank Adaptation**. arXiv:2402.09353.

Image datasets for diffusion: 

Traditional Chinese Landscape Painting Dataset: https://github.com/alicex2020/Chinese-Landscape-Painting-Dataset/tree/main

TU-Belin Dataset: https://www.kaggle.com/datasets/zara2099/tu-berlin-hand-sketch-image-dataset

Additional resources: Anthropic HH-RLHF dataset; Hugging Face Transformers, PEFT, Diffusers, and PyTorch.


## 9. Acknowledgements

This project was completed as part of Cornell CS 4782/5782 coursework. We thank the course staff for guidance and the authors of DoRA for releasing the paper and implementation details that made this reproduction possible.
