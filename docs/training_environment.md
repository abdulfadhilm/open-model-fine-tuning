# Training Environment

## 1. Training Strategy

Model fine-tuning was performed using Google Colab with an NVIDIA Tesla T4 GPU.

The local Windows environment is intended for application development,
dataset inspection, experiment management, testing and documentation.

## 2. Selected Model

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Architecture: Qwen2ForCausalLM
- Parameters: 494,032,768
- Model license: Apache-2.0
- Trust remote code: Disabled

## 3. Dataset

- Dataset: databricks/databricks-dolly-15k
- Original records: 15,011
- Selected records: 500
- Training examples: 450
- Evaluation examples: 50
- Selection seed: 42
- Split seed: 42
- Split ratio: 90/10

The dataset contains instruction, context, response and category fields.

The instruction and optional context are used to construct prompts.
The response is used as the assistant completion.

Dataset license: CC BY-SA 3.0.

Attribution and applicable share-alike requirements must be respected
when distributing adapted dataset material.

## 4. Fine-Tuning Method

LoRA (Low-Rank Adaptation).

The base model remains frozen while the configured adapter parameters
are trained.

### LoRA Settings

- Rank: 8
- Alpha: 16
- Dropout: 0.05
- Target modules: q_proj, k_proj, v_proj, o_proj
- Bias: none
- Task type: CAUSAL_LM
- Trainable parameters: 1,081,344
- Total parameters after adapter attachment: 495,114,112
- Trainable parameter percentage: 0.2184%

## 5. Training Settings

- Epochs: 1
- Learning rate: 0.0002
- Microbatch size: 1
- Gradient accumulation: 4
- Effective batch size: 4
- Maximum sequence length: 2,048
- Warmup steps: 5
- Weight decay: 0.01
- Learning rate scheduler: cosine
- Precision: FP16
- BF16: Disabled
- Gradient checkpointing: Enabled
- Random seed: 42
- Evaluation ratio: 0.1
- Packing: Disabled
- Completion-only loss: Enabled

Four examples required context shortening to fit the sequence limit.
Original assistant completions were preserved.

All 450 training and 50 evaluation examples passed the final
sequence-length and supervision checks.

## 6. Training Hardware

- Environment: Google Colab
- GPU: NVIDIA Tesla T4
- GPU memory: 14.56 GB
- Peak allocated GPU memory: 1.196 GB

## 7. Resolved Colab Package Versions

The verified training environment used:

- Python: 3.13.18
- PyTorch: 2.14.1+cu130
- Transformers: 5.24.1
- PEFT: 0.22.0
- TRL: 1.20.0
- Datasets: 5.0.1
- Accelerate: 1.16.0
- Tokenizers: 0.23.3
- Safetensors: 0.8.0

The Colab runtime's CUDA-compatible PyTorch installation was retained.

## 8. Actual Training Results

The one-epoch LoRA training run completed successfully.

- Training steps: 113
- Trainer-reported runtime: 203.6374 seconds
- Actual wall-clock duration: 204.47 seconds
- Trainer-reported training loss: 1.987300
- Final logged training loss: 1.867535
- Validation loss: 1.851954
- Mean token accuracy: 0.614993

The trained adapter and tokenizer were saved successfully.

## 9. Baseline and Fine-Tuned Evaluation

Both models were evaluated using the same 50 held-out examples
and completion-only labels.

| Metric | Base Model | Fine-Tuned Model |
| --- | ---: | ---: |
| Evaluation loss | 2.334950 | 1.851954 |
| Mean token accuracy | 0.588990 | 0.614993 |

Evaluation loss decreased by 20.69% relative to the base model.

This result indicates improved next-token prediction on this
particular held-out evaluation set.

It does not establish general-purpose improvement or guarantee
better factual accuracy across unrelated tasks.

Generated response comparisons also showed differences in answer
length, relevance and completeness. Further qualitative evaluation
is necessary.

## 10. Adapter Persistence

The trained adapter was backed up to Google Drive.

The saved adapter was independently reloaded using the original
base model and successfully generated a response.

Saved artifacts include:

- adapter_config.json
- adapter_model.safetensors
- tokenizer.json
- tokenizer_config.json
- chat_template.jinja
- experiment_metadata.json
- evaluation_comparison.json

## 11. Reproducibility

Future experiments should record:

- Python version
- PyTorch version
- CUDA version
- GPU model and available memory
- Transformers version
- PEFT version
- TRL version
- Datasets version
- Accelerate version
- Model identifier
- Dataset identifier and license
- Dataset selection and split seeds
- Training configuration
- Dataset preprocessing and truncation details
- Actual training results
- Evaluation results
- Adapter artifact location
