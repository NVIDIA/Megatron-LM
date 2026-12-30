# Bridge recipe verification cards

Each `card.yaml` sits next to the model's `recipes/` directory. Use the top-level
`items` to choose a Megatron-LM recipe. Use `bridge_cards` to look up earlier
measurements in Megatron-Bridge. The two sections track different runs.

| Model | Native recipe types |
| --- | --- |
| [Beam 1.0](beam/card.yaml) | LoRA |
| [DeepSeek-V3 and Moonlight](deepseek/deepseek_v3/card.yaml) | Pretraining, Moonlight SFT and LoRA |
| [DeepSeek-V4-Flash](deepseek/deepseek_v4/card.yaml) | Proxy pretraining |
| [DeepSeek-V4.1-Flash](deepseek/card.yaml) | Proxy and full-model pretraining |
| [EXAONE 4.5 VL](exaone/exaone45/card.yaml) | LoRA |
| [K-EXAONE 2.0](exaone/exaone_moe/card.yaml) | LoRA |
| [DiffusionGemma](gemma/card.yaml) | Block-diffusion SFT |
| [Gemma 4 VL](gemma/gemma_vl/card.yaml) | LoRA |
| [GLM-5 and GLM-5.2](glm/glm5/card.yaml) | LoRA |
| [Inkling 2 Small](inkling/inkling2/card.yaml) | Text and image-text LoRA |
| [Llama 3, 3.1 and 3.2](llama/card.yaml) | Pretraining, SFT and LoRA |
| [MiniMax-M3](minimax/minimax_m3/card.yaml) | Text pretraining and SFT |
| [Muse Glimmer](muse/muse_glimmer/card.yaml) | Image-text pretraining and LoRA |
| [Muse Spark Open](muse/muse_spark_open/card.yaml) | Proxy pretraining, text and image-text LoRA |
| [Nemotron 3 and 3.5 Lightning](nemotron/nemotron_3/card.yaml) | Pretraining, SFT and LoRA |
| [Qwen3.5](qwen/qwen35/card.yaml) | Text and vision-language pretraining, SFT and LoRA |

## Choose a native recipe

Look up an accelerator in `verification_index.training`, then open the corresponding
workflow and accelerator under `items`. The `peft` workflow uses LoRA. Each variant
gives the factory, total GPU count, precision and batch sizes. The parallelism
fields `tp`, `pp`, `cp` and `ep` mean tensor, pipeline, context and expert parallelism.
When present, `vpp` gives the virtual pipeline size.
The model section identifies the Hugging Face checkpoint. A variant's `hf_id`
selects the checkpoint when the directory contains more than one.

An `unverified` status means the card does not establish a native training result
for that workload. A recipe can still be useful for configuration or proxy tests.
Check the recipe docstring for hardware limits, required environment variables,
dataset access and checkpoint preparation.

From the repository root in the training environment, copy a variant's `recipe`
into the [native runner](../../../examples/bridge/recipes/run_recipe.py). For
example, inspect the Llama 3.2 1B configuration with access to the gated model config.

```bash
python examples/bridge/recipes/run_recipe.py --dry-run \
    --recipe megatron.bridge.models.llama.recipes.h100.llama:llama32_1b_pretrain_1gpu_h100_bf16_config
```

A dry run validates the configuration without allocating a training job.
For LoRA, supply `checkpoint.pretrained_checkpoint=/path/to/imported/checkpoint`.
If the variant lists a `forward_step`, pass it as a trailing `forward_step=module:function`
override. DiffusionGemma has its own `training_function`. Call it with the objects
returned by `recipe` and `data_config` instead of using the standard runner.

## Interpret historical results

Each entry under `bridge_cards` links to a pinned
[Megatron-Bridge verification card](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/0ccde23a411049f90314d24d2ebb05a0b1cb753c/examples/model_verification_cards).
Its `model_level` summarizes the original conversion, forward-pass and inference checks.
Find a training run under the same workflow and hardware in the linked card for
the exact command, input revisions, overrides and expected result. The recorded
environment gives the source card's defaults. An individual run can specify a
different commit or container in the source card.

Historical records use the source recipe name. When a name changed, `native_recipe`
identifies the corresponding factory. Always compare the checkpoint, GPU layout,
routing, data and precision before reusing a result. For example, the DeepSeek-V3
benchmark used eight pipeline stages and forced routing. The native recipe with
the same name uses sixteen stages and natural routing.

The timing and throughput fields retain the source run's units and measurement
window. Functional checks measure that workload only. A missing entry means the
migration found no corresponding card command. To mark a native workload verified,
record its own command, revision, environment, inputs and measurements and update
the training index.
