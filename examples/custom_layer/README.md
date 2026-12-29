# Custom layers in HybridModel

[`example.py`](example.py) builds a small `HybridModel` with a built-in attention
layer followed by a custom `GainLayer`. The example defines `GainLayer` outside
`megatron/core`. It learns one scale per hidden channel.

## Run Example

Use one CUDA GPU and a prepared Megatron **dev** container with PyTorch and
Transformer Engine. HybridModel uses Transformer Engine for its built-in layers.
See the [container setup guide](../../skills/mcore-build-and-dependency/SKILL.md)
for preparing that environment.

From the repository root inside the container, run:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=1 \
    -m examples.custom_layer.example
```

The script initializes process groups, builds the model, and uses synthetic token
IDs and next-token labels for one SGD step. No dataset or tokenizer is needed.
It checks that the loss is finite, the custom layer receives finite nonzero
gradients, and its parameters change after the update. A successful run prints
the loss and gradient norm, followed by:

```text
Success: HybridModel ran forward/backward and updated the custom layer.
```

## How to implement a custom layer

1. **Inherit `MegatronModule` and `LayerInterface`.** Call `super().__init__(config)`
   and retain `layer_number`, `pg_collection`, and `pg_collection.tp` as
   `self.layer_number`, `self.pg_collection`, and `self.tp_group`. HybridStack uses
   the supplied process groups when a custom layer needs a different context-parallel
   layout. The constructor also accepts `pp_layer_offset`, `is_mtp_layer`,
   `mtp_layer_number`, and `name`.
2. **Implement `forward`.** The inherited `forward_interface` calls the module
   through PyTorch's forward hooks. Return a tensor with the same shape as
   `hidden_states` and an empty `LayerAuxOutputs`. Apply any bias inside the layer.

   ```python
   def forward(self, hidden_states: torch.Tensor, aux_inputs: AuxInputs) -> LayerOutput:
       return hidden_states * self.gain, LayerAuxOutputs()
   ```

   `GainLayer` only needs the hidden states. Layers that need more information
   can read `aux_inputs.attention_mask`, `aux_inputs.rotary.pos_emb`,
   `aux_inputs.packed_seq_params`, `aux_inputs.padding_mask`, and
   `aux_inputs.input_ids` during both eager execution and checkpoint replay.
   Each field is optional. Token IDs can be absent on downstream pipeline stages
   and in MTP stacks.
3. **Bind the implementation through its config.** Extend `TransformerConfig`
   with a `layer_type` class variable referencing the actual layer class, plus
   any custom settings. `GainConfig` adds `gain_init`.
4. **Compose the model.** Pass an ordered `hybrid_layer_config_list` to
   `HybridModel`, mixing built-in and custom configs:

   ```python
   hybrid_layer_config_list=[
       AttentionLayerConfig.from_config(config),
       GainConfig.from_config(config),
   ]
   ```

5. **Estimate FLOPs.** Implement the instance method `estimate_flops` with an
   `include_backward=False` keyword. `GainLayer` counts one forward multiplication
   per token and hidden channel. Backward adds two multiplications per element
   and one sum across tokens per channel for the gain gradient. For seven tokens
   and 16 channels, that gives 336 multiplications and 96 additions in total.
   A custom layer with the original config-taking classmethod can still report
   forward FLOPs. Implement the instance method to report backward FLOPs. Return
   the estimate directly without running tensor operations or collectives.

`from_config` copies the normalized root settings and supplies defaults for new
fields. HybridModel creates independent config copies and modules for physical
layers. Set `num_layers` to the number of decoder layers in the list.

No module spec, symbol registration, or import into Core is needed. Custom layers
use the Python config-list API. Legacy pattern strings describe built-in layers
only. The custom layer owns any normalization or residual connection it needs.

## Migrating existing custom layers

Import the interface types from `megatron.core.transformer.layer_interface`.
HybridStack now calls `forward_interface(hidden_states, aux_inputs)` on every custom
layer. If your `forward` accepts separate keyword arguments and returns a single
tensor, migrate to the bundled `forward` shown above or add an adapter.

For example, a layer that needs only a padding mask can keep its existing
`forward` and preserve module hooks by calling `self` inside the adapter.

```python
def forward_interface(self, hidden_states: torch.Tensor, aux_inputs: AuxInputs) -> LayerOutput:
    output = self(hidden_states, padding_mask=aux_inputs.padding_mask)
    return output, LayerAuxOutputs()
```
