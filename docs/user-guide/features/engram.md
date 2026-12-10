# Hashed n-gram memory

## Lookup ahead of the fusion

The layers call the module once:
`engram(hidden_states, input_ids, packed_seq_params, add_to_hidden_states=True)` hashes the
token IDs, looks the rows up and fuses them into the hidden states. A model that drives the
module itself can run the first two ahead of the third:

```python
result = engram.lookup(input_ids, packed_seq_params)
...
hidden_states = engram(hidden_states, add_to_hidden_states=True, lookup=result)
```

`lookup` returns an `EngramLookupResult`, which holds all the fusion needs from the row: the
rows of this rank's positions (`memory`, `[S, B, memory width]`, which carries the gradient edge
to the tables), the positions that hold a token (`valid`) and the
positions of the documents of a packed row (`cu_seqlens`). The two calls compute what the
single call computes, bit for bit. `input_ids` and `packed_seq_params` are those of the layer,
in its context-parallel layout.

- The lookup is a collective over the ranks that share the tables, and so is the return of its
  gradient. Make every result with gradients enabled when the tables train, and consume it in
  exactly one call, the same one on every rank, with the calls in the same order on every rank.
- To recompute a region that holds the fusion, pass `result.memory` to the region as one of its
  tensor arguments and rebuild the result inside it, as
  `EngramLookupResult(memory, result.valid, result.cu_seqlens)`. The region then replays the
  fusion only, and returns the gradient of the rows to the one lookup made outside it.
- The lookup has data-dependent shapes and must not run while a CUDA graph is captured.
