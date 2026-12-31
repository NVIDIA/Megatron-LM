// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
// BSD-3-Clause, see LICENSE.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <type_traits>

namespace {
constexpr int Threads = 256;
constexpr int Selected = 512;
constexpr int Capacity = 1024;
constexpr int Tokens = 4 * Selected + 3;
using Key = uint32_t;
using SampleSort = cub::BlockRadixSort<Key, Threads, 4>;
using CandidateSort = cub::BlockRadixSort<Key, Threads, 4, int>;
using SpecialSort = cub::BlockRadixSort<uint64_t, Threads, 2>;
using Reduce = cub::BlockReduce<int, Threads>;

struct Storage {
  union {
    SampleSort::TempStorage sample;
    CandidateSort::TempStorage candidates;
    SpecialSort::TempStorage special;
    Reduce::TempStorage reduce;
  } work;
  Key pivot;
  int greater, inclusive, special, remaining;
  int histogram[256], warp_greater[8], warp_equal[8], ids[Capacity];
};

__device__ Key radix_key(float value) {
  Key bits = __float_as_uint(value);
  return bits ^ (int32_t(bits) < 0 ? ~0u : 0x80000000u);
}

__device__ Key selection_key(float value) {
  // ATen ranks all NaNs highest during membership selection.
  return isnan(value) ? ~0u : radix_key(value);
}

// Choose a pivot from an evenly spaced sample. Validate its rank on all columns
// before discarding anything. On a miss, compute the exact kth key by radix.
template <int Items>
__device__ int compact(const float* scores, int width, Storage& s) {
  int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  int warp_width = ((width + Threads - 1) / Threads) * 32;
  Key keys[Items];
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int column = warp * warp_width + j * 32 + lane;
    keys[j] = j * 32 < warp_width && column < width ? selection_key(scores[column]) : 0;
  }
  Key sample[4];
  for (int j = 0; j < 4; ++j)
    sample[j] = selection_key(scores[(4 * thread + j) * width / Capacity]);
  SampleSort(s.work.sample).SortDescending(sample);
  int rank = 768 * Capacity / width;
  if (thread == rank / 4) s.pivot = sample[rank % 4];
  __syncthreads();
  Key pivot = s.pivot;
  int greater = 0, inclusive = 0;
  for (int j = 0; j < Items; ++j) {
    greater += keys[j] > pivot;
    inclusive += keys[j] >= pivot;
  }
  greater = Reduce(s.work.reduce).Sum(greater);
  __syncthreads();
  inclusive = Reduce(s.work.reduce).Sum(inclusive);
  if (thread == 0) {
    s.greater = greater;
    s.inclusive = inclusive;
  }
  __syncthreads();
  if (s.greater > Capacity || s.inclusive < Selected) {
    Key prefix = 0, mask = 0;
    int remaining = Selected;
    for (int shift = 24; shift >= 0; shift -= 8) {
      s.histogram[thread] = 0;
      __syncthreads();
      for (int j = 0; j < Items; ++j) {
        Key key = keys[j];
        if (key && (key & mask) == prefix) atomicAdd(&s.histogram[(key >> shift) & 255], 1);
      }
      __syncthreads();
      if (thread == 0) {
        int byte = 255;
        while (byte > 0 && remaining > s.histogram[byte]) remaining -= s.histogram[byte--];
        s.pivot = prefix | (Key(byte) << shift);
        s.remaining = remaining;
      }
      __syncthreads();
      prefix = s.pivot;
      remaining = s.remaining;
      mask |= Key(255) << shift;
    }
    pivot = prefix;
    if (thread == 0) s.greater = Selected - remaining;
    __syncthreads();
  }

  // Stable column order inside each warp and across warp sections. If ties
  // straddle kth, only their first occurrences have membership in ATen top-k.
  int better = 0, equal = 0;
  for (int j = 0; j < Items; ++j) {
    better += __popc(__ballot_sync(~0u, keys[j] > pivot));
    equal += __popc(__ballot_sync(~0u, keys[j] == pivot));
  }
  if (!lane) {
    s.warp_greater[warp] = better;
    s.warp_equal[warp] = equal;
  }
  __syncthreads();
  int put = 0, before_equal = 0;
  for (int w = 0; w < warp; ++w) {
    put += s.warp_greater[w];
    before_equal += s.warp_equal[w];
  }
  int budget = max(0, Selected - s.greater);
  put += min(before_equal, budget);
  Key earlier_lanes = (1u << lane) - 1;
  for (int j = 0; j < Items; ++j) {
    Key tied = __ballot_sync(~0u, keys[j] == pivot);
    bool take = keys[j] > pivot ||
                (keys[j] == pivot && before_equal + __popc(tied & earlier_lanes) < budget);
    Key vote = __ballot_sync(~0u, take);
    if (take) s.ids[put + __popc(vote & earlier_lanes)] = warp * warp_width + j * 32 + lane;
    put += __popc(vote);
    before_equal += __popc(tied);
  }
  __syncthreads();
  return max(Selected, s.greater);
}

template <int Items>
__global__ void select_rows(const float* scores, int width, const int64_t* bases,
                            const int64_t* starts, const int64_t* ends, int* tokens) {
  __shared__ Storage s;
  const int row = blockIdx.x, thread = threadIdx.x;
  scores += size_t(row) * width;
  tokens += size_t(row) * Tokens;
  int count = width;
  if constexpr (Items > 4) {
    count = compact<Items>(scores, width, s);
  }
  Key keys[4];
  int ids[4];
  for (int j = 0; j < 4; ++j) {
    int index = 4 * thread + j;
    ids[j] = index < count ? (Items <= 4 ? index : s.ids[index]) : 0;
    keys[j] = index < count ? selection_key(scores[ids[j]]) : 0;
  }
  CandidateSort(s.work.candidates).SortDescending(keys, ids);
  if (thread == 0) s.special = 0;
  if (thread == Selected / 4 - 1) s.pivot = keys[3];
  __syncthreads();
  if (thread < Selected / 4) {
    bool special = false;
    for (int j = 0; j < 4; ++j) {
      s.ids[4 * thread + j] = ids[j];
      special |= keys[j] == ~0u || keys[j] == 0x80000000u || keys[j] == 0x7fffffffu;
    }
    if (special) atomicOr(&s.special, 1);
  }
  __syncthreads();
  if (s.special) {
    // ATen's final stable radix sort sees original NaN payloads, equivalent
    // signed zeros, and strictly-greater columns before ties at the cutoff.
    uint64_t pairs[2];
    for (int j = 0; j < 2; ++j) {
      int col = s.ids[2 * thread + j];
      float x = scores[col];
      Key order = (Key(selection_key(x) != s.pivot) << 16) | (width - 1 - col);
      pairs[j] = (uint64_t(x == 0 ? 0x80000000u : radix_key(x)) << 32) | order;
    }
    SpecialSort(s.work.special).SortDescending(pairs);
    for (int j = 0; j < 2; ++j) s.ids[2 * thread + j] = width - 1 - int(pairs[j] & 65535);
    __syncthreads();
  }
  for (int index = thread; index < Selected; index += Threads) {
    int column = s.ids[index];
    s.ids[index] = scores[column] == -CUDART_INF_F ? -1 : int(bases[column]);
  }
  __syncthreads();
  for (int index = thread; index < 4 * Selected; index += Threads) {
    int base = s.ids[index / 4];
    tokens[index] = base < 0 ? -1 : base + index % 4;
  }
  if (thread < 3) {
    int64_t end = ends[row];
    int tail = (end - starts[row]) & 3;
    tokens[4 * Selected + thread] = thread < tail ? int(end - tail + thread) : -1;
  }
}

void select_out(const at::Tensor& scores, const at::Tensor& bases, const at::Tensor& starts,
                const at::Tensor& ends, const at::Tensor& tokens) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.is_contiguous() &&
                  scores.dim() == 3 && scores.size(0) == 1,
              "Expected contiguous [1,rows,pools] CUDA FP32 scores");
  auto rows = scores.size(1), width = scores.size(2);
  TORCH_CHECK(width >= Selected && width <= 16384 && rows > 0 && rows <= INT32_MAX,
              "Unsupported KPool selection geometry");
  for (auto t : {&bases, &starts, &ends})
    TORCH_CHECK(t->device() == scores.device() && t->scalar_type() == at::kLong && t->dim() == 1 &&
                    t->is_contiguous(),
                "Expected contiguous int64 KPool metadata");
  TORCH_CHECK(bases.numel() == width && starts.numel() == rows && ends.numel() == rows,
              "KPool metadata dimensions must match the scores");
  TORCH_CHECK(tokens.device() == scores.device() && tokens.scalar_type() == at::kInt &&
                  tokens.is_contiguous() && tokens.sizes() == at::IntArrayRef({1, rows, Tokens}),
              "Expected contiguous int32 output [1,rows,2051]");
  c10::cuda::CUDAGuard guard(scores.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto launch = [&](auto item_count) {
    select_rows<decltype(item_count)::value> << <rows, Threads, 0, stream>>>
        (scores.data_ptr<float>(), width, bases.data_ptr<int64_t>(), starts.data_ptr<int64_t>(),
         ends.data_ptr<int64_t>(), tokens.data_ptr<int>());
  };
  if (width <= 1024)
    launch(std::integral_constant<int, 4>{});
  else if (width <= 2048)
    launch(std::integral_constant<int, 8>{});
  else if (width <= 4096)
    launch(std::integral_constant<int, 16>{});
  else if (width <= 8192)
    launch(std::integral_constant<int, 32>{});
  else
    launch(std::integral_constant<int, 64>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(mcore_kpool, m) {
  m.def(
      "select_out(Tensor scores, Tensor bases, Tensor starts, Tensor ends, Tensor(a!) tokens) -> "
      "()");
}
TORCH_LIBRARY_IMPL(mcore_kpool, CUDA, m) { m.impl("select_out", TORCH_FN(select_out)); }
