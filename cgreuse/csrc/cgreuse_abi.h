// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

// What libcgreuse_hook.so and the runtime extension exchange about NCCL launch units.
//
// A launch unit is one NCCL call made while its stream was being captured, or the calls of one
// group up to the outermost ncclGroupEnd, with the graph nodes that the launch added. SAVE stores a
// unit as one placeholder; LOAD issues the calls again on its own communicators while capturing,
// and puts what that capture made in the placeholder's place.
#ifndef CGREUSE_ABI_H
#define CGREUSE_ABI_H

#include <cstdint>

enum {
  CGR_NCCL_ALL_REDUCE = 0,
  CGR_NCCL_BROADCAST = 1,
  CGR_NCCL_REDUCE = 2,
  CGR_NCCL_ALL_GATHER = 3,
  CGR_NCCL_REDUCE_SCATTER = 4,
  CGR_NCCL_SEND = 5,
  CGR_NCCL_RECV = 6,
  CGR_NCCL_ALL_TO_ALL = 7,
  CGR_NCCL_GATHER = 8,
  CGR_NCCL_SCATTER = 9,
};

enum {
  CGR_NCCL_UNIT_OK = 0,
  CGR_NCCL_UNIT_TWO_CAPTURES = 1,  // a group's calls went to two captures
  CGR_NCCL_UNIT_FAILED = 2,        // the NCCL call failed while capturing
};

struct cgr_nccl_call {
  int32_t kind;      // CGR_NCCL_*
  int32_t datatype;  // ncclDataType_t
  int32_t op;        // ncclRedOp_t; when premul is set, LOAD creates the op again
  int32_t root;      // the root, or the peer of a send or receive
  uint64_t sendbuff, recvbuff, count, comm;
  int32_t premul;            // op was made by ncclRedOpCreatePreMulSum
  int32_t premul_datatype;
  int32_t premul_residence;  // 0: the scalar is read from device memory at premul_scalar_ptr;
                             // 1: a host value, in premul_scalar
  int32_t reserved;
  uint64_t premul_scalar_ptr;
  uint8_t premul_scalar[16];
};

// The algorithm and protocol NCCL picked for one collective of a unit. The hook is NCCL's tuner
// plugin: it notes NCCL's pick for every collective NCCL tunes while the unit is captured, and
// makes NCCL pick it again when LOAD issues the unit. Channels and threads follow from these, the
// size and the communicator.
struct cgr_nccl_choice {
  int32_t coll;      // ncclFunc_t
  int32_t algo;      // NCCL_ALGO_* (-1: none)
  int32_t proto;     // NCCL_PROTO_* (-1: none)
  int32_t pipe_ops;  // how many operations NCCL tuned together
  uint64_t bytes;    // the size NCCL tuned for
};

// What issuing a unit again did with its choices.
struct cgr_nccl_issue_report {
  int32_t asked;     // collectives NCCL tuned
  int32_t same;      // of them: NCCL picked the noted choice by itself
  int32_t enforced;  // the tuner made NCCL pick the noted choice
  int32_t differed;  // NCCL picked another (or tuned another collective than noted)
  char first[200];   // the first difference, in words
};

// The unit's nodes are positions [first_node, end_node) of cuGraphGetNodes' list (creation order).
struct cgr_nccl_unit {
  uint64_t first_node, end_node;
  uint32_t first_call, num_calls;
  int32_t grouped;
  int32_t error;  // CGR_NCCL_UNIT_*
  uint32_t first_choice, num_choices;
};

#endif  // CGREUSE_ABI_H
