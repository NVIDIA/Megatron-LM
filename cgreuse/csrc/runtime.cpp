// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

// cgreuse runtime extension (a PyTorch extension):
// - describe(graph): a captured CUDA graph as plain data. Kernels are written as (binary, name)
//   with their launch shape, parameter bytes and attributes; copies and memsets with their
//   addresses; edges with their edge data. The binaries come from the hook's records.
// - Graph(nodes, edges, binaries, comms): that graph rebuilt node for node and instantiated, in
//   another process. Its addresses are used as they are, so the memory they name must be mapped
//   first.
// - capture_id(stream), rng_capture_info(generators, id): where the generators keep, for an open
//   capture, the seed and offset that captured RNG kernels read, and how far a replay moves the
//   offset. generator_increments(graph, generators): how far a replay of a captured graph moves
//   those generators, and how many others it moves.
// - rebind_storage(tensor, address): a storage moved to other memory.
// - device_ranges(values): the device memory ranges the driver knows those values to lie in.
// - tensor_at(address, sizes, strides, dtype): a tensor over memory PyTorch does not own.
#include <torch/extension.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/csrc/Generator.h>
#include <cuda.h>
#include <dlfcn.h>

#include "cgreuse_abi.h"

#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

void check(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) return;
  const char* s = nullptr;
  cuGetErrorString(r, &s);
  TORCH_CHECK(false, what, " failed: ", s ? s : "unknown error", " (CUresult ", static_cast<int>(r),
              ")");
}
#define CU(x) check((x), #x)

// What this extension was built from: setup.py and cgreuse.ext() compile it with
// -DCGREUSE_SOURCES=<the digest of runtime.cpp and cgreuse_abi.h>, without quotes (a ninja build's
// command line would drop them), and ext() refuses an extension of other sources.
#define CGR_QUOTE_(x) #x
#define CGR_QUOTE(x) CGR_QUOTE_(x)
#ifdef CGREUSE_SOURCES
const char kSources[] = CGR_QUOTE(CGREUSE_SOURCES);
#else
const char kSources[] = "";
#endif

CUdevice current_device() {
  CUcontext ctx = nullptr;
  CU(cuCtxGetCurrent(&ctx));
  TORCH_CHECK(ctx, "cgreuse: no current CUDA context (use the device from PyTorch first)");
  CUdevice dev;
  CU(cuCtxGetDevice(&dev));
  return dev;
}

// Function attributes a library may set before launching (cudaFuncSetAttribute). A kernel loaded
// again from its binary starts from the defaults, so the LOAD side sets these again.
const CUfunction_attribute kFuncAttrs[] = {
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH,
    CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT,
    CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH,
    CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
    CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
};

// Launch attributes a kernel node can carry (cluster shape, priority, memory sync domain, ...).
const CUlaunchAttributeID kNodeAttrs[] = {
    CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
    CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
    CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
    CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
    CU_LAUNCH_ATTRIBUTE_PRIORITY,
    CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP,
    CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN,
    CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION,
    CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE,
    CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING,
    CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE,
    CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE,
};

// ------------------------------------------------------------------ the hook's records
typedef int (*image_fn)(uint64_t, uint64_t*, const void**, uint64_t*);
typedef int (*libraries_fn)(uint64_t*, int);

template <typename F>
F hook_fn(const char* name) {
  return reinterpret_cast<F>(dlsym(RTLD_DEFAULT, name));
}

struct Image {
  uint64_t hash = 0;
  const void* data = nullptr;
  uint64_t size = 0;
};

// Which recorded binary holds a captured kernel, and under which name.
class Resolver {
 public:
  Resolver()
      : module_image_(hook_fn<image_fn>("cgr_module_image")),
        library_image_(hook_fn<image_fn>("cgr_library_image")),
        libraries_(hook_fn<libraries_fn>("cgr_libraries")) {
    TORCH_CHECK(module_image_ && library_image_ && libraries_,
                "cgreuse: libcgreuse_hook.so is not preloaded, so the kernels' binaries are unknown");
  }

  // 1: found; 0: no record; -1: recorded, format not recognized.
  int of_kernel(CUkernel k, Image* im) {
    CUlibrary lib;
    if (cuKernelGetLibrary(&lib, k) != CUDA_SUCCESS) return 0;
    return library_image_(reinterpret_cast<uint64_t>(lib), &im->hash, &im->data, &im->size);
  }

  int of_function(CUfunction f, Image* im) {
    CUmodule mod;
    if (cuFuncGetModule(&mod, f) == CUDA_SUCCESS) {
      int found = module_image_(reinterpret_cast<uint64_t>(mod), &im->hash, &im->data, &im->size);
      if (found) return found;
      // A library's kernel, launched through the library's module in this context.
      if (!modules_built_) build_module_map();
      auto it = module_library_.find(mod);
      if (it != module_library_.end())
        return library_image_(reinterpret_cast<uint64_t>(it->second), &im->hash, &im->data,
                              &im->size);
    }
    // A CUkernel handle passed where a CUfunction is expected.
    return of_kernel(reinterpret_cast<CUkernel>(f), im);
  }

 private:
  void build_module_map() {
    modules_built_ = true;
    int n = libraries_(nullptr, 0);
    std::vector<uint64_t> libs(n);
    libraries_(libs.data(), n);
    for (uint64_t l : libs) {
      CUmodule m;
      if (cuLibraryGetModule(&m, reinterpret_cast<CUlibrary>(l)) == CUDA_SUCCESS)
        module_library_[m] = reinterpret_cast<CUlibrary>(l);
    }
  }

  image_fn module_image_, library_image_;
  libraries_fn libraries_;
  bool modules_built_ = false;
  std::unordered_map<CUmodule, CUlibrary> module_library_;
};

// The kernel a kernel node launches, by CUkernel (context-independent) or CUfunction (a CUkernel
// may also come back in the CUfunction field): sets one of *kern and *func, and returns its name
// ("" when the driver has none).
const char* kernel_of(const CUDA_KERNEL_NODE_PARAMS& p, CUkernel* kern, CUfunction* func) {
  const char* name = nullptr;
  *kern = p.kern;
  *func = p.kern ? nullptr : p.func;
  if (*func && cuFuncGetName(&name, *func) != CUDA_SUCCESS) {
    *kern = reinterpret_cast<CUkernel>(*func);
    *func = nullptr;
  }
  if (*kern && cuKernelGetName(&name, *kern) != CUDA_SUCCESS) name = nullptr;
  return name ? name : "";
}

// strict: the kernel's binary must be known (SAVE); else binary 0 when it is not (reading back).
py::dict describe_kernel(CUgraphNode node, CUdevice dev, Resolver& resolver, py::dict& binaries,
                         bool strict) {
  CUDA_KERNEL_NODE_PARAMS p = {};
  CU(cuGraphKernelNodeGetParams(node, &p));
  CUkernel kern;
  CUfunction func;
  const char* name = kernel_of(p, &kern, &func);
  TORCH_CHECK(name[0], "cgreuse: the driver names no kernel of a kernel node");
  Image im;
  int found = kern ? resolver.of_kernel(kern, &im) : resolver.of_function(func, &im);
  TORCH_CHECK(found == 1 || !strict, "cgreuse: no recorded binary holds kernel ", name,
              found < 0 ? " (its image format was not recognized)" : "");
  if (found != 1) im.hash = 0;
  py::int_ key(im.hash);
  if (found == 1 && !binaries.contains(key))
    binaries[key] = py::bytes(static_cast<const char*>(im.data), im.size);

  py::dict d;
  d["kind"] = "kernel";
  d["name"] = name;
  d["binary"] = im.hash;
  d["grid"] = py::make_tuple(p.gridDimX, p.gridDimY, p.gridDimZ);
  d["block"] = py::make_tuple(p.blockDimX, p.blockDimY, p.blockDimZ);
  d["shared"] = p.sharedMemBytes;

  // Parameters, one bytes object per parameter; or the packed argument buffer.
  d["params"] = py::none();
  d["arg_buffer"] = py::none();
  if (p.kernelParams) {
    py::list params;
    for (size_t i = 0;; ++i) {
      size_t offset, size;
      CUresult r = kern ? cuKernelGetParamInfo(kern, i, &offset, &size)
                        : cuFuncGetParamInfo(func, i, &offset, &size);
      if (r != CUDA_SUCCESS) break;
      params.append(py::bytes(static_cast<const char*>(p.kernelParams[i]), size));
    }
    d["params"] = params;
  } else if (p.extra) {
    const void* buf = nullptr;
    size_t size = 0;
    for (void** e = p.extra; *e != CU_LAUNCH_PARAM_END; e += 2) {
      if (*e == CU_LAUNCH_PARAM_BUFFER_POINTER)
        buf = e[1];
      else if (*e == CU_LAUNCH_PARAM_BUFFER_SIZE)
        size = *static_cast<size_t*>(e[1]);
      else
        TORCH_CHECK(false, "cgreuse: kernel ", name, " has an unknown launch option in `extra`");
    }
    d["arg_buffer"] = py::bytes(static_cast<const char*>(buf), size);
  }

  py::dict fattrs;
  for (auto a : kFuncAttrs) {
    int v;
    CUresult r = kern ? cuKernelGetAttribute(&v, a, kern, dev) : cuFuncGetAttribute(&v, a, func);
    if (r == CUDA_SUCCESS) fattrs[py::int_(static_cast<int>(a))] = v;
  }
  d["func_attrs"] = fattrs;

  // Values without their trailing zero bytes (most attributes use a few of the 64).
  py::dict nattrs;
  for (auto a : kNodeAttrs) {
    CUkernelNodeAttrValue v;
    memset(&v, 0, sizeof v);
    if (cuGraphKernelNodeGetAttribute(node, a, &v) != CUDA_SUCCESS) continue;
    const char* b = reinterpret_cast<const char*>(&v);
    size_t n = sizeof v;
    while (n > 0 && b[n - 1] == 0) --n;
    nattrs[py::int_(static_cast<int>(a))] = py::bytes(b, n);
  }
  d["node_attrs"] = nattrs;
  return d;
}

uint64_t start_of(CUdeviceptr base, size_t x, size_t y, size_t z, size_t pitch, size_t height) {
  return base + x + (y + z * height) * pitch;
}

py::dict describe_memcpy(CUgraphNode node) {
  CUDA_MEMCPY3D c;
  memset(&c, 0, sizeof c);
  CU(cuGraphMemcpyNodeGetParams(node, &c));
  auto device_side = [](CUmemorytype t) {
    return t == CU_MEMORYTYPE_DEVICE || t == CU_MEMORYTYPE_UNIFIED;
  };
  // Host memory and arrays belong to the capturing process alone.
  TORCH_CHECK(device_side(c.srcMemoryType) && device_side(c.dstMemoryType) && !c.srcArray &&
                  !c.dstArray,
              "cgreuse: a copy node involves host memory or a CUDA array (types ",
              static_cast<int>(c.srcMemoryType), " -> ", static_cast<int>(c.dstMemoryType),
              "); not supported yet");
  py::dict d;
  d["kind"] = "memcpy";
  d["copy"] = py::bytes(reinterpret_cast<const char*>(&c), sizeof c);
  d["src"] = start_of(c.srcDevice, c.srcXInBytes, c.srcY, c.srcZ, c.srcPitch, c.srcHeight);
  d["dst"] = start_of(c.dstDevice, c.dstXInBytes, c.dstY, c.dstZ, c.dstPitch, c.dstHeight);
  d["bytes"] = static_cast<uint64_t>(c.WidthInBytes) * c.Height * c.Depth;
  return d;
}

py::dict describe_memset(CUgraphNode node) {
  CUDA_MEMSET_NODE_PARAMS m;
  memset(&m, 0, sizeof m);
  CU(cuGraphMemsetNodeGetParams(node, &m));
  py::dict d;
  d["kind"] = "memset";
  d["dst"] = static_cast<uint64_t>(m.dst);
  d["pitch"] = m.pitch;
  d["value"] = m.value;
  d["element_size"] = m.elementSize;
  d["width"] = m.width;
  d["height"] = m.height;
  return d;
}

const char* node_type_name(CUgraphNodeType t) {
  static const char* names[] = {"KERNEL",     "MEMCPY",       "MEMSET",       "HOST",
                                "GRAPH",      "EMPTY",        "WAIT_EVENT",   "EVENT_RECORD",
                                "SEMAS_SIGNAL", "SEMAS_WAIT", "MEM_ALLOC",    "MEM_FREE",
                                "BATCH_MEM_OP", "CONDITIONAL"};
  int i = static_cast<int>(t);
  return i >= 0 && i < (int)(sizeof names / sizeof names[0]) ? names[i] : "OTHER";
}

const char* kernel_name(CUgraphNode node) {
  CUDA_KERNEL_NODE_PARAMS p = {};
  if (cuGraphKernelNodeGetParams(node, &p) != CUDA_SUCCESS) return "";
  CUkernel kern;
  CUfunction func;
  return kernel_of(p, &kern, &func);
}

py::dict call_to_dict(const cgr_nccl_call& c) {
  py::dict d;
  d["kind"] = c.kind;
  d["sendbuff"] = c.sendbuff;
  d["recvbuff"] = c.recvbuff;
  d["count"] = c.count;
  d["datatype"] = c.datatype;
  d["op"] = c.op;
  d["root"] = c.root;
  d["comm"] = c.comm;
  if (c.premul) {
    d["premul_datatype"] = c.premul_datatype;
    d["premul_residence"] = c.premul_residence;
    d["premul_scalar_ptr"] = c.premul_scalar_ptr;
    d["premul_scalar"] = py::bytes(reinterpret_cast<const char*>(c.premul_scalar),
                                   sizeof c.premul_scalar);
  }
  return d;
}

cgr_nccl_call call_from_dict(const py::dict& d) {
  cgr_nccl_call c;
  memset(&c, 0, sizeof c);
  c.kind = d["kind"].cast<int>();
  c.sendbuff = d["sendbuff"].cast<uint64_t>();
  c.recvbuff = d["recvbuff"].cast<uint64_t>();
  c.count = d["count"].cast<uint64_t>();
  c.datatype = d["datatype"].cast<int>();
  c.op = d["op"].cast<int>();
  c.root = d["root"].cast<int>();
  c.comm = d["comm"].cast<uint64_t>();
  if (d.contains("premul_datatype")) {
    c.premul = 1;
    c.premul_datatype = d["premul_datatype"].cast<int>();
    c.premul_residence = d["premul_residence"].cast<int>();
    c.premul_scalar_ptr = d["premul_scalar_ptr"].cast<uint64_t>();
    std::string v = d["premul_scalar"].cast<std::string>();
    memcpy(c.premul_scalar, v.data(), std::min(v.size(), sizeof c.premul_scalar));
  }
  return c;
}

struct TakenUnit {
  cgr_nccl_unit u;
  std::vector<cgr_nccl_call> calls;
  std::vector<cgr_nccl_choice> choices;  // NCCL's picks, in the order NCCL tuned them
};

// The NCCL launch units the hook recorded while `g` was captured (none without the hook).
std::vector<TakenUnit> take_units(CUgraph g) {
  typedef int (*count_fn)(uint64_t, int*, int*);
  typedef int (*take_fn)(uint64_t, cgr_nccl_unit*, cgr_nccl_call*, cgr_nccl_choice*);
  static auto count = hook_fn<count_fn>("cgr_nccl_count");
  static auto take = hook_fn<take_fn>("cgr_nccl_take");
  std::vector<TakenUnit> out;
  if (!count || !take) return out;
  int num_calls = 0, num_choices = 0;
  int num_units = count(reinterpret_cast<uint64_t>(g), &num_calls, &num_choices);
  std::vector<cgr_nccl_unit> units(num_units);
  std::vector<cgr_nccl_call> calls(num_calls);
  std::vector<cgr_nccl_choice> choices(num_choices);
  num_units = take(reinterpret_cast<uint64_t>(g), units.data(), calls.data(), choices.data());
  for (int u = 0; u < num_units; ++u) {
    const cgr_nccl_unit& x = units[u];
    out.push_back({x,
                   std::vector<cgr_nccl_call>(calls.begin() + x.first_call,
                                              calls.begin() + x.first_call + x.num_calls),
                   std::vector<cgr_nccl_choice>(choices.begin() + x.first_choice,
                                                choices.begin() + x.first_choice + x.num_choices)});
  }
  return out;
}

// A kernel node's launch: (name, grid x, y, z, block x, y, z, dynamic shared memory). For an NCCL
// kernel the grid is its channels and the block its threads, which follow from NCCL's choices.
py::tuple launch_shape(CUgraphNode node) {
  CUDA_KERNEL_NODE_PARAMS p = {};
  CU(cuGraphKernelNodeGetParams(node, &p));
  return py::make_tuple(kernel_name(node), p.gridDimX, p.gridDimY, p.gridDimZ, p.blockDimX,
                        p.blockDimY, p.blockDimZ, p.sharedMemBytes);
}

// strict (SAVE): every node must be one the reader can rebuild, and the NCCL launch units the hook
// recorded for this graph become one placeholder each ("nccl"), at the place of their first node.
// Not strict (reading a rebuilt graph back): other nodes are described by kind only.
py::dict describe(uint64_t graph_handle, bool strict) {
  CUgraph g = reinterpret_cast<CUgraph>(graph_handle);
  CUdevice dev = current_device();
  size_t n = 0;
  CU(cuGraphGetNodes(g, nullptr, &n));
  std::vector<CUgraphNode> nodes(n);
  CU(cuGraphGetNodes(g, nodes.data(), &n));

  auto units = strict ? take_units(g) : std::vector<TakenUnit>();
  std::vector<int> unit_of(n, -1);
  std::vector<py::list> unit_launches(units.size());
  std::vector<int> unit_priority(units.size(), 0);
  for (size_t u = 0; u < units.size(); ++u) {
    const cgr_nccl_unit& x = units[u].u;
    TORCH_CHECK(x.error == CGR_NCCL_UNIT_OK, "cgreuse: NCCL launch unit ", u, " (",
                units[u].calls.size(), " calls) could not be recorded: ",
                x.error == CGR_NCCL_UNIT_TWO_CAPTURES ? "its group spans two captures"
                                                      : "the call failed while capturing");
    TORCH_CHECK(x.first_node <= x.end_node && x.end_node <= n, "cgreuse: NCCL launch unit ", u,
                " names nodes outside the graph");
    bool kernels = false, nccl = false;
    for (uint64_t i = x.first_node; i < x.end_node; ++i) {
      TORCH_CHECK(unit_of[i] < 0, "cgreuse: node ", i, " is in two NCCL launch units");
      unit_of[i] = static_cast<int>(u);
      CUgraphNodeType t;
      CU(cuGraphNodeGetType(nodes[i], &t));
      if (t != CU_GRAPH_NODE_TYPE_KERNEL) continue;
      std::string name = kernel_name(nodes[i]);
      unit_launches[u].append(launch_shape(nodes[i]));
      if (!kernels) {  // the priority of the stream NCCL launched on (TORCH_NCCL_HIGH_PRIORITY)
        CUkernelNodeAttrValue v;
        memset(&v, 0, sizeof v);
        if (cuGraphKernelNodeGetAttribute(nodes[i], CU_LAUNCH_ATTRIBUTE_PRIORITY, &v) ==
            CUDA_SUCCESS)
          unit_priority[u] = v.priority;
      }
      kernels = true;
      nccl |= name.find("nccl") != std::string::npos || name.find("NCCL") != std::string::npos;
    }
    TORCH_CHECK(!kernels || nccl, "cgreuse: the nodes made while NCCL launch unit ", u,
                " was issued hold no NCCL kernel (another thread was launching?)");
  }

  Resolver resolver;
  py::dict binaries;
  py::list out;
  std::vector<long> position(n, -1);              // node -> its entry in `out`
  std::vector<long> unit_position(units.size(), -1);
  std::vector<py::dict> unit_types(units.size());
  auto place_unit = [&](size_t u) {
    py::dict d;
    d["kind"] = "nccl";
    d["grouped"] = units[u].u.grouped != 0;
    py::list calls;
    for (const auto& c : units[u].calls) calls.append(call_to_dict(c));
    d["calls"] = calls;
    py::list choices;  // (collective, algorithm, protocol, operations tuned together, bytes)
    for (const auto& c : units[u].choices)
      choices.append(py::make_tuple(c.coll, c.algo, c.proto, c.pipe_ops, c.bytes));
    d["choices"] = choices;
    d["launches"] = unit_launches[u];  // the kernels the capture made for this unit
    d["priority"] = unit_priority[u];  // theirs (the graph runs with node priorities)
    d["native"] = unit_types[u];  // node types the capture made for this unit
    unit_position[u] = static_cast<long>(py::len(out));
    out.append(d);
  };
  for (size_t i = 0; i < n; ++i) {
    CUgraphNodeType t;
    CU(cuGraphNodeGetType(nodes[i], &t));
    if (unit_of[i] >= 0) {
      size_t u = unit_of[i];
      if (unit_position[u] < 0) place_unit(u);
      py::str key(node_type_name(t));
      unit_types[u][key] = (unit_types[u].contains(key) ? unit_types[u][key].cast<int>() : 0) + 1;
      position[i] = unit_position[u];
      continue;
    }
    position[i] = static_cast<long>(py::len(out));
    switch (t) {
      case CU_GRAPH_NODE_TYPE_KERNEL:
        out.append(describe_kernel(nodes[i], dev, resolver, binaries, strict));
        break;
      case CU_GRAPH_NODE_TYPE_MEMCPY:
        out.append(describe_memcpy(nodes[i]));
        break;
      case CU_GRAPH_NODE_TYPE_MEMSET:
        out.append(describe_memset(nodes[i]));
        break;
      case CU_GRAPH_NODE_TYPE_EMPTY: {
        py::dict d;
        d["kind"] = "empty";
        out.append(d);
        break;
      }
      default: {
        TORCH_CHECK(!strict, "cgreuse: graph node ", i, " is a ", node_type_name(t),
                    " node outside any NCCL launch unit; not supported yet");
        py::dict d;
        d["kind"] = std::string("other:") + node_type_name(t);
        out.append(d);
      }
    }
  }
  for (size_t u = 0; u < units.size(); ++u)
    if (unit_position[u] < 0) place_unit(u);  // a unit that added no nodes

  // Edges between placeholders and other nodes are plain dependencies (a placeholder stands for
  // what LOAD's capture makes); edges inside a unit are made again by that capture.
  size_t m = 0;
  CU(cuGraphGetEdges(g, nullptr, nullptr, nullptr, &m));
  std::vector<CUgraphNode> from(m), to(m);
  std::vector<CUgraphEdgeData> data(m);
  CU(cuGraphGetEdges(g, from.data(), to.data(), data.data(), &m));
  std::unordered_map<CUgraphNode, size_t> index;
  for (size_t i = 0; i < n; ++i) index[nodes[i]] = i;
  py::list edges;
  std::set<std::pair<long, long>> plain;
  for (size_t i = 0; i < m; ++i) {
    size_t a = index.at(from[i]), b = index.at(to[i]);
    long pa = position[a], pb = position[b];
    if (unit_of[a] >= 0 || unit_of[b] >= 0) {
      if (pa == pb || !plain.insert({pa, pb}).second) continue;
      edges.append(py::make_tuple(pa, pb, 0, 0, 0));
    } else {
      edges.append(py::make_tuple(pa, pb, data[i].from_port, data[i].to_port, data[i].type));
    }
  }

  py::dict d;
  d["nodes"] = out;
  d["edges"] = edges;
  d["binaries"] = binaries;
  return d;
}

// ------------------------------------------------------------------ rebuilding
std::pair<const char*, size_t> bytes_of(const py::handle& b) {
  char* p = nullptr;
  Py_ssize_t n = 0;
  TORCH_CHECK(PyBytes_AsStringAndSize(b.ptr(), &p, &n) == 0, "cgreuse: expected bytes");
  return {p, static_cast<size_t>(n)};
}

// Binaries loaded in this process, by hash; kernels by (hash, name). Shared by all graphs.
std::unordered_map<uint64_t, CUlibrary> g_libraries;
std::map<std::pair<uint64_t, std::string>, CUfunction> g_functions;

CUfunction function_for(uint64_t hash, const std::string& name, const py::dict& binaries,
                        const py::dict& attrs) {
  auto key = std::make_pair(hash, name);
  auto it = g_functions.find(key);
  if (it != g_functions.end()) return it->second;
  auto lib = g_libraries.find(hash);
  if (lib == g_libraries.end()) {
    py::int_ h(hash);
    TORCH_CHECK(binaries.contains(h), "cgreuse: the archive has no binary ", hash);
    py::object b = binaries[h];
    auto img = bytes_of(b);
    CUlibrary l;
    CU(cuLibraryLoadData(&l, img.first, nullptr, nullptr, 0, nullptr, nullptr, 0));
    lib = g_libraries.emplace(hash, l).first;
  }
  CUkernel k;
  CUresult r = cuLibraryGetKernel(&k, lib->second, name.c_str());
  TORCH_CHECK(r == CUDA_SUCCESS, "cgreuse: binary ", hash, " has no kernel ", name, " (CUresult ",
              static_cast<int>(r), ")");
  // The attributes go on the kernel (all contexts, as cudaFuncSetAttribute does) and on this
  // context's function.
  CUdevice dev = current_device();
  for (auto item : attrs) {
    auto a = static_cast<CUfunction_attribute>(item.first.cast<int>());
    int want = item.second.cast<int>(), have = 0;
    if (cuKernelGetAttribute(&have, a, k, dev) == CUDA_SUCCESS && have == want) continue;
    r = cuKernelSetAttribute(a, want, k, dev);
    TORCH_CHECK(r == CUDA_SUCCESS, "cgreuse: cannot set attribute ", static_cast<int>(a), " = ",
                want, " on kernel ", name, " (CUresult ", static_cast<int>(r), ")");
  }
  CUfunction f;
  CU(cuKernelGetFunction(&f, k));
  for (auto item : attrs) {
    auto a = static_cast<CUfunction_attribute>(item.first.cast<int>());
    int want = item.second.cast<int>(), have = 0;
    if (cuFuncGetAttribute(&have, a, f) == CUDA_SUCCESS && have == want) continue;
    r = cuFuncSetAttribute(f, a, want);
    TORCH_CHECK(r == CUDA_SUCCESS, "cgreuse: cannot set attribute ", static_cast<int>(a), " = ",
                want, " on the function of kernel ", name, " (CUresult ", static_cast<int>(r), ")");
  }
  g_functions.emplace(key, f);
  return f;
}

class Graph {
 public:
  // comms: the archive's ncclComm_t handles -> this process's, for the NCCL launch units.
  Graph(const py::list& nodes, const py::list& edges, const py::dict& binaries,
        const py::dict& comms) {
    current_device();
    CUcontext ctx;
    CU(cuCtxGetCurrent(&ctx));
    CU(cuGraphCreate(&graph_, 0));
    std::vector<CUgraphNode> made;
    made.reserve(nodes.size());
    for (auto item : nodes) {
      py::dict n = item.cast<py::dict>();
      std::string kind = n["kind"].cast<std::string>();
      CUgraphNode node = nullptr;
      if (kind == "kernel") {
        node = add_kernel(n, binaries);
      } else if (kind == "memcpy") {
        py::object copy = n["copy"];
        auto b = bytes_of(copy);
        CUDA_MEMCPY3D c;
        TORCH_CHECK(b.second == sizeof c, "cgreuse: copy parameters of the wrong size");
        memcpy(&c, b.first, sizeof c);
        CU(cuGraphAddMemcpyNode(&node, graph_, nullptr, 0, &c, ctx));
      } else if (kind == "memset") {
        CUDA_MEMSET_NODE_PARAMS m;
        memset(&m, 0, sizeof m);
        m.dst = n["dst"].cast<uint64_t>();
        m.pitch = n["pitch"].cast<size_t>();
        m.value = n["value"].cast<unsigned int>();
        m.elementSize = n["element_size"].cast<unsigned int>();
        m.width = n["width"].cast<size_t>();
        m.height = n["height"].cast<size_t>();
        CU(cuGraphAddMemsetNode(&node, graph_, nullptr, 0, &m, ctx));
      } else if (kind == "empty") {
        CU(cuGraphAddEmptyNode(&node, graph_, nullptr, 0));
      } else if (kind == "nccl") {
        node = add_nccl_unit(n, comms);
      } else {
        TORCH_CHECK(false, "cgreuse: unknown node kind ", kind);
      }
      made.push_back(node);
    }
    std::vector<CUgraphNode> from, to;
    std::vector<CUgraphEdgeData> data;
    for (auto item : edges) {
      auto e = item.cast<py::tuple>();
      from.push_back(made.at(e[0].cast<size_t>()));
      to.push_back(made.at(e[1].cast<size_t>()));
      CUgraphEdgeData ed;
      memset(&ed, 0, sizeof ed);
      ed.from_port = e[2].cast<unsigned char>();
      ed.to_port = e[3].cast<unsigned char>();
      ed.type = e[4].cast<unsigned char>();
      data.push_back(ed);
    }
    for (size_t i = 0; i < from.size(); ++i)
      CU(cuGraphAddDependencies(graph_, &from[i], &to[i], &data[i], 1));
    CU(cuGraphInstantiateWithFlags(&exec_, graph_,
                                   CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH |
                                       CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY));
    nodes_ = made.size();
  }

  ~Graph() {
    if (exec_) cuGraphExecDestroy(exec_);
    if (graph_) cuGraphDestroy(graph_);
    for (CUgraph c : units_) cuGraphDestroy(c);
    for (auto& kv : capture_streams_) cuStreamDestroy(kv.second);
  }

  void upload(uint64_t stream) { CU(cuGraphUpload(exec_, reinterpret_cast<CUstream>(stream))); }
  void launch(uint64_t stream) { CU(cuGraphLaunch(exec_, reinterpret_cast<CUstream>(stream))); }
  size_t num_nodes() const { return nodes_; }
  uint64_t handle() const { return reinterpret_cast<uint64_t>(graph_); }
  // NCCL launch units: added as plain kernel nodes, and as child graphs.
  py::tuple unit_counts() const { return py::make_tuple(flat_units_, child_units_); }

 private:
  // An NCCL launch unit: its calls are issued again on this process's communicators while a stream
  // is captured, and what that capture made takes the placeholder's place. As the native capture
  // has them: a unit keeps an event wait only if its native capture had one (NCCL orders the
  // launches on a communicator through an event; captured alone, every unit waits for it). A unit
  // that is then one kernel and event records becomes a plain kernel node, without the records:
  // as a child graph node it would idle the GPU before each collective, and next to plain records,
  // waits inside child graphs sometimes never ended.
  CUgraphNode add_nccl_unit(const py::dict& n, const py::dict& comms) {
    typedef int (*issue_fn)(const cgr_nccl_call*, int, int, uint64_t, const cgr_nccl_choice*, int,
                            cgr_nccl_issue_report*);
    static auto issue = hook_fn<issue_fn>("cgr_nccl_issue");
    TORCH_CHECK(issue, "cgreuse: the archive has NCCL launch units; preload libcgreuse_hook.so");
    const int unit = static_cast<int>(units_issued_++);
    std::vector<cgr_nccl_call> calls;
    for (auto item : n["calls"].cast<py::list>()) {
      cgr_nccl_call c = call_from_dict(item.cast<py::dict>());
      py::int_ archived(c.comm);
      TORCH_CHECK(comms.contains(archived), "cgreuse: no communicator of this process for the "
                  "archive's 0x", std::hex, c.comm);
      c.comm = comms[archived].cast<uint64_t>();
      calls.push_back(c);
    }
    std::vector<cgr_nccl_choice> choices;
    for (auto item : n["choices"].cast<py::list>()) {
      auto c = item.cast<py::tuple>();
      choices.push_back({c[0].cast<int32_t>(), c[1].cast<int32_t>(), c[2].cast<int32_t>(),
                         c[3].cast<int32_t>(), c[4].cast<uint64_t>()});
    }
    // Captured on a stream of the native kernels' priority, the kernels have it as their node
    // priority, as in the native graph (without it, NCCL's kernels at LOAD wait for SMs behind
    // compute that native runs them ahead of). An archive without "priority": the default.
    const int priority = n.contains("priority") ? n["priority"].cast<int>() : 0;
    CUstream& stream = capture_streams_[priority];
    if (!stream) CU(cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, priority));
    CU(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_RELAXED));
    cgr_nccl_issue_report report;
    int r = issue(calls.data(), static_cast<int>(calls.size()), n["grouped"].cast<bool>() ? 1 : 0,
                  reinterpret_cast<uint64_t>(stream), choices.data(),
                  static_cast<int>(choices.size()), &report);
    CUgraph child = nullptr;
    CUresult e = cuStreamEndCapture(stream, &child);
    if (child) units_.push_back(child);  // NCCL ties resources of the operation to this graph
    TORCH_CHECK(r == 0, "cgreuse: NCCL failed (", r, ") issuing a launch unit again");
    CU(e);
    nccl_asked_ += report.asked, nccl_same_ += report.same, nccl_enforced_ += report.enforced;
    if (report.differed) {
      nccl_differed_ += report.differed;
      differences_.push_back("unit " + std::to_string(unit) + ": " + report.first);
    }

    py::dict native = n["native"].cast<py::dict>();
    if (!native.contains("WAIT_EVENT")) drop_event_waits(child);

    std::vector<CUgraphNode> kids = graph_nodes(child);
    // The same choices make the same kernels, with the same channels (grid) and threads (block).
    py::list launches;
    CUgraphNode kernel = nullptr;
    bool flat = true;  // one kernel and event records
    for (CUgraphNode k : kids) {
      CUgraphNodeType t;
      CU(cuGraphNodeGetType(k, &t));
      if (t == CU_GRAPH_NODE_TYPE_KERNEL) launches.append(launch_shape(k));
      if (t == CU_GRAPH_NODE_TYPE_KERNEL && !kernel)
        kernel = k;
      else if (t != CU_GRAPH_NODE_TYPE_EVENT_RECORD)
        flat = false;
    }
    if (!launches.equal(n["launches"])) {
      ++launch_differences_;
      differences_.push_back("unit " + std::to_string(unit) + ": kernels " +
                             py::str(launches).cast<std::string>() + ", saved " +
                             py::str(n["launches"]).cast<std::string>());
    }
    CUgraphNode node = nullptr;
    if (kids.empty()) {
      CU(cuGraphAddEmptyNode(&node, graph_, nullptr, 0));
    } else if (flat && kernel) {
      CUDA_KERNEL_NODE_PARAMS p = {};
      CU(cuGraphKernelNodeGetParams(kernel, &p));
      CU(cuGraphAddKernelNode(&node, graph_, nullptr, 0, &p));
      for (auto a : kNodeAttrs) {  // NCCL sets the cluster shape and the memory sync domain
        CUkernelNodeAttrValue v;
        memset(&v, 0, sizeof v);
        if (cuGraphKernelNodeGetAttribute(kernel, a, &v) == CUDA_SUCCESS)
          cuGraphKernelNodeSetAttribute(node, a, &v);
      }
      ++flat_units_;
    } else {
      CU(cuGraphAddChildGraphNode(&node, graph_, nullptr, 0, child));
      ++child_units_;
    }
    return node;
  }

  static std::vector<CUgraphNode> graph_nodes(CUgraph g) {
    size_t n = 0;
    CU(cuGraphGetNodes(g, nullptr, &n));
    std::vector<CUgraphNode> nodes(n);
    if (n) CU(cuGraphGetNodes(g, nodes.data(), &n));
    return nodes;
  }

  // Removes the event wait nodes of `g`, joining each one's predecessors to its successors.
  static void drop_event_waits(CUgraph g) {
    for (CUgraphNode node : graph_nodes(g)) {
      CUgraphNodeType t;
      CU(cuGraphNodeGetType(node, &t));
      if (t != CU_GRAPH_NODE_TYPE_WAIT_EVENT) continue;
      size_t nb = 0, na = 0;
      CU(cuGraphNodeGetDependencies(node, nullptr, nullptr, &nb));
      CU(cuGraphNodeGetDependentNodes(node, nullptr, nullptr, &na));
      std::vector<CUgraphNode> before(nb), after(na);
      std::vector<CUgraphEdgeData> bd(nb), ad(na);  // without them, data on an edge fails the query
      if (nb) CU(cuGraphNodeGetDependencies(node, before.data(), bd.data(), &nb));
      if (na) CU(cuGraphNodeGetDependentNodes(node, after.data(), ad.data(), &na));
      CU(cuGraphDestroyNode(node));
      for (CUgraphNode b : before)
        for (CUgraphNode a : after) CU(cuGraphAddDependencies(g, &b, &a, nullptr, 1));
    }
  }

  std::vector<CUgraph> units_;
  std::map<int, CUstream> capture_streams_;  // by priority
  size_t flat_units_ = 0, child_units_ = 0, units_issued_ = 0;
  // NCCL's choices when the units were issued again (cgr_nccl_issue_report, summed), and the
  // units whose kernels differ from the saved ones.
  long nccl_asked_ = 0, nccl_same_ = 0, nccl_enforced_ = 0, nccl_differed_ = 0;
  long launch_differences_ = 0;
  std::vector<std::string> differences_;

 public:
  py::dict nccl_report() const {
    py::dict d;
    d["units"] = units_issued_;
    d["collectives_tuned"] = nccl_asked_;
    d["picked_as_saved"] = nccl_same_;
    d["made_to_pick_as_saved"] = nccl_enforced_;
    d["picked_otherwise"] = nccl_differed_;
    d["units_with_other_kernels"] = launch_differences_;
    py::list diffs;
    for (size_t i = 0; i < differences_.size() && i < 20; ++i) diffs.append(differences_[i]);
    d["differences"] = diffs;
    return d;
  }

 private:

  CUgraphNode add_kernel(const py::dict& n, const py::dict& binaries) {
    std::string name = n["name"].cast<std::string>();
    CUDA_KERNEL_NODE_PARAMS p = {};
    p.func = function_for(n["binary"].cast<uint64_t>(), name, binaries,
                          n["func_attrs"].cast<py::dict>());
    auto grid = n["grid"].cast<py::tuple>(), block = n["block"].cast<py::tuple>();
    p.gridDimX = grid[0].cast<unsigned>();
    p.gridDimY = grid[1].cast<unsigned>();
    p.gridDimZ = grid[2].cast<unsigned>();
    p.blockDimX = block[0].cast<unsigned>();
    p.blockDimY = block[1].cast<unsigned>();
    p.blockDimZ = block[2].cast<unsigned>();
    p.sharedMemBytes = n["shared"].cast<unsigned>();

    std::vector<std::string> values;
    std::vector<void*> args;
    std::string buffer;
    size_t buffer_size = 0;
    void* extra[5];
    py::object params = n["params"], arg_buffer = n["arg_buffer"];
    if (!params.is_none()) {
      for (auto v : params.cast<py::list>()) {
        auto b = bytes_of(v);
        values.emplace_back(b.first, b.second);
      }
      for (auto& v : values) args.push_back(&v[0]);
      p.kernelParams = args.empty() ? nullptr : args.data();
    } else if (!arg_buffer.is_none()) {
      auto b = bytes_of(arg_buffer);
      buffer.assign(b.first, b.second);
      buffer_size = buffer.size();
      extra[0] = CU_LAUNCH_PARAM_BUFFER_POINTER;
      extra[1] = &buffer[0];
      extra[2] = CU_LAUNCH_PARAM_BUFFER_SIZE;
      extra[3] = &buffer_size;
      extra[4] = CU_LAUNCH_PARAM_END;
      p.extra = extra;
    }
    CUgraphNode node;
    CUresult r = cuGraphAddKernelNode(&node, graph_, nullptr, 0, &p);
    TORCH_CHECK(r == CUDA_SUCCESS, "cgreuse: cannot add kernel node ", name, " (CUresult ",
                static_cast<int>(r), ")");

    for (auto item : n["node_attrs"].cast<py::dict>()) {
      auto a = static_cast<CUlaunchAttributeID>(item.first.cast<int>());
      auto saved = bytes_of(item.second);
      CUkernelNodeAttrValue have, v;
      if (saved.second > sizeof v) continue;
      memset(&v, 0, sizeof v);  // saved without its trailing zero bytes
      memcpy(&v, saved.first, saved.second);
      memset(&have, 0, sizeof have);
      if (cuGraphKernelNodeGetAttribute(node, a, &have) == CUDA_SUCCESS &&
          memcmp(&have, &v, sizeof have) == 0)
        continue;
      r = cuGraphKernelNodeSetAttribute(node, a, &v);
      TORCH_CHECK(r == CUDA_SUCCESS, "cgreuse: cannot set launch attribute ", static_cast<int>(a),
                  " on kernel node ", name, " (CUresult ", static_cast<int>(r), ")");
    }
    return node;
  }

  CUgraph graph_ = nullptr;
  CUgraphExec exec_ = nullptr;
  size_t nodes_ = 0;
};

// ------------------------------------------------------------------ RNG
// CUDAGeneratorImpl keeps its state private; an explicit instantiation may name private members.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-template-friend"
template <typename Tag, typename Tag::type M>
struct Rob {
  friend typename Tag::type get(Tag) { return M; }
};
struct GeneratorStateTag {
  using type = c10::intrusive_ptr<at::CUDAGeneratorState> at::CUDAGeneratorImpl::*;
  friend type get(GeneratorStateTag);
};
template struct Rob<GeneratorStateTag, &at::CUDAGeneratorImpl::state_>;
struct GraphGeneratorsTag {
  using type = ska::flat_hash_map<c10::intrusive_ptr<at::CUDAGeneratorState>, uint64_t>
      at::cuda::CUDAGraph::*;
  friend type get(GraphGeneratorsTag);
};
template struct Rob<GraphGeneratorsTag, &at::cuda::CUDAGraph::captured_generator_states_>;
#pragma GCC diagnostic pop

// The capture `stream` belongs to, or 0.
uint64_t capture_id(uint64_t stream) {
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  cuuint64_t id = 0;
  CUgraph g = nullptr;
  const CUgraphNode* deps = nullptr;
  const CUgraphEdgeData* data = nullptr;
  size_t n = 0;
  CU(cuStreamGetCaptureInfo(reinterpret_cast<CUstream>(stream), &status, &id, &g, &deps, &data, &n));
  return status == CU_STREAM_CAPTURE_STATUS_ACTIVE ? static_cast<uint64_t>(id) : 0;
}

// For each generator (torch.Generator, CUDA), while capture `id` is still open: (seed address,
// offset address, offset increment so far) of its state for that capture, or None. At the end of
// the capture the increment is the graph's total; PyTorch resets it when the capture ends.
py::list rng_capture_info(const py::list& generators, uint64_t id) {
  py::list out;
  for (auto item : generators) {
    TORCH_CHECK(THPGenerator_Check(item.ptr()), "cgreuse: expected a torch.Generator");
    const at::Generator& gen = reinterpret_cast<THPGenerator*>(item.ptr())->cdata;
    auto* impl = at::check_generator<at::CUDAGeneratorImpl>(gen);
    auto& state = impl->*get(GeneratorStateTag());
    std::lock_guard<std::mutex> lk(state->capture_states_mutex_);
    using key_t = std::decay_t<decltype(state->capture_states_)>::key_type;
    auto it = state->capture_states_.find(static_cast<key_t>(id));
    if (it == state->capture_states_.end() || !it->second || !it->second->is_initialized()) {
      out.append(py::none());
      continue;
    }
    const auto& cs = it->second;
    out.append(py::make_tuple(reinterpret_cast<uint64_t>(cs->rng_state_seed_extragraph_.data_ptr()),
                              reinterpret_cast<uint64_t>(cs->rng_state_offset_extragraph_.data_ptr()),
                              static_cast<uint64_t>(cs->offset_intragraph_)));
  }
  return out;
}

// How far a replay of `graph` (a torch.cuda.CUDAGraph) moves the offsets of the generator states
// it registered: (the increment of each of `generators` (torch.Generator, CUDA), 0 for one it did
// not register; how many other registered states have an increment). PyTorch registers the default
// generator at the capture's start and any other one the caller registers, or, from 2.14 on
// (pytorch/pytorch#176753), every generator a captured kernel draws from, and notes each one's
// increment when the capture ends. A replay advances each, so a graph rebuilt elsewhere must
// advance them all.
py::tuple generator_increments(const py::object& graph, const py::list& generators) {
  auto* g = graph.cast<at::cuda::CUDAGraph*>();
  const auto& registered = g->*get(GraphGeneratorsTag());
  std::set<const at::CUDAGeneratorState*> known;
  py::list named;
  for (auto item : generators) {
    TORCH_CHECK(THPGenerator_Check(item.ptr()), "cgreuse: expected a torch.Generator");
    const at::Generator& gen = reinterpret_cast<THPGenerator*>(item.ptr())->cdata;
    const auto* impl = at::check_generator<at::CUDAGeneratorImpl>(gen);
    const auto* state = (impl->*get(GeneratorStateTag())).get();
    known.insert(state);
    uint64_t increment = 0;
    for (const auto& kv : registered)
      if (kv.first.get() == state) increment = kv.second;
    named.append(increment);
  }
  int64_t other = 0;
  for (const auto& kv : registered) other += kv.second && !known.count(kv.first.get()) ? 1 : 0;
  return py::make_tuple(named, other);
}

// Points the storage of `t` (and so every tensor sharing it) at `address`, which the caller has
// mapped and filled; the storage's old memory goes back to its allocator.
void rebind_storage(const at::Tensor& t, uint64_t address) {
  c10::StorageImpl* s = t.storage().unsafeGetStorageImpl();
  void* p = reinterpret_cast<void*>(address);
  at::DataPtr old = s->set_data_ptr(at::DataPtr(p, p, [](void*) {}, t.device()));
  (void)old;  // freed here
}

// For each value that the driver knows as an address: (value, range start, range size, memory
// type, device ordinal: another GPU's for its memory mapped here, -1 if unknown). Values it does
// not know are left out.
py::list device_ranges(const std::vector<uint64_t>& values) {
  py::list out;
  for (uint64_t v : values) {
    CUdeviceptr base = 0;
    size_t size = 0;
    if (cuMemGetAddressRange(&base, &size, static_cast<CUdeviceptr>(v)) != CUDA_SUCCESS) continue;
    unsigned int type = 0;
    cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, static_cast<CUdeviceptr>(v));
    int ordinal = -1;
    if (cuPointerGetAttribute(&ordinal, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                              static_cast<CUdeviceptr>(v)) != CUDA_SUCCESS)
      ordinal = -1;
    out.append(py::make_tuple(v, static_cast<uint64_t>(base), static_cast<uint64_t>(size), type,
                              ordinal));
  }
  return out;
}

at::Tensor tensor_at(uint64_t address, std::vector<int64_t> sizes, std::vector<int64_t> strides,
                     at::ScalarType dtype) {
  auto opts = at::TensorOptions().dtype(dtype).device(at::kCUDA, c10::cuda::current_device());
  return at::from_blob(reinterpret_cast<void*>(address), sizes, strides, [](void*) {}, opts);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("sources") = kSources;
  m.def("describe", &describe, "A captured CUDA graph (cudaGraph_t as an int) as plain data",
        py::arg("graph"), py::arg("strict") = true);
  m.def("tensor_at", &tensor_at, "A tensor over memory PyTorch does not own");
  m.def("capture_id", &capture_id, "The capture a stream belongs to, or 0");
  m.def("rng_capture_info", &rng_capture_info,
        "(seed address, offset address, increment) of each generator for an open capture");
  m.def("generator_increments", &generator_increments,
        "How far a replay of a captured graph moves the given generators, and how many others it "
        "moves");
  m.def("rebind_storage", &rebind_storage, "Point a tensor's storage at other memory");
  m.def("device_ranges", &device_ranges,
        "(value, range start, range size, memory type, device ordinal) for values the driver knows "
        "as addresses");
  py::class_<Graph>(m, "Graph")
      .def(py::init<const py::list&, const py::list&, const py::dict&, const py::dict&>())
      .def_property_readonly("unit_counts", &Graph::unit_counts)
      .def_property_readonly("nccl_report", &Graph::nccl_report)
      .def("upload", &Graph::upload)
      .def("launch", &Graph::launch)
      .def_property_readonly("num_nodes", &Graph::num_nodes)
      .def_property_readonly("handle", &Graph::handle);
}
