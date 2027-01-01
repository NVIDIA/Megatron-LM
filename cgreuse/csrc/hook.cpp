// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

// cgreuse: the preloaded hook (LD_PRELOAD=libcgreuse_hook.so).
//
// - Device allocations (cuMemAlloc) go into one of two windows of virtual addresses: the window
//   CGREUSE_WINDOW names (0 or 1), else the one the runtime chooses before the process's first
//   allocation (cgr_choose_window); with neither, allocations are left alone. Each allocation is a
//   physical allocation of its own, so it can be mapped a second time as a whole: CUDA cannot map a
//   slice of an allocation (tests/r0_alias.py). Freed addresses are used again
//   (tests/window_test.py).
// - Address-space reservations (PyTorch's expandable segments, NCCL's buffers) are ranges of that
//   window too, and every page mapped into one is an allocation as well (its physical handle is
//   the mapper's).
// - Every module or library image the process loads is recorded, with its module or library
//   handle, so a graph's kernels can be written as (binary, name) and loaded in another process.
//   Images inside a loaded shared object are kept by address; others (JIT output) are copied.
// - cgr_* functions for the runtime: the allocations of the active window; fresh mappings or second
//   mappings (aliases) of allocations at addresses in the other window; the recorded binaries.
// - NCCL calls made while their stream is being captured are recorded as launch units (one call, or a
//   group up to the outermost ncclGroupEnd) with the graph nodes they added; LOAD issues them again
//   on its own communicators (cgr_nccl_issue). The hook is NCCL's tuner plugin too: it notes the
//   algorithm and protocol NCCL picks for each collective of a unit, and LOAD makes NCCL pick them
//   again.
// - Library placement: while a library constructor runs (cgr_library_begin), its thread's memory
//   goes to a library area, at the same addresses in every process that runs the same constructors.
// - The eager-access audit (CGREUSE_AUDIT=1): after SAVE, eager kernels, copies, memsets and NCCL
//   calls that touch graph memory the archive does not carry as state are recorded.
//
// The CUDA runtime and the libraries reach the driver through cuGetProcAddress and through dlsym
// on libcuda; both are interposed here.
#include <cuda.h>
#include <dlfcn.h>
#include <elf.h>
#include "cgreuse_abi.h"
#include <execinfo.h>
#include <link.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define CGR_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

constexpr uint64_t kGran = 2ull << 20;
// 8 TiB each: an expandable segment of PyTorch reserves 1.125 times the GPU's memory (324 GB on a
// GB300), one per stream and pool kind that allocates.
constexpr uint64_t kWinSize = 8ull << 40;
constexpr uint64_t kWinBase[2] = {0x500000000000ull, 0x580000000000ull};
// The library area: where library constructors' memory goes while they run (cgr_library_begin),
// at the same addresses in every process that runs the same constructors in the same order.
constexpr uint64_t kLibBase = 0x600000000000ull, kLibSize = 2ull << 40;

// CGREUSE_DEBUG=1: trace the driver lookups the hook sees, and print a backtrace on SIGSEGV.
int debug() {
  static int d = [] {
    const char* e = getenv("CGREUSE_DEBUG");
    return e ? atoi(e) : 0;
  }();
  return d;
}

void on_segv(int sig) {
  void* frames[64];
  int n = backtrace(frames, 64);
  static const char msg[] = "[cgreuse hook] SIGSEGV, backtrace:\n";
  if (write(2, msg, sizeof msg - 1) < 0) return;
  backtrace_symbols_fd(frames, n, 2);
  signal(sig, SIG_DFL);
  raise(sig);
}

__attribute__((constructor)) void install_debug() {
  if (debug()) signal(SIGSEGV, on_segv);
}

// ------------------------------------------------------------------ the real driver
typedef void* (*dlsym_fn)(void*, const char*);

dlsym_fn real_dlsym() {
  static dlsym_fn f = [] {
    for (const char* v : {"GLIBC_2.34", "GLIBC_2.17", "GLIBC_2.2.5"}) {
      if (void* p = dlvsym(RTLD_NEXT, "dlsym", v)) return reinterpret_cast<dlsym_fn>(p);
    }
    fprintf(stderr, "[cgreuse hook] cannot find the real dlsym\n");
    abort();
    return dlsym_fn(nullptr);
  }();
  return f;
}

void* libcuda() {
  static void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  return h;
}

typedef CUresult (*getproc_fn)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);

getproc_fn real_getproc() {
  static getproc_fn f = reinterpret_cast<getproc_fn>(real_dlsym()(libcuda(), "cuGetProcAddress_v2"));
  return f;
}

// The driver's implementation of `name` as of `version`, the version whose signature F is (the
// hook's own symbols shadow libcuda's). The newest version may have another signature: CUDA 13's
// cuCtxGetDevice takes a context too.
template <typename F>
F real(const char* name, int version) {
  void* p = nullptr;
  CUdriverProcAddressQueryResult st;
  if (real_getproc()(name, &p, version, CU_GET_PROC_ADDRESS_DEFAULT, &st) != CUDA_SUCCESS || !p) {
    fprintf(stderr, "[cgreuse hook] the driver has no %s\n", name);
    abort();
  }
  return reinterpret_cast<F>(p);
}

typedef CUresult (*alloc_fn)(CUdeviceptr*, size_t);
typedef CUresult (*free_fn)(CUdeviceptr);
typedef CUresult (*create_fn)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                              unsigned long long);
typedef CUresult (*map_fn)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle,
                           unsigned long long);
typedef CUresult (*unmap_fn)(CUdeviceptr, size_t);
typedef CUresult (*release_fn)(CUmemGenericAllocationHandle);
typedef CUresult (*access_fn)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
typedef CUresult (*reserve_fn)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
typedef CUresult (*addrfree_fn)(CUdeviceptr, size_t);
typedef CUresult (*getdev_fn)(CUdevice*);
typedef CUresult (*sync_fn)(void);

// The driver's memory functions that the hook calls in several places.
struct Driver {
  getdev_fn ctx_get_device = real<getdev_fn>("cuCtxGetDevice", 2000);
  sync_fn ctx_synchronize = real<sync_fn>("cuCtxSynchronize", 2000);
  reserve_fn address_reserve = real<reserve_fn>("cuMemAddressReserve", 10020);
  addrfree_fn address_free = real<addrfree_fn>("cuMemAddressFree", 10020);
  create_fn create = real<create_fn>("cuMemCreate", 10020);
  release_fn release = real<release_fn>("cuMemRelease", 10020);
  map_fn map = real<map_fn>("cuMemMap", 10020);
  unmap_fn unmap = real<unmap_fn>("cuMemUnmap", 10020);
  access_fn set_access = real<access_fn>("cuMemSetAccess", 10020);
};

const Driver& drv() {
  static const Driver d;
  return d;
}
typedef CUresult (*modload_fn)(CUmodule*, const void*);
typedef CUresult (*modloadex_fn)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
typedef CUresult (*modloadfile_fn)(CUmodule*, const char*);
typedef CUresult (*libload_fn)(CUlibrary*, const void*, CUjit_option*, void**, unsigned int,
                               CUlibraryOption*, void**, unsigned int);
typedef CUresult (*libloadfile_fn)(CUlibrary*, const char*, CUjit_option*, void**, unsigned int,
                                   CUlibraryOption*, void**, unsigned int);

// ------------------------------------------------------------------ windows
std::mutex g_mu;
int g_window = -2;  // -2: not read yet; -1: off
bool g_reserved = false, g_reserve_failed = false;
uint64_t g_cursor[2] = {kWinBase[0], kWinBase[1]};

struct Alloc {
  uint64_t size;
  CUmemGenericAllocationHandle handle;
  CUdevice dev;
  bool page;  // mapped by its owner into a reservation (an expandable segment's page): not ours
};
std::map<uint64_t, Alloc> g_allocs;  // in the active window, by base address
std::map<uint64_t, uint64_t> g_resv;  // reservations handed out from the active window: base -> size

struct Extra {
  uint64_t size;
  CUmemGenericAllocationHandle handle;
  bool owned;       // cgr_map: our physical allocation; cgr_alias: a second mapping of g_allocs[source]
  uint64_t source;
};
std::map<uint64_t, Extra> g_extra;  // cgr_map / cgr_alias, in the other window

// Library placement. A constructor's thread places its reservations and cuMemAlloc's in the
// library area while t_placing > 0, except inside NCCL calls (t_in_nccl), whose own buffers depend
// on NCCL's connection state, not on the constructor.
thread_local int t_placing = 0;
thread_local int t_in_nccl = 0;
bool g_lib_ok = false;
uint64_t g_lib_cursor = kLibBase;  // under g_mu
struct LibRange {
  uint64_t size;
  int kind;  // 0: a cuMemAlloc we made (handle); 1: reserved for the library to map into
  CUmemGenericAllocationHandle handle;
};
std::map<uint64_t, LibRange> g_lib;                               // under g_mu
std::map<uint64_t, std::pair<uint64_t, int>> g_lib_maps;         // library mappings: va -> (size, 1 local / 2 imported)
std::unordered_map<CUmemGenericAllocationHandle, int> g_handle_kind;  // 1: cuMemCreate, 2: imported
// Handles of other processes' memory (cuMemImportFromShareableHandle; NCCL maps its peers' buffers
// so): its pages in the window are no allocations of this process.
std::unordered_set<CUmemGenericAllocationHandle> g_imported;  // under g_mu

bool placing() { return t_placing > 0 && t_in_nccl == 0 && g_lib_ok; }

struct InNccl {
  InNccl() { ++t_in_nccl; }
  ~InNccl() { --t_in_nccl; }
};

// Under g_mu: the next library address for `size` bytes aligned to `align`.
uint64_t lib_take(uint64_t size, uint64_t align) {
  align = std::max<uint64_t>(align, kGran);
  uint64_t va = (g_lib_cursor + align - 1) / align * align;
  if (va + size > kLibBase + kLibSize) return 0;
  g_lib_cursor = va + size;
  return va;
}

int window() {
  if (g_window == -2) {
    const char* e = getenv("CGREUSE_WINDOW");
    g_window = (e && (e[0] == '0' || e[0] == '1') && !e[1]) ? e[0] - '0' : -1;
  }
  return g_window;
}

bool current_device(CUdevice* d) { return drv().ctx_get_device(d) == CUDA_SUCCESS; }

// Under g_mu. Both windows, at fixed addresses, once a context is current.
bool ensure_reserved() {
  if (g_reserved) return true;
  if (g_reserve_failed) return false;
  if (debug()) fprintf(stderr, "[cgreuse hook] reserving: real getproc %p\n", (void*)real_getproc());
  const Driver& cu = drv();
  CUdevice d;
  if (!current_device(&d)) return false;  // no context yet
  if (debug()) fprintf(stderr, "[cgreuse hook] reserving: device %d\n", (int)d);
  for (int w = 0; w < 2; ++w) {
    CUdeviceptr p = 0;
    CUresult r = cu.address_reserve(&p, kWinSize, kGran, kWinBase[w], 0);
    if (debug()) fprintf(stderr, "[cgreuse hook] reserve window %d: CUresult %d, 0x%llx\n", w, (int)r,
                         (unsigned long long)p);
    if (r != CUDA_SUCCESS || p != kWinBase[w]) {
      fprintf(stderr,
              "[cgreuse hook] cannot reserve window %d at 0x%llx (got 0x%llx, CUresult %d); "
              "allocations stay outside the windows\n",
              w, (unsigned long long)kWinBase[w], (unsigned long long)p, (int)r);
      if (r == CUDA_SUCCESS && p) cu.address_free(p, kWinSize);
      if (w == 1) cu.address_free(kWinBase[0], kWinSize);
      g_reserve_failed = true;
      return false;
    }
  }
  {
    CUdeviceptr p = 0;
    CUresult r = cu.address_reserve(&p, kLibSize, kGran, kLibBase, 0);
    g_lib_ok = r == CUDA_SUCCESS && p == kLibBase;
    if (!g_lib_ok) {
      if (r == CUDA_SUCCESS && p) cu.address_free(p, kLibSize);
      fprintf(stderr, "[cgreuse hook] cannot reserve the library area at 0x%llx; library "
                      "placement is off\n", (unsigned long long)kLibBase);
    }
  }
  g_reserved = true;
  fprintf(stderr,
          "[cgreuse hook] windows at 0x%llx and 0x%llx (%llu GiB each); this process allocates in "
          "window %d\n",
          (unsigned long long)kWinBase[0], (unsigned long long)kWinBase[1],
          (unsigned long long)(kWinSize >> 30), window());
  return true;
}

CUresult map_and_access(uint64_t va, uint64_t size, CUmemGenericAllocationHandle h, CUdevice dev) {
  const Driver& cu = drv();
  CUresult r = cu.map(va, size, 0, h, 0);
  if (r != CUDA_SUCCESS) return r;
  CUmemAccessDesc d = {};
  d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  d.location.id = dev;
  d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  r = cu.set_access(va, size, &d, 1);
  if (r != CUDA_SUCCESS) cu.unmap(va, size);
  return r;
}

// A new physical allocation of `size` on `dev`, mapped at `va`.
CUresult new_mapping(uint64_t va, uint64_t size, CUdevice dev, CUmemGenericAllocationHandle* out) {
  const Driver& cu = drv();
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  prop.allocFlags.gpuDirectRDMACapable = 1;  // NCCL may register this memory for GPUDirect RDMA
  CUmemGenericAllocationHandle h;
  CUresult r = cu.create(&h, size, &prop, 0);
  if (r != CUDA_SUCCESS && r != CUDA_ERROR_OUT_OF_MEMORY) {
    prop.allocFlags.gpuDirectRDMACapable = 0;
    r = cu.create(&h, size, &prop, 0);
  }
  if (r != CUDA_SUCCESS) return r;
  r = map_and_access(va, size, h, dev);
  if (r != CUDA_SUCCESS) {
    cu.release(h);
    return r;
  }
  *out = h;
  return CUDA_SUCCESS;
}

bool inside(uint64_t a, uint64_t n, int w) {
  return w >= 0 && w < 2 && a >= kWinBase[w] && a + n <= kWinBase[w] + kWinSize;
}

// Under g_mu: ranges of the active window that are unused again (freed allocations, released
// reservations), by address, each merged with its neighbours; one that reaches the cursor moves
// the cursor back instead. A new allocation or reservation takes the first range it fits in before
// the cursor moves on, so that a process that allocates and frees over and over (an allocator that
// empties its cache at every step) keeps finding addresses.
std::map<uint64_t, uint64_t> g_free;

void give_back(uint64_t a, uint64_t n) {
  auto next = g_free.lower_bound(a);
  if (next != g_free.end() && a + n == next->first) {
    n += next->second;
    next = g_free.erase(next);
  }
  if (next != g_free.begin() && std::prev(next)->first + std::prev(next)->second == a) {
    auto prev = std::prev(next);
    a = prev->first;
    n += prev->second;
    g_free.erase(prev);
  }
  uint64_t& cursor = g_cursor[window()];
  if (a + n == cursor)
    cursor = a;
  else
    g_free.emplace(a, n);
}

// Under g_mu: `n` (> 0) bytes of the active window `w` aligned to `align`, or 0 when they do not
// fit.
uint64_t take(int w, uint64_t n, uint64_t align) {
  for (auto it = g_free.begin(); it != g_free.end(); ++it) {
    const uint64_t lo = it->first, hi = it->first + it->second;
    const uint64_t a = (lo + align - 1) / align * align;
    if (a + n > hi) continue;
    g_free.erase(it);
    if (a > lo) g_free.emplace(lo, a - lo);
    if (a + n < hi) g_free.emplace(a + n, hi - (a + n));
    return a;
  }
  const uint64_t a = (g_cursor[w] + align - 1) / align * align;
  if (!inside(a, n, w)) return 0;
  if (a > g_cursor[w]) g_free.emplace(g_cursor[w], a - g_cursor[w]);
  g_cursor[w] = a + n;
  return a;
}

bool overlaps_extra(uint64_t a, uint64_t n) {
  auto it = g_extra.upper_bound(a);
  if (it != g_extra.begin()) {
    auto p = std::prev(it);
    if (p->first + p->second.size > a) return true;
  }
  return it != g_extra.end() && it->first < a + n;
}

// ------------------------------------------------------------------ binaries
struct Image {
  const char* ext = nullptr;  // the bytes inside a loaded shared object, or null: `copy` holds them
  std::string copy;
  size_t size = 0;            // 0: the format was not recognized
  uint64_t hash = 0;          // computed on first use
  const char* bytes() const { return ext ? ext : copy.data(); }
};
std::mutex g_bin_mu;
std::deque<Image> g_images;
std::unordered_map<uint64_t, size_t> g_module_image, g_library_image;  // handle -> image
std::vector<uint64_t> g_library_order;

uint64_t fnv1a(const void* p, size_t n) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h ? h : 1;
}

const void* unwrap(const void* image) {
  // cudart's __fatBinC_Wrapper_t: {int magic 0x466243b1; int version; const ull* data; void* ...}
  if (*static_cast<const uint32_t*>(image) == 0x466243b1u)
    return *reinterpret_cast<const void* const*>(static_cast<const char*>(image) + 8);
  return image;
}

size_t image_size(const void* image) {
  const char* b = static_cast<const char*>(image);
  uint32_t magic;
  memcpy(&magic, b, 4);
  if (magic == 0xBA55ED50u) {  // fatbin: {u32 magic; u16 version; u16 header size; u64 payload size}
    uint16_t header;
    uint64_t payload;
    memcpy(&header, b + 6, 2);
    memcpy(&payload, b + 8, 8);
    return header + payload;
  }
  if (memcmp(b, ELFMAG, SELFMAG) == 0) {
    const Elf64_Ehdr* e = static_cast<const Elf64_Ehdr*>(image);
    size_t end = e->e_shoff + (size_t)e->e_shnum * e->e_shentsize;
    end = std::max(end, (size_t)(e->e_phoff + (size_t)e->e_phnum * e->e_phentsize));
    const Elf64_Shdr* sh = reinterpret_cast<const Elf64_Shdr*>(b + e->e_shoff);
    for (int i = 0; i < e->e_shnum; ++i)
      if (sh[i].sh_type != SHT_NOBITS) end = std::max(end, (size_t)(sh[i].sh_offset + sh[i].sh_size));
    return end;
  }
  unsigned char c = (unsigned char)b[0];
  if (isprint(c) || isspace(c)) return strlen(b) + 1;  // PTX text
  return 0;
}

size_t record_image(const void* image) {
  image = unwrap(image);
  Image im;
  im.size = image_size(image);
  Dl_info info;
  if (im.size && dladdr(image, &info) && info.dli_fname)
    im.ext = static_cast<const char*>(image);
  else if (im.size)
    im.copy.assign(static_cast<const char*>(image), im.size);
  std::lock_guard<std::mutex> lk(g_bin_mu);
  g_images.push_back(std::move(im));
  return g_images.size() - 1;
}

size_t record_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  Image im;
  im.copy.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  im.size = im.copy.size();
  std::lock_guard<std::mutex> lk(g_bin_mu);
  g_images.push_back(std::move(im));
  return g_images.size() - 1;
}

void note_module(CUmodule m, size_t image) {
  std::lock_guard<std::mutex> lk(g_bin_mu);
  g_module_image[reinterpret_cast<uint64_t>(m)] = image;
}

void note_library(CUlibrary l, size_t image) {
  std::lock_guard<std::mutex> lk(g_bin_mu);
  g_library_image[reinterpret_cast<uint64_t>(l)] = image;
  g_library_order.push_back(reinterpret_cast<uint64_t>(l));
}

// Under g_bin_mu.
int image_info(const std::unordered_map<uint64_t, size_t>& table, uint64_t handle, uint64_t* hash,
               const void** data, uint64_t* size) {
  auto it = table.find(handle);
  if (it == table.end()) return 0;
  Image& im = g_images[it->second];
  if (!im.size) return -1;
  if (!im.hash) im.hash = fnv1a(im.bytes(), im.size);
  *hash = im.hash;
  *data = im.bytes();
  *size = im.size;
  return 1;
}

}  // namespace

// ------------------------------------------------------------------ interposed driver functions
CGR_EXPORT CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytes) {
  static auto real_alloc = real<alloc_fn>("cuMemAlloc", 3020);
  if (window() < 0 || bytes == 0) return real_alloc(dptr, bytes);
  std::lock_guard<std::mutex> lk(g_mu);
  CUdevice dev;
  if (!ensure_reserved() || !current_device(&dev)) return real_alloc(dptr, bytes);
  const int w = window();
  const uint64_t size = (bytes + kGran - 1) / kGran * kGran;
  if (placing()) {  // a library constructor's buffer: the library area
    const uint64_t lva = lib_take(size, kGran);
    if (!lva) return CUDA_ERROR_OUT_OF_MEMORY;
    CUmemGenericAllocationHandle lh;
    CUresult lr = new_mapping(lva, size, dev, &lh);
    if (lr != CUDA_SUCCESS) return lr;
    g_lib[lva] = {size, 0, lh};
    *dptr = lva;
    return CUDA_SUCCESS;
  }
  const uint64_t va = take(w, size, kGran);
  if (!va) return CUDA_ERROR_OUT_OF_MEMORY;
  CUmemGenericAllocationHandle h;
  CUresult r = new_mapping(va, size, dev, &h);
  if (r != CUDA_SUCCESS) {
    give_back(va, size);
    return r;
  }
  g_allocs[va] = {size, h, dev, false};
  *dptr = va;
  return CUDA_SUCCESS;
}

namespace {

// Under g_mu: unmap the second mappings of the allocation at `base` (it goes away), after the
// device's work on them.
void drop_aliases_locked(uint64_t base) {
  bool synced = false;
  for (auto e = g_extra.begin(); e != g_extra.end();) {
    if (!e->second.owned && e->second.source == base) {
      if (!synced) drv().ctx_synchronize(), synced = true;
      drv().unmap(e->first, e->second.size);
      e = g_extra.erase(e);
    } else {
      ++e;
    }
  }
}

// Unmap and release one of our own mappings, after the device's work on it (cuMemFree waits for
// that work; unmapping does not).
void free_mapping(uint64_t va, uint64_t size, CUmemGenericAllocationHandle h) {
  drv().ctx_synchronize();
  drv().unmap(va, size);
  drv().release(h);
}

// Under g_mu: the placed reservation that holds [a, a + n), or g_resv.end().
std::map<uint64_t, uint64_t>::iterator reservation_of(uint64_t a, uint64_t n) {
  auto it = g_resv.upper_bound(a);
  if (it == g_resv.begin()) return g_resv.end();
  --it;
  return a + n <= it->first + it->second ? it : g_resv.end();
}

}  // namespace

CGR_EXPORT CUresult cuMemFree_v2(CUdeviceptr p) {
  static auto real_free = real<free_fn>("cuMemFree", 3020);
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto lib = g_lib.find(p);
    if (lib != g_lib.end() && lib->second.kind == 0) {
      free_mapping(p, lib->second.size, lib->second.handle);
      g_lib.erase(lib);  // the cursor does not go back: the sequence stays the same
      return CUDA_SUCCESS;
    }
    auto it = g_allocs.find(p);
    if (it != g_allocs.end() && !it->second.page) {
      drop_aliases_locked(p);
      free_mapping(p, it->second.size, it->second.handle);
      give_back(p, it->second.size);
      g_allocs.erase(it);
      return CUDA_SUCCESS;
    }
  }
  return real_free(p);
}

// While a library constructor runs: its reservations come from the library area (we own that
// range, so freeing one is only forgotten), and its cuMemCreate'd and imported handles are told
// apart, so that the local ranges' bytes can be saved and restored.
CGR_EXPORT CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t align,
                                        CUdeviceptr addr, unsigned long long flags) {
  if (placing()) {
    std::lock_guard<std::mutex> lk(g_mu);
    const uint64_t n = (size + kGran - 1) / kGran * kGran;
    const uint64_t va = lib_take(n, align);
    if (va) {
      g_lib[va] = {n, 1, 0};
      *ptr = va;
      return CUDA_SUCCESS;
    }
  }
  // Every other reservation (PyTorch's expandable segments, NCCL's buffers) is a range of the
  // active window, which we own: the pages mapped into it are window memory, which a graph can
  // name and LOAD can map a second time (cuMemMap below). One asked at a fixed address is left
  // alone.
  if (window() >= 0 && addr == 0) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (ensure_reserved()) {
      const int w = window();
      const uint64_t a = std::max<uint64_t>(align, kGran);
      const uint64_t n = (size + kGran - 1) / kGran * kGran;
      const uint64_t va = n ? take(w, n, a) : 0;
      if (va) {
        g_resv[va] = n;
        *ptr = va;
        return CUDA_SUCCESS;
      }
    }
  }
  return drv().address_reserve(ptr, size, align, addr, flags);
}

CGR_EXPORT CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_lib.find(ptr);
    if (it != g_lib.end() && it->second.kind == 1) {
      g_lib.erase(it);
      return CUDA_SUCCESS;
    }
    auto r = g_resv.find(ptr);
    if (r != g_resv.end()) {  // its range is used again, unless a page is still mapped in it
      const uint64_t n = r->second;
      g_resv.erase(r);
      auto page = g_allocs.lower_bound(ptr);
      if (page == g_allocs.end() || page->first >= ptr + n) give_back(ptr, n);
      return CUDA_SUCCESS;
    }
  }
  return drv().address_free(ptr, size);
}

CGR_EXPORT CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t size,
                                const CUmemAllocationProp* prop, unsigned long long flags) {
  CUresult r = drv().create(h, size, prop, flags);
  if (r == CUDA_SUCCESS) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_imported.erase(*h);  // a value that an imported handle had before its release
    if (placing()) g_handle_kind[*h] = 1;
  }
  return r;
}

typedef CUresult (*import_fn)(CUmemGenericAllocationHandle*, void*, CUmemAllocationHandleType);
CGR_EXPORT CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* h, void* os_handle,
                                                   CUmemAllocationHandleType type) {
  static auto f = real<import_fn>("cuMemImportFromShareableHandle", 10020);
  CUresult r = f(h, os_handle, type);
  if (r == CUDA_SUCCESS) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_imported.insert(*h);
    if (placing()) g_handle_kind[*h] = 2;
  }
  return r;
}

CGR_EXPORT CUresult cuMemMap(CUdeviceptr va, size_t size, size_t offset,
                             CUmemGenericAllocationHandle h, unsigned long long flags) {
  CUresult r = drv().map(va, size, offset, h, flags);
  if (r != CUDA_SUCCESS) return r;
  if (va >= kLibBase && va < kLibBase + kLibSize) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto k = g_handle_kind.find(h);
    g_lib_maps[va] = {size, k == g_handle_kind.end() ? 1 : k->second};
  } else if (window() >= 0 && offset == 0) {
    // A page mapped into a reservation of the window: an allocation, aliased like a whole one.
    // Not a page of another process's memory: no graph of this process owns it, and SAVE could
    // not read it (a word of packed 32-bit numbers can look like its address).
    typedef CUresult (*props_fn)(CUmemAllocationProp*, CUmemGenericAllocationHandle);
    static auto props = real<props_fn>("cuMemGetAllocationPropertiesFromHandle", 10020);
    std::lock_guard<std::mutex> lk(g_mu);
    if (reservation_of(va, size) != g_resv.end() && !g_imported.count(h)) {
      CUmemAllocationProp p = {};
      CUdevice dev = 0;
      if (props(&p, h) == CUDA_SUCCESS && p.location.type == CU_MEM_LOCATION_TYPE_DEVICE)
        dev = p.location.id;
      else
        current_device(&dev);
      g_allocs[va] = {size, h, dev, true};
    }
  }
  return r;
}

CGR_EXPORT CUresult cuMemUnmap(CUdeviceptr va, size_t size) {
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_lib_maps.erase(va);
    // Pages that go away: their second mappings first, as cuMemFree does for allocations.
    for (auto it = g_allocs.lower_bound(va); it != g_allocs.end() && it->first < va + size;) {
      if (!it->second.page) {
        ++it;
        continue;
      }
      drop_aliases_locked(it->first);
      it = g_allocs.erase(it);
    }
  }
  return drv().unmap(va, size);
}

CGR_EXPORT CUresult cuModuleLoadData(CUmodule* m, const void* image) {
  static auto f = real<modload_fn>("cuModuleLoadData", 2000);
  CUresult r = f(m, image);
  if (r == CUDA_SUCCESS) note_module(*m, record_image(image));
  return r;
}

CGR_EXPORT CUresult cuModuleLoadDataEx(CUmodule* m, const void* image, unsigned int n,
                                       CUjit_option* o, void** v) {
  static auto f = real<modloadex_fn>("cuModuleLoadDataEx", 2010);
  CUresult r = f(m, image, n, o, v);
  if (r == CUDA_SUCCESS) note_module(*m, record_image(image));
  return r;
}

CGR_EXPORT CUresult cuModuleLoadFatBinary(CUmodule* m, const void* fatbin) {
  static auto f = real<modload_fn>("cuModuleLoadFatBinary", 2000);
  CUresult r = f(m, fatbin);
  if (r == CUDA_SUCCESS) note_module(*m, record_image(fatbin));
  return r;
}

CGR_EXPORT CUresult cuModuleLoad(CUmodule* m, const char* path) {
  static auto f = real<modloadfile_fn>("cuModuleLoad", 2000);
  CUresult r = f(m, path);
  if (r == CUDA_SUCCESS) note_module(*m, record_file(path));
  return r;
}

CGR_EXPORT CUresult cuLibraryLoadData(CUlibrary* l, const void* code, CUjit_option* jo, void** jv,
                                      unsigned int jn, CUlibraryOption* lo, void** lv,
                                      unsigned int ln) {
  static auto f = real<libload_fn>("cuLibraryLoadData", 12000);
  CUresult r = f(l, code, jo, jv, jn, lo, lv, ln);
  if (r == CUDA_SUCCESS) note_library(*l, record_image(code));
  return r;
}

CGR_EXPORT CUresult cuLibraryLoadFromFile(CUlibrary* l, const char* path, CUjit_option* jo,
                                          void** jv, unsigned int jn, CUlibraryOption* lo,
                                          void** lv, unsigned int ln) {
  static auto f = real<libloadfile_fn>("cuLibraryLoadFromFile", 12000);
  CUresult r = f(l, path, jo, jv, jn, lo, lv, ln);
  if (r == CUDA_SUCCESS) note_library(*l, record_file(path));
  return r;
}

namespace {

// ------------------------------------------------------------------ the eager-access audit
// With CGREUSE_AUDIT=1, kernel launches, copies and memsets go through the wrappers below. While
// an audit runs (cgr_audit_start, after SAVE), every address they name that falls in one of the
// audited ranges (graph memory that a LOAD process fills from the archive or leaves as scratch) is
// recorded with the operation: eager code that uses such memory shares state with the graph that
// the archive does not carry. NCCL calls are checked in audit_nccl() below, by the bytes their
// buffers span.
std::atomic<bool> g_audit_on{false};
std::mutex g_audit_mu;
std::vector<std::pair<uint64_t, uint64_t>> g_audit_ranges;  // sorted, disjoint [lo, hi)
struct AuditHit {
  uint64_t count = 0;
  uint64_t first = 0;
  std::string raw;    // the kernel argument's bytes at the first hit (stale-word checks)
  unsigned grid = 0;  // that launch's gridDim.x (which slots of a tensor list it reads)
};
// (range, operation, argument index or -1, byte offset in the argument)
typedef std::tuple<int, std::string, int, int> AuditKey;
std::map<AuditKey, AuditHit> g_audit_hits;

bool audit_enabled() {
  static bool on = [] {
    const char* e = getenv("CGREUSE_AUDIT");
    return e && e[0] == '1';
  }();
  return on;
}

// Under g_audit_mu: the audited range that holds `w`, or -1.
int audit_range_locked(uint64_t w) {
  auto it = std::upper_bound(g_audit_ranges.begin(), g_audit_ranges.end(),
                             std::pair<uint64_t, uint64_t>(w, UINT64_MAX));
  if (it == g_audit_ranges.begin()) return -1;
  --it;
  return w < it->second ? static_cast<int>(it - g_audit_ranges.begin()) : -1;
}

// Under g_audit_mu: one more hit of `range`. `arg` / `off`: where the word sits in a kernel's
// arguments (-1: not a kernel), `raw`: that argument's bytes.
void audit_count_locked(int range, uint64_t w, const std::string& op, int arg = -1, int off = 0,
                        const char* raw = nullptr, size_t raw_n = 0, unsigned grid = 0) {
  AuditHit& h = g_audit_hits[AuditKey(range, op, arg, off)];
  if (!h.count) {
    h.first = w;
    if (raw) h.raw.assign(raw, std::min(raw_n, (size_t)16384));
    h.grid = grid;
  }
  ++h.count;
}

// What the audit saw while it ran: eager kernel launches, copies and memsets. Evidence that it
// watched the eager work, not only that it found nothing. And how many words in audited memory it
// left out as stale (below).
enum AuditSeen { SEEN_LAUNCH, SEEN_COPY, SEEN_SET, SEEN_STALE, SEEN_COUNT };
std::atomic<uint64_t> g_audit_seen[SEEN_COUNT];

// ------------------------------------------------------------------ stale argument words
// Kernels that take a struct by value whose unused slots keep old bytes, old device addresses
// among them: PyTorch's legacy elementwise kernels (an OffsetCalculator: the slots past `dims`),
// its reduction kernels (a ReduceOp, whose config and calculators are 4-byte integers) and the
// multi-tensor kernels of PyTorch, Transformer Engine and Apex (a TensorListMetadata: the tensor
// slots and block entries past the launch's). A word in such a slot is no address the kernel
// reads. Which slots a launch uses depends on that launch (its dims, its grid), so every launch
// is classified on its own, before its hits are counted: a slot unused in one launch of a kernel
// can be used in the next. The rules and their checks are python/cgreuse/stale.py's;
// tests/stale_test.py checks that both agree.
namespace stale {

typedef std::vector<std::pair<size_t, size_t>> Ranges;  // byte ranges [a, b) of one argument

template <typename T>
T at(const char* b, size_t off) {
  T v;
  memcpy(&v, b + off, sizeof v);
  return v;
}

size_t up(size_t x, size_t a) { return (x + a - 1) / a * a; }

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

constexpr int kMaxDims = 25;
constexpr size_t kStrides = 4 + 12 * kMaxDims;  // OffsetCalculator: int dims, IntDivider sizes_[25]

// (divisor, m1, shift) at `off` as at::cuda::detail::IntDivider<uint32_t> holds them.
bool divider_ok(const char* b, size_t off) {
  const uint32_t divisor = at<uint32_t>(b, off), m1 = at<uint32_t>(b, off + 4);
  const uint32_t shift = at<uint32_t>(b, off + 8);
  if (divisor < 1 || divisor > 0x7FFFFFFFu) return false;
  uint32_t want = 0;
  while ((1ull << want) < divisor) ++want;
  return shift == want && (uint64_t)m1 == ((1ull << 32) * ((1ull << want) - divisor)) / divisor + 1;
}

// at::native::elementwise_kernel's argument 1: OffsetCalculator<NARGS> (int dims, IntDivider
// sizes_[25], uint32 strides_[25][NARGS]), the NARGS operand pointers, the functor. The host fills
// `dims` dividers and strides only. Needs exactly one NARGS whose pointers lie in [lo, hi) and
// leave at most 64 bytes after them.
Ranges elementwise(const char* b, size_t n, uint64_t lo, uint64_t hi) {
  if (n < kStrides + 4) return {};
  const int dims = at<int32_t>(b, 0);
  if (dims < 1 || dims > kMaxDims) return {};
  for (int i = 0; i < dims; ++i)
    if (!divider_ok(b, 4 + 12 * i)) return {};
  int fits = 0, nargs_fit = 0;
  size_t end_fit = 0;
  for (int nargs = 1; nargs <= 8; ++nargs) {
    const size_t strides_end = kStrides + 4 * nargs * kMaxDims, data = up(strides_end, 8);
    if (n < data + 8 * nargs) break;
    if (n - (data + 8 * nargs) > 64) continue;
    bool ok = true;
    for (int k = 0; k < nargs && ok; ++k) {
      const uint64_t v = at<uint64_t>(b, data + 8 * k);
      ok = lo <= v && v < hi;
    }
    if (ok) ++fits, nargs_fit = nargs, end_fit = strides_end;
  }
  if (fits != 1) return {};
  return {{4 + 12 * (size_t)dims, kStrides}, {kStrides + 4 * (size_t)nargs_fit * dims, end_fit}};
}

bool calculator_ok(const char* b, size_t off) {
  const int dims = at<int32_t>(b, off);
  if (dims < 0 || dims > kMaxDims) return false;
  for (int i = 0; i < dims; ++i)
    if (!divider_ok(b, off + 4 + 12 * i)) return false;
  return true;
}

// at::native::reduce_kernel's argument 0, ReduceOp: ops and identity, a ReduceConfig of 16 4-byte
// fields, OffsetCalculator<1> and <2>, then six pointers. Config and calculators hold no address.
Ranges reduce_op(const char* b, size_t n) {
  const size_t calc1 = 4 + 16 * kMaxDims, calc2 = 4 + 20 * kMaxDims;
  for (size_t config : {8, 16, 24, 32, 40}) {  // after ops and the identity, whose sizes vary
    const size_t out_calc = config + 64 + calc1, pointers = up(out_calc + calc2, 8);
    if (n < pointers + 48) break;
    int32_t c[16];
    memcpy(c, b + config, sizeof c);
    const int esize = c[0], n_in = c[1], n_out = c[2], ctas = c[5], width = c[11], height = c[12];
    const int threads = c[13], out_vec = c[15];
    if ((esize == 1 || esize == 2 || esize == 4 || esize == 8 || esize == 16) && n_in >= 1 &&
        n_out >= 1 && ctas >= 1 && threads >= 1 && threads <= 1024 &&
        (int64_t)threads == (int64_t)width * height &&
        (out_vec == 1 || out_vec == 2 || out_vec == 4 || out_vec == 8) &&
        calculator_ok(b, config + 64) && calculator_ok(b, out_calc))
      return {{config, pointers}};
  }
  return {};
}

// The multi-tensor kernels' TensorListMetadata<depth> (and TE's FP8 variant): void*
// addresses[depth][M], int64 sizes[M], uint8 block_to_tensor[320], int block_to_chunk[320], int
// start_tensor_this_launch, then for FP8 void* fp8_meta_addresses[3][M]. Block b of a launch of
// `grid` blocks reads tensor slot block_to_tensor[b] only.
Ranges tensor_list(const std::string& name, const char* b, size_t n, unsigned grid) {
  static const size_t kTensors[] = {110, 64, 48, 36, 30, 24};
  constexpr size_t kBlocks = 320;
  static const std::string tag = "18TensorListMetadataILi";
  if (name.find("multi_tensor_apply_kernel") == std::string::npos || grid < 1 || grid > kBlocks)
    return {};
  int depth = 0;
  bool fp8 = false, found = false;
  for (size_t p = name.find(tag); p != std::string::npos && !found; p = name.find(tag, p + 1)) {
    size_t q = p + tag.size();  // ILi<digit>E, then Lb0E or Lb1E (FP8), then E
    if (q + 1 >= name.size() || !isdigit((unsigned char)name[q]) || name[q + 1] != 'E') continue;
    size_t r = q + 2;
    bool f = false;
    if (name.compare(r, 2, "Lb") == 0 && r + 3 < name.size() &&
        (name[r + 2] == '0' || name[r + 2] == '1') && name[r + 3] == 'E')
      f = name[r + 2] == '1', r += 4;
    if (r < name.size() && name[r] == 'E') depth = name[q] - '0', fp8 = f, found = true;
  }
  if (!found || depth < 1 || depth > 6) return {};
  const size_t tensors = kTensors[depth - 1];
  const size_t sizes = 8 * depth * tensors, to_tensor = sizes + 8 * tensors;
  const size_t to_chunk = up(to_tensor + kBlocks, 4), base = up(to_chunk + 4 * kBlocks + 4, 8);
  if (n != base + (fp8 ? 24 * tensors : 0)) return {};
  const auto* slot = reinterpret_cast<const unsigned char*>(b + to_tensor);
  for (unsigned i = 0; i < grid; ++i)
    if (slot[i] >= tensors || (i && slot[i] < slot[i - 1]) || at<int32_t>(b, to_chunk + 4 * i) < 0)
      return {};
  const size_t used = slot[grid - 1] + 1;
  for (size_t i = 0; i < used; ++i) {
    const int64_t s = at<int64_t>(b, sizes + 8 * i);
    if (s <= 0 || s >= (int64_t(1) << 40)) return {};
  }
  Ranges out;
  for (int r = 0; r < depth; ++r) out.push_back({8 * (r * tensors + used), 8 * (r + 1) * tensors});
  out.push_back({sizes + 8 * used, to_tensor});
  out.push_back({to_tensor + grid, to_chunk});
  out.push_back({to_chunk + 4 * grid, to_chunk + 4 * kBlocks});
  if (fp8)
    for (int i = 0; i < 3; ++i)
      out.push_back({base + 8 * (i * tensors + used), base + 8 * (i + 1) * tensors});
  Ranges kept;
  for (auto& x : out)
    if (x.first < x.second) kept.push_back(x);
  return kept;
}

// The byte ranges of argument `arg` (bytes [b, b + n)) of kernel `name`, launched with `grid`
// blocks in x, that hold no address the kernel reads. [lo, hi): the window.
Ranges unread(const std::string& name, int arg, const char* b, size_t n, unsigned grid,
              uint64_t lo, uint64_t hi) {
  if (arg == 0 && starts_with(name, "_ZN2at6native13reduce_kernel")) return reduce_op(b, n);
  Ranges t = tensor_list(name, b, n, grid);
  if (!t.empty()) return t;
  if (arg == 1 && starts_with(name, "_ZN2at6native18elementwise_kernel"))
    return elementwise(b, n, lo, hi);
  return {};
}

}  // namespace stale

// Byte spans [a, a + n): every audited range one of them overlaps is a hit (copies and memsets).
void audit_spans(std::initializer_list<std::pair<uint64_t, uint64_t>> spans, const char* op) {
  std::lock_guard<std::mutex> lk(g_audit_mu);
  std::string name(op);
  for (auto& s : spans) {
    uint64_t a = s.first, end = s.first + std::max<uint64_t>(s.second, 1);
    auto it = std::upper_bound(g_audit_ranges.begin(), g_audit_ranges.end(),
                               std::pair<uint64_t, uint64_t>(a, UINT64_MAX));
    if (it != g_audit_ranges.begin() && std::prev(it)->second > a) --it;
    for (; it != g_audit_ranges.end() && it->first < end; ++it) {
      AuditHit& h = g_audit_hits[AuditKey(static_cast<int>(it - g_audit_ranges.begin()), name, -1, 0)];
      if (!h.count) h.first = std::max(a, it->first);
      ++h.count;
    }
  }
}

// Whether work on `s` is being captured (not eager). Per-thread variants pass their default stream
// as CU_STREAM_PER_THREAD.
bool capturing(CUstream s) {
  typedef CUresult (*fn)(CUstream, CUstreamCaptureStatus*);
  static auto is_capturing = real<fn>("cuStreamIsCapturing", 10000);
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  return is_capturing(s, &st) == CUDA_SUCCESS && st != CU_STREAM_CAPTURE_STATUS_NONE;
}

// A kernel's parameters: sizes and name by function (a CUkernel may come as a CUfunction).
struct KernelInfo {
  std::vector<size_t> sizes;
  std::string name;
};
std::unordered_map<CUfunction, KernelInfo> g_kernel_info;

void audit_kernel(CUfunction f, void** params, void** extra, unsigned grid) {
  typedef CUresult (*fparam_fn)(CUfunction, size_t, size_t*, size_t*);
  typedef CUresult (*kparam_fn)(CUkernel, size_t, size_t*, size_t*);
  typedef CUresult (*fname_fn)(const char**, CUfunction);
  typedef CUresult (*kname_fn)(const char**, CUkernel);
  static auto fparam = real<fparam_fn>("cuFuncGetParamInfo", 12040);
  static auto kparam = real<kparam_fn>("cuKernelGetParamInfo", 12040);
  static auto fname = real<fname_fn>("cuFuncGetName", 12030);
  static auto kname = real<kname_fn>("cuKernelGetName", 12030);
  std::lock_guard<std::mutex> lk(g_audit_mu);
  auto it = g_kernel_info.find(f);
  if (it == g_kernel_info.end()) {
    KernelInfo ki;
    const char* name = nullptr;
    bool is_kernel = fname(&name, f) != CUDA_SUCCESS;
    if (is_kernel) kname(&name, reinterpret_cast<CUkernel>(f));
    ki.name = name ? name : "?";
    for (size_t i = 0;; ++i) {
      size_t off, size;
      CUresult r = is_kernel ? kparam(reinterpret_cast<CUkernel>(f), i, &off, &size)
                             : fparam(f, i, &off, &size);
      if (r != CUDA_SUCCESS) break;
      ki.sizes.push_back(size);
    }
    it = g_kernel_info.emplace(f, std::move(ki)).first;
  }
  const uint64_t lo = window() >= 0 ? kWinBase[window()] : 0, hi = lo ? lo + kWinSize : 0;
  auto scan = [&](const char* b, size_t n, int arg) {
    stale::Ranges unread;
    bool classified = false;
    for (size_t o = 0; o + 8 <= n; o += 8) {
      uint64_t w;
      memcpy(&w, b + o, 8);
      const int r = audit_range_locked(w);
      if (r < 0) continue;
      if (arg >= 0 && !classified) {  // this launch's unused slots, once it names audited memory
        unread = stale::unread(it->second.name, arg, b, n, grid, lo, hi);
        classified = true;
      }
      if (std::any_of(unread.begin(), unread.end(),
                      [&](const std::pair<size_t, size_t>& u) { return u.first <= o && o + 8 <= u.second; })) {
        g_audit_seen[SEEN_STALE]++;
        continue;
      }
      audit_count_locked(r, w, it->second.name, arg, (int)o, b, n, grid);
    }
  };
  if (params) {
    for (size_t i = 0; i < it->second.sizes.size(); ++i)
      scan(static_cast<const char*>(params[i]), it->second.sizes[i], (int)i);
  } else if (extra) {
    const char* buf = nullptr;
    size_t n = 0;
    for (void** e = extra; *e != CU_LAUNCH_PARAM_END; e += 2) {
      if (*e == CU_LAUNCH_PARAM_BUFFER_POINTER) buf = static_cast<const char*>(e[1]);
      if (*e == CU_LAUNCH_PARAM_BUFFER_SIZE) n = *static_cast<size_t*>(e[1]);
    }
    if (buf) scan(buf, n, -2);  // the packed argument buffer
  }
}

#define AUDITED() if (g_audit_on.load(std::memory_order_relaxed))

// The driver's launch, copy and memset entry points, wrapped while CGREUSE_AUDIT=1. Libraries get
// them from cuGetProcAddress (at the version they were built for, with or without the per-thread
// default stream flag) and from dlsym (by the exported names: _v2, _ptsz, _ptds), and one function
// comes back at several addresses: an older and a newer implementation, the legacy and the
// per-thread stream variant. So each is matched by name, from the version whose signature the
// wrapper has on (cudaTypedefs.h lists no later signature for any of them, CUDA 13.3), and each
// distinct address gets a slot, up to six per function, with a wrapper per slot. The CUDA
// runtime's own calls (PyTorch's kernels and copies) reach these wrappers too, and so do cuBLAS's
// launches (tests/audit_probe.py).
constexpr int kSlots = 6;
enum AuditFam {
  F_LAUNCH, F_LAUNCHEX, F_LAUNCHCOOP, F_COPY, F_DTOD, F_COPY_SYNC, F_DTOD_SYNC, F_HTOD, F_HTOD_SYNC,
  F_DTOH, F_DTOH_SYNC, F_SET8, F_SET16, F_SET32, F_SET8_SYNC, F_SET16_SYNC, F_SET32_SYNC, F_COUNT
};
std::atomic<void*> g_slot_real[F_COUNT][kSlots];
std::atomic<bool> g_slot_pt[F_COUNT][kSlots];  // the slot's variant takes stream 0 as per-thread

// The stream a call means (0: the variant's default stream), and the slot's real entry point.
template <int F, int S>
CUstream own(CUstream s) {
  return s ? s : g_slot_pt[F][S].load(std::memory_order_relaxed) ? CU_STREAM_PER_THREAD
                                                                  : CU_STREAM_LEGACY;
}
template <int F, int S, typename Fn>
Fn slot_real() {
  return reinterpret_cast<Fn>(g_slot_real[F][S].load(std::memory_order_acquire));
}

void audit_launch(CUstream s, CUfunction f, void** p, void** e, unsigned grid) {
  if (capturing(s)) return;  // not eager
  g_audit_seen[SEEN_LAUNCH]++;
  audit_kernel(f, p, e, grid);
}

// Copies and memsets: the bytes they touch (synchronous ones on their variant's default stream).
void audit_bytes(CUstream s, int what, std::initializer_list<std::pair<uint64_t, uint64_t>> spans,
                 const char* op) {
  if (capturing(s)) return;
  g_audit_seen[what]++;
  audit_spans(spans, op);
}

typedef CUresult (*launch_fn)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                              unsigned, unsigned, CUstream, void**, void**);
typedef CUresult (*launchex_fn)(const CUlaunchConfig*, CUfunction, void**, void**);
typedef CUresult (*launchcoop_fn)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                                  unsigned, unsigned, CUstream, void**);
typedef CUresult (*copy_fn)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*copy_sync_fn)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (*htod_fn)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*htod_sync_fn)(CUdeviceptr, const void*, size_t);
typedef CUresult (*dtoh_fn)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*dtoh_sync_fn)(void*, CUdeviceptr, size_t);
typedef CUresult (*set8_fn)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (*set16_fn)(CUdeviceptr, unsigned short, size_t, CUstream);
typedef CUresult (*set32_fn)(CUdeviceptr, unsigned int, size_t, CUstream);
typedef CUresult (*set8_sync_fn)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*set16_sync_fn)(CUdeviceptr, unsigned short, size_t);
typedef CUresult (*set32_sync_fn)(CUdeviceptr, unsigned int, size_t);

template <int S>
CUresult a_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                  unsigned bz, unsigned sm, CUstream s, void** p, void** e) {
  AUDITED() audit_launch(own<F_LAUNCH, S>(s), f, p, e, gx);
  return slot_real<F_LAUNCH, S, launch_fn>()(f, gx, gy, gz, bx, by, bz, sm, s, p, e);
}
template <int S>
CUresult a_launchex(const CUlaunchConfig* c, CUfunction f, void** p, void** e) {
  AUDITED() audit_launch(own<F_LAUNCHEX, S>(c ? c->hStream : nullptr), f, p, e,
                         c ? c->gridDimX : 0);
  return slot_real<F_LAUNCHEX, S, launchex_fn>()(c, f, p, e);
}
template <int S>
CUresult a_launchcoop(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                      unsigned by, unsigned bz, unsigned sm, CUstream s, void** p) {
  AUDITED() audit_launch(own<F_LAUNCHCOOP, S>(s), f, p, nullptr, gx);
  return slot_real<F_LAUNCHCOOP, S, launchcoop_fn>()(f, gx, gy, gz, bx, by, bz, sm, s, p);
}
template <int S>
CUresult a_copy(CUdeviceptr d, CUdeviceptr src, size_t n, CUstream s) {
  AUDITED() audit_bytes(own<F_COPY, S>(s), SEEN_COPY, {{d, n}, {src, n}}, "memcpy");
  return slot_real<F_COPY, S, copy_fn>()(d, src, n, s);
}
template <int S>
CUresult a_dtod(CUdeviceptr d, CUdeviceptr src, size_t n, CUstream s) {
  AUDITED() audit_bytes(own<F_DTOD, S>(s), SEEN_COPY, {{d, n}, {src, n}}, "memcpy");
  return slot_real<F_DTOD, S, copy_fn>()(d, src, n, s);
}
template <int S>
CUresult a_copy_sync(CUdeviceptr d, CUdeviceptr src, size_t n) {
  AUDITED() audit_bytes(own<F_COPY_SYNC, S>(nullptr), SEEN_COPY, {{d, n}, {src, n}}, "memcpy");
  return slot_real<F_COPY_SYNC, S, copy_sync_fn>()(d, src, n);
}
template <int S>
CUresult a_dtod_sync(CUdeviceptr d, CUdeviceptr src, size_t n) {
  AUDITED() audit_bytes(own<F_DTOD_SYNC, S>(nullptr), SEEN_COPY, {{d, n}, {src, n}}, "memcpy");
  return slot_real<F_DTOD_SYNC, S, copy_sync_fn>()(d, src, n);
}
template <int S>
CUresult a_htod(CUdeviceptr d, const void* src, size_t n, CUstream s) {
  AUDITED() audit_bytes(own<F_HTOD, S>(s), SEEN_COPY, {{d, n}}, "memcpy host to device");
  return slot_real<F_HTOD, S, htod_fn>()(d, src, n, s);
}
template <int S>
CUresult a_htod_sync(CUdeviceptr d, const void* src, size_t n) {
  AUDITED() audit_bytes(own<F_HTOD_SYNC, S>(nullptr), SEEN_COPY, {{d, n}}, "memcpy host to device");
  return slot_real<F_HTOD_SYNC, S, htod_sync_fn>()(d, src, n);
}
template <int S>
CUresult a_dtoh(void* d, CUdeviceptr src, size_t n, CUstream s) {
  AUDITED() audit_bytes(own<F_DTOH, S>(s), SEEN_COPY, {{src, n}}, "memcpy device to host");
  return slot_real<F_DTOH, S, dtoh_fn>()(d, src, n, s);
}
template <int S>
CUresult a_dtoh_sync(void* d, CUdeviceptr src, size_t n) {
  AUDITED() audit_bytes(own<F_DTOH_SYNC, S>(nullptr), SEEN_COPY, {{src, n}}, "memcpy device to host");
  return slot_real<F_DTOH_SYNC, S, dtoh_sync_fn>()(d, src, n);
}
template <int S>
CUresult a_set8(CUdeviceptr d, unsigned char v, size_t n, CUstream s) {
  AUDITED() audit_bytes(own<F_SET8, S>(s), SEEN_SET, {{d, n}}, "memset");
  return slot_real<F_SET8, S, set8_fn>()(d, v, n, s);
}
template <int S>
CUresult a_set16(CUdeviceptr d, unsigned short v, size_t n, CUstream s) {
  AUDITED() audit_bytes(own<F_SET16, S>(s), SEEN_SET, {{d, 2 * (uint64_t)n}}, "memset");
  return slot_real<F_SET16, S, set16_fn>()(d, v, n, s);
}
template <int S>
CUresult a_set32(CUdeviceptr d, unsigned int v, size_t n, CUstream s) {
  AUDITED() audit_bytes(own<F_SET32, S>(s), SEEN_SET, {{d, 4 * (uint64_t)n}}, "memset");
  return slot_real<F_SET32, S, set32_fn>()(d, v, n, s);
}
template <int S>
CUresult a_set8_sync(CUdeviceptr d, unsigned char v, size_t n) {
  AUDITED() audit_bytes(own<F_SET8_SYNC, S>(nullptr), SEEN_SET, {{d, n}}, "memset");
  return slot_real<F_SET8_SYNC, S, set8_sync_fn>()(d, v, n);
}
template <int S>
CUresult a_set16_sync(CUdeviceptr d, unsigned short v, size_t n) {
  AUDITED() audit_bytes(own<F_SET16_SYNC, S>(nullptr), SEEN_SET, {{d, 2 * (uint64_t)n}}, "memset");
  return slot_real<F_SET16_SYNC, S, set16_sync_fn>()(d, v, n);
}
template <int S>
CUresult a_set32_sync(CUdeviceptr d, unsigned int v, size_t n) {
  AUDITED() audit_bytes(own<F_SET32_SYNC, S>(nullptr), SEEN_SET, {{d, 4 * (uint64_t)n}}, "memset");
  return slot_real<F_SET32_SYNC, S, set32_sync_fn>()(d, v, n);
}

struct AuditedFn {
  const char* name;         // cuGetProcAddress's name
  int version;              // the version whose signature the wrappers have
  const char* exported[2];  // dlsym's names: the legacy and the per-thread stream variant
  int fam;
  void* ours[kSlots];
};

#define AFN(name, version, legacy, per_thread, fam, w)                                     \
  {                                                                                        \
    name, version, {legacy, per_thread}, fam, {                                            \
      (void*)&w<0>, (void*)&w<1>, (void*)&w<2>, (void*)&w<3>, (void*)&w<4>, (void*)&w<5>   \
    }                                                                                      \
  }

const std::vector<AuditedFn>& audited_fns() {
  static const std::vector<AuditedFn> t = {
      AFN("cuLaunchKernel", 4000, "cuLaunchKernel", "cuLaunchKernel_ptsz", F_LAUNCH, a_launch),
      AFN("cuLaunchKernelEx", 11060, "cuLaunchKernelEx", "cuLaunchKernelEx_ptsz", F_LAUNCHEX,
          a_launchex),
      AFN("cuLaunchCooperativeKernel", 9000, "cuLaunchCooperativeKernel",
          "cuLaunchCooperativeKernel_ptsz", F_LAUNCHCOOP, a_launchcoop),
      AFN("cuMemcpyAsync", 4000, "cuMemcpyAsync", "cuMemcpyAsync_ptsz", F_COPY, a_copy),
      AFN("cuMemcpyDtoDAsync", 3020, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync_v2_ptsz", F_DTOD,
          a_dtod),
      AFN("cuMemcpy", 4000, "cuMemcpy", "cuMemcpy_ptds", F_COPY_SYNC, a_copy_sync),
      AFN("cuMemcpyDtoD", 3020, "cuMemcpyDtoD_v2", "cuMemcpyDtoD_v2_ptds", F_DTOD_SYNC,
          a_dtod_sync),
      AFN("cuMemcpyHtoDAsync", 3020, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync_v2_ptsz", F_HTOD,
          a_htod),
      AFN("cuMemcpyHtoD", 3020, "cuMemcpyHtoD_v2", "cuMemcpyHtoD_v2_ptds", F_HTOD_SYNC,
          a_htod_sync),
      AFN("cuMemcpyDtoHAsync", 3020, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync_v2_ptsz", F_DTOH,
          a_dtoh),
      AFN("cuMemcpyDtoH", 3020, "cuMemcpyDtoH_v2", "cuMemcpyDtoH_v2_ptds", F_DTOH_SYNC,
          a_dtoh_sync),
      AFN("cuMemsetD8Async", 3020, "cuMemsetD8Async", "cuMemsetD8Async_ptsz", F_SET8, a_set8),
      AFN("cuMemsetD16Async", 3020, "cuMemsetD16Async", "cuMemsetD16Async_ptsz", F_SET16, a_set16),
      AFN("cuMemsetD32Async", 3020, "cuMemsetD32Async", "cuMemsetD32Async_ptsz", F_SET32, a_set32),
      AFN("cuMemsetD8", 3020, "cuMemsetD8_v2", "cuMemsetD8_v2_ptds", F_SET8_SYNC, a_set8_sync),
      AFN("cuMemsetD16", 3020, "cuMemsetD16_v2", "cuMemsetD16_v2_ptds", F_SET16_SYNC,
          a_set16_sync),
      AFN("cuMemsetD32", 3020, "cuMemsetD32_v2", "cuMemsetD32_v2_ptds", F_SET32_SYNC,
          a_set32_sync),
  };
  return t;
}

#undef AFN

// The audit's wrapper for `real`, the entry point `name` (asked from cuGetProcAddress at `version`,
// or from dlsym by its exported name: version -1), or `real` itself when it is not audited (or a
// seventh address of one function turns up: then stderr says so once).
void* audit_wrap(const char* name, int version, bool per_thread, void* real) {
  if (!real || strncmp(name, "cu", 2) ||
      (strncmp(name + 2, "Launch", 6) && strncmp(name + 2, "Memcpy", 6) &&
       strncmp(name + 2, "Memset", 6)))
    return real;
  for (const AuditedFn& f : audited_fns()) {
    bool match = version < 0 ? !strcmp(name, f.exported[0]) || !strcmp(name, f.exported[1])
                             : !strcmp(name, f.name) && version >= f.version;
    if (!match) continue;
    for (int slot = 0; slot < kSlots; ++slot) {
      void* expected = nullptr;
      if (g_slot_real[f.fam][slot].compare_exchange_strong(expected, real)) {
        g_slot_pt[f.fam][slot].store(per_thread);
        return f.ours[slot];
      }
      if (expected == real) return f.ours[slot];
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true))
      fprintf(stderr, "[cgreuse hook] the audit has no slot left for another address of %s: calls "
              "through it are not audited\n", name);
    return real;
  }
  return real;
}

CUresult getproc_v1(const char* symbol, void** pfn, int version, cuuint64_t flags) {
  return cuGetProcAddress_v2(symbol, pfn, version, flags, nullptr);
}

// What cuGetProcAddress hands out: callers ask with many versions (cudart asks for cuMemAlloc as of
// 3020), so the hook compares the driver's answer with the version it replaces.
void* substitute(const char* name, int version, cuuint64_t flags, void* p) {
  if (!strcmp(name, "cuGetProcAddress"))
    return version >= 12000 ? (void*)&cuGetProcAddress_v2 : (void*)&getproc_v1;
  struct Entry {
    const char* name;
    int version;
    void* ours;
    void* real;
  };
  static std::vector<Entry> table = [] {
    std::vector<Entry> t = {
        {"cuMemAlloc", 3020, (void*)&cuMemAlloc_v2, nullptr},
        {"cuMemFree", 3020, (void*)&cuMemFree_v2, nullptr},
        {"cuModuleLoadData", 2000, (void*)&cuModuleLoadData, nullptr},
        {"cuModuleLoadDataEx", 2010, (void*)&cuModuleLoadDataEx, nullptr},
        {"cuModuleLoadFatBinary", 2000, (void*)&cuModuleLoadFatBinary, nullptr},
        {"cuModuleLoad", 2000, (void*)&cuModuleLoad, nullptr},
        {"cuLibraryLoadData", 12000, (void*)&cuLibraryLoadData, nullptr},
        {"cuLibraryLoadFromFile", 12000, (void*)&cuLibraryLoadFromFile, nullptr},
        {"cuMemAddressReserve", 10020, (void*)&cuMemAddressReserve, nullptr},
        {"cuMemAddressFree", 10020, (void*)&cuMemAddressFree, nullptr},
        {"cuMemCreate", 10020, (void*)&cuMemCreate, nullptr},
        {"cuMemImportFromShareableHandle", 10020, (void*)&cuMemImportFromShareableHandle, nullptr},
        {"cuMemMap", 10020, (void*)&cuMemMap, nullptr},
        {"cuMemUnmap", 10020, (void*)&cuMemUnmap, nullptr},
    };
    for (auto& e : t) {
      CUdriverProcAddressQueryResult st;
      if (real_getproc()(e.name, &e.real, e.version, CU_GET_PROC_ADDRESS_DEFAULT, &st) !=
          CUDA_SUCCESS)
        e.real = nullptr;
    }
    return t;
  }();
  for (auto& e : table)
    if (e.real == p && !strcmp(e.name, name)) return e.ours;
  if (audit_enabled())
    return audit_wrap(name, version,
                      version >= 7000 && (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM), p);
  return p;
}

}  // namespace

CGR_EXPORT CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int version,
                                        cuuint64_t flags, CUdriverProcAddressQueryResult* st) {
  CUresult r = real_getproc()(symbol, pfn, version, flags, st);
  if (r == CUDA_SUCCESS && *pfn) {
    void* p = substitute(symbol, version, flags, *pfn);
    if (debug() > 1 || (debug() && p != *pfn))
      fprintf(stderr, "[cgreuse hook] cuGetProcAddress(%s, %d, %llu)%s\n", symbol, version,
              (unsigned long long)flags, p != *pfn ? ": hooked" : "");
    *pfn = p;
  }
  return r;
}

// dlsym(libcuda, name): exact symbol names (libcuda's unversioned cuMemAlloc is the 32-bit v1).
CGR_EXPORT void* dlsym(void* handle, const char* symbol) {
  if (symbol[0] == 'c' && symbol[1] == 'u') {
    if (debug() > 1) fprintf(stderr, "[cgreuse hook] dlsym(%s)\n", symbol);
    static const std::unordered_map<std::string, void*> t = {
        {"cuMemAlloc_v2", (void*)&cuMemAlloc_v2},
        {"cuMemFree_v2", (void*)&cuMemFree_v2},
        {"cuModuleLoadData", (void*)&cuModuleLoadData},
        {"cuModuleLoadDataEx", (void*)&cuModuleLoadDataEx},
        {"cuModuleLoadFatBinary", (void*)&cuModuleLoadFatBinary},
        {"cuModuleLoad", (void*)&cuModuleLoad},
        {"cuLibraryLoadData", (void*)&cuLibraryLoadData},
        {"cuLibraryLoadFromFile", (void*)&cuLibraryLoadFromFile},
        {"cuGetProcAddress_v2", (void*)&cuGetProcAddress_v2},
        {"cuGetProcAddress", (void*)&getproc_v1},
        {"cuMemAddressReserve", (void*)&cuMemAddressReserve},
        {"cuMemAddressFree", (void*)&cuMemAddressFree},
        {"cuMemCreate", (void*)&cuMemCreate},
        {"cuMemImportFromShareableHandle", (void*)&cuMemImportFromShareableHandle},
        {"cuMemMap", (void*)&cuMemMap},
        {"cuMemUnmap", (void*)&cuMemUnmap},
    };
    auto it = t.find(symbol);
    if (it != t.end()) return it->second;
    if (audit_enabled()) {
      size_t n = strlen(symbol);
      bool per_thread = n > 5 && (!strcmp(symbol + n - 5, "_ptsz") || !strcmp(symbol + n - 5, "_ptds"));
      return audit_wrap(symbol, -1, per_thread, real_dlsym()(handle, symbol));
    }
  }
  return real_dlsym()(handle, symbol);
}

// ------------------------------------------------------------------ the runtime's interface
// What this library was built from: cgreuse.build_hook() compiles it with
// -DCGREUSE_SOURCES=<the digest of hook.cpp and cgreuse_abi.h>, without quotes (as the runtime
// extension, whose ninja build would drop them), and hook.require() refuses a library of other
// sources.
#define CGR_QUOTE_(x) #x
#define CGR_QUOTE(x) CGR_QUOTE_(x)
#ifdef CGREUSE_SOURCES
CGR_EXPORT const char* cgr_sources() { return CGR_QUOTE(CGREUSE_SOURCES); }
#else
CGR_EXPORT const char* cgr_sources() { return ""; }
#endif
CGR_EXPORT int cgr_window() { return window(); }
// The runtime's choice of window, before the process's first allocation; CGREUSE_WINDOW, when set,
// wins. Returns the window in effect: -1 when an allocation came first.
CGR_EXPORT int cgr_choose_window(int w) {
  std::lock_guard<std::mutex> lk(g_mu);
  const char* e = getenv("CGREUSE_WINDOW");
  if (g_window == -2 && !(e && e[0]) && (w == 0 || w == 1)) g_window = w;
  return window();
}
CGR_EXPORT uint64_t cgr_window_base(int w) { return (w == 0 || w == 1) ? kWinBase[w] : 0; }
CGR_EXPORT uint64_t cgr_window_size() { return kWinSize; }

CGR_EXPORT int cgr_ready() {
  std::lock_guard<std::mutex> lk(g_mu);
  return window() >= 0 && ensure_reserved() ? 1 : 0;
}

// The active window's allocations: returns their number, fills at most `cap`.
CGR_EXPORT int cgr_allocations(uint64_t* bases, uint64_t* sizes, int cap) {
  std::lock_guard<std::mutex> lk(g_mu);
  int i = 0;
  for (auto& kv : g_allocs) {
    if (i < cap) {
      bases[i] = kv.first;
      sizes[i] = kv.second.size;
    }
    ++i;
  }
  return i;
}

// The allocation of the active window that holds `p`: 1 (fills base and size) or 0.
CGR_EXPORT int cgr_allocation_of(uint64_t p, uint64_t* base, uint64_t* size) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_allocs.upper_bound(p);
  if (it == g_allocs.begin()) return 0;
  --it;
  if (p >= it->first + it->second.size) return 0;
  *base = it->first;
  *size = it->second.size;
  return 1;
}

// Map the whole allocation that starts at `src` (active window) a second time, at `dst` (the
// other window). 0 on success; negative: no such allocation, `dst` not free or not in the other
// window; positive: a CUresult.
CGR_EXPORT int cgr_alias(uint64_t dst, uint64_t src) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (window() < 0 || !ensure_reserved()) return -1;
  auto it = g_allocs.find(src);
  if (it == g_allocs.end()) return -2;
  const uint64_t n = it->second.size;
  if (dst % kGran || !inside(dst, n, 1 - window()) || overlaps_extra(dst, n)) return -3;
  CUresult r = map_and_access(dst, n, it->second.handle, it->second.dev);
  if (r != CUDA_SUCCESS) return (int)r;
  g_extra[dst] = {n, it->second.handle, false, src};
  return 0;
}

// Fresh memory on the current device at [dst, dst + size) in the other window.
CGR_EXPORT int cgr_map(uint64_t dst, uint64_t size) {
  std::lock_guard<std::mutex> lk(g_mu);
  CUdevice dev;
  if (window() < 0 || !ensure_reserved() || !current_device(&dev)) return -1;
  if (dst % kGran || size % kGran || !size || !inside(dst, size, 1 - window()) ||
      overlaps_extra(dst, size))
    return -3;
  CUmemGenericAllocationHandle h;
  CUresult r = new_mapping(dst, size, dev, &h);
  if (r != CUDA_SUCCESS) return (int)r;
  g_extra[dst] = {size, h, true, 0};
  return 0;
}

// The first address of [lo, hi) in the other window that no mapping of this process covers (cgr_map,
// cgr_alias), or 0 when all of it is mapped.
CGR_EXPORT uint64_t cgr_unbuilt(uint64_t lo, uint64_t hi) {
  std::lock_guard<std::mutex> lk(g_mu);
  uint64_t at = lo;
  auto it = g_extra.upper_bound(at);
  if (it != g_extra.begin()) --it;
  for (; at < hi && it != g_extra.end(); ++it) {
    if (it->first + it->second.size <= at) continue;
    if (it->first > at) return at;
    at = it->first + it->second.size;
  }
  return at < hi ? at : 0;
}

// How many mappings this process has made in the other window (cgr_map, cgr_alias): nonzero after
// a LOAD.
CGR_EXPORT int cgr_other_window_mappings() {
  std::lock_guard<std::mutex> lk(g_mu);
  return (int)g_extra.size();
}

CGR_EXPORT int cgr_unmap(uint64_t dst) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_extra.find(dst);
  if (it == g_extra.end()) return -2;
  drv().unmap(dst, it->second.size);
  if (it->second.owned) drv().release(it->second.handle);
  g_extra.erase(it);
  return 0;
}

// The image a module or library was loaded from: 1 (fills hash, data, size); 0: not recorded;
// -1: recorded, but the format was not recognized.
CGR_EXPORT int cgr_module_image(uint64_t module, uint64_t* hash, const void** data, uint64_t* size) {
  std::lock_guard<std::mutex> lk(g_bin_mu);
  return image_info(g_module_image, module, hash, data, size);
}

CGR_EXPORT int cgr_library_image(uint64_t library, uint64_t* hash, const void** data,
                                 uint64_t* size) {
  std::lock_guard<std::mutex> lk(g_bin_mu);
  return image_info(g_library_image, library, hash, data, size);
}

// The recorded libraries, in load order: returns their number, fills at most `cap`.
CGR_EXPORT int cgr_libraries(uint64_t* libs, int cap) {
  std::lock_guard<std::mutex> lk(g_bin_mu);
  int n = (int)g_library_order.size();
  for (int i = 0; i < n && i < cap; ++i) libs[i] = g_library_order[i];
  return n;
}

// ------------------------------------------------------------------ NCCL launch units
// The exported nccl* functions interpose libnccl's for the libraries that link it dynamically
// (PyTorch does). Enums and ncclResult_t are int-sized; comms and streams are pointers.
namespace {

typedef int nccl_result;
typedef void* nccl_comm;
constexpr nccl_result kNcclSuccess = 0;

// libnccl as loaded by the program. PyTorch loads it as a dependency of its CUDA library, outside
// the global scope, so RTLD_NEXT does not see it; it is found by name among the loaded objects.
void* nccl_library() {
  static void* h = [] {
    void* l = dlopen("libnccl.so.2", RTLD_NOW | RTLD_NOLOAD);
    if (l) return l;
    std::string path;
    dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t, void* out) {
          const char* n = info->dlpi_name;
          if (n && strstr(n, "libnccl.so")) {
            *static_cast<std::string*>(out) = n;
            return 1;
          }
          return 0;
        },
        &path);
    return path.empty() ? nullptr : dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
  }();
  return h;
}

void* nccl_real(const char* name) {
  void* p = real_dlsym()(RTLD_NEXT, name);
  if (!p && nccl_library()) p = real_dlsym()(nccl_library(), name);
  if (!p) {
    fprintf(stderr, "[cgreuse hook] libnccl has no %s\n", name);
    abort();
  }
  return p;
}

// The graph `stream` is being captured into, or null.
CUgraph capture_graph(void* stream) {
  typedef CUresult (*info_fn)(CUstream, CUstreamCaptureStatus*, cuuint64_t*, CUgraph*,
                              const CUgraphNode**, const CUgraphEdgeData**, size_t*);
  static auto info = real<info_fn>("cuStreamGetCaptureInfo", 12030);
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  cuuint64_t id = 0;
  CUgraph g = nullptr;
  const CUgraphNode* deps = nullptr;
  const CUgraphEdgeData* data = nullptr;
  size_t n = 0;
  if (info(static_cast<CUstream>(stream), &status, &id, &g, &deps, &data, &n) != CUDA_SUCCESS ||
      status != CU_STREAM_CAPTURE_STATUS_ACTIVE)
    return nullptr;
  return g;
}

// While a capture runs, nodes are only appended, and cuGraphGetNodes lists them in creation order:
// a launch's nodes are the slice between the counts before and after it.
size_t node_count(CUgraph g) {
  typedef CUresult (*nodes_fn)(CUgraph, CUgraphNode*, size_t*);
  static auto nodes = real<nodes_fn>("cuGraphGetNodes", 10000);
  size_t n = 0;
  return nodes(g, nullptr, &n) == CUDA_SUCCESS ? n : 0;
}

struct Unit {
  cgr_nccl_unit u;
  std::vector<cgr_nccl_call> calls;
  std::vector<cgr_nccl_choice> choices;
};
std::mutex g_nccl_mu;
std::unordered_map<CUgraph, std::vector<Unit>> g_units;
std::map<std::pair<uint64_t, int>, cgr_nccl_call> g_premul;  // (comm, op) -> how op was made

thread_local int t_group_depth = 0;
thread_local std::vector<cgr_nccl_call> t_group_calls;
thread_local CUgraph t_group_graph = nullptr;
thread_local int t_group_error = CGR_NCCL_UNIT_OK;
thread_local bool t_issuing = false;  // cgr_nccl_issue's own calls are not recorded

// ------------------------------------------------------------------ NCCL's choices
// NCCL picks an algorithm and a protocol for every collective from its cost model; the channels
// and threads follow from those, the size and the communicator. LOAD issues a graph's NCCL calls
// again in a new process, which can pick differently and then sums in another order (on 128 GPUs
// it did). So the hook is NCCL's tuner plugin as well (NCCL_TUNER_PLUGIN names this library,
// offer_tuner below): NCCL asks it about every collective before it picks, with the cost table it
// picks from. While a capture records a unit, the hook notes the pick, the table's minimum (NCCL
// takes it when the plugin leaves the table alone). When LOAD issues the unit again, the hook
// leaves NCCL only the noted pick, and reports every collective where it could not (another
// collective came, or the pick is not available in this process).
thread_local std::vector<cgr_nccl_choice>* t_noting = nullptr;  // SAVE: the unit being captured
struct Enforcing {
  const cgr_nccl_choice* choices;
  int n, next;
  cgr_nccl_issue_report* report;
};
thread_local Enforcing* t_enforcing = nullptr;  // LOAD: the unit being issued again

struct Noting {
  std::vector<cgr_nccl_choice>* prev;
  explicit Noting(std::vector<cgr_nccl_choice>* v) : prev(t_noting) { t_noting = v; }
  ~Noting() { t_noting = prev; }
};

bool env_flag(const char* name, bool unset) {
  const char* e = getenv(name);
  return e && e[0] ? e[0] == '1' : unset;
}

// NCCL's pick from a cost table (topoGetAlgoInfo): the smallest time that is not negative, the
// first in algorithm, then protocol order. -1.0 marks what is not available.
std::pair<int, int> nccl_pick(const float* t, int na, int np) {
  float best = 3.4e38f;
  std::pair<int, int> out(-1, -1);
  for (int a = 0; a < na; ++a)
    for (int p = 0; p < np; ++p)
      if (t[a * np + p] >= 0.0f && t[a * np + p] < best) best = t[a * np + p], out = {a, p};
  return out;
}

void differ(cgr_nccl_issue_report* r, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void differ(cgr_nccl_issue_report* r, const char* fmt, ...) {
  if (r->differed++ == 0) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(r->first, sizeof r->first, fmt, ap);
    va_end(ap);
  }
}

typedef void (*nccl_logger)(int, unsigned long, const char*, int, const char*, ...);

std::atomic<int> g_tuner_inits{0};  // communicators NCCL gave this tuner (proof that it is active)

nccl_result tuner_init(void** ctx, uint64_t, size_t, size_t, nccl_logger, void*, void*) {
  *ctx = nullptr;
  ++g_tuner_inits;
  return kNcclSuccess;
}

nccl_result tuner_init_v4(size_t, size_t, nccl_logger, void** ctx) {
  *ctx = nullptr;
  ++g_tuner_inits;
  return kNcclSuccess;
}

nccl_result tuner_coll_info(void*, int coll, size_t bytes, int pipe_ops, float** cost_table,
                            int na, int np, int, int*) {
  float* t = reinterpret_cast<float*>(cost_table);  // float[na][np]
  if (env_flag("CGREUSE_NCCL_TEST_PERTURB", false)) {
    // A test: NCCL would pick its second best (LOAD then has to enforce the noted pick).
    int best = -1, second = -1;
    for (int i = 0; i < na * np; ++i) {
      if (t[i] < 0.0f) continue;
      if (best < 0 || t[i] < t[best]) second = best, best = i;
      else if (second < 0 || t[i] < t[second]) second = i;
    }
    if (best >= 0 && second >= 0) std::swap(t[best], t[second]);
  }
  const std::pair<int, int> now = nccl_pick(t, na, np);
  if (Enforcing* e = t_enforcing) {
    cgr_nccl_issue_report* r = e->report;
    ++r->asked;
    if (e->next >= e->n) {
      differ(r, "NCCL tuned collective %d (%zu bytes), more than the %d noted", coll, bytes, e->n);
      return kNcclSuccess;
    }
    const cgr_nccl_choice& c = e->choices[e->next++];
    if (c.coll != coll || c.bytes != bytes || c.pipe_ops != pipe_ops) {
      differ(r, "noted collective %d of %llu bytes (%d ops), NCCL tuned %d of %zu bytes (%d ops)",
             c.coll, (unsigned long long)c.bytes, c.pipe_ops, coll, bytes, pipe_ops);
      return kNcclSuccess;
    }
    if (now.first == c.algo && now.second == c.proto) {
      ++r->same;
      return kNcclSuccess;
    }
    const bool available = c.algo >= 0 && c.algo < na && c.proto >= 0 && c.proto < np &&
                           t[c.algo * np + c.proto] >= 0.0f;
    if (!available || !env_flag("CGREUSE_NCCL_ENFORCE", true)) {
      differ(r, "collective %d of %zu bytes: noted algorithm %d protocol %d%s, NCCL picks %d %d",
             coll, bytes, c.algo, c.proto, available ? "" : " (not available here)", now.first,
             now.second);
      return kNcclSuccess;
    }
    for (int i = 0; i < na * np; ++i)
      if (i != c.algo * np + c.proto) t[i] = -1.0f;  // NCCL_ALGO_PROTO_IGNORE
    ++r->enforced;
    return kNcclSuccess;
  }
  if (t_noting) t_noting->push_back({coll, now.first, now.second, pipe_ops, (uint64_t)bytes});
  return kNcclSuccess;
}

nccl_result tuner_finalize(void*) { return kNcclSuccess; }

// NCCL looks for this library in NCCL_TUNER_PLUGIN: set it to this library's path, unless it names
// another plugin or CGREUSE_NCCL_TUNER=0. An empty NCCL_TUNER_PLUGIN names none (NCCL reads it so
// too; Megatron's test scripts set it so). At load time when CGREUSE_WINDOW is set; else the
// runtime offers it once it has chosen the window (cgr_offer_tuner), before NCCL's first
// communicator.
void offer_tuner() {
  const char* named = getenv("NCCL_TUNER_PLUGIN");
  if ((named && named[0]) || !env_flag("CGREUSE_NCCL_TUNER", true)) return;
  Dl_info info;
  if (dladdr(reinterpret_cast<void*>(&offer_tuner), &info) && info.dli_fname && info.dli_fname[0] == '/')
    setenv("NCCL_TUNER_PLUGIN", info.dli_fname, 1);
}

__attribute__((constructor)) void offer_tuner_at_load() {
  const char* w = getenv("CGREUSE_WINDOW");
  if (w && w[0]) offer_tuner();
}

cgr_nccl_call make_call(int kind, const void* sb, const void* rb, size_t count, int dt, int op,
                        int root, nccl_comm comm) {
  cgr_nccl_call c;
  memset(&c, 0, sizeof c);
  c.kind = kind;
  c.sendbuff = reinterpret_cast<uint64_t>(sb);
  c.recvbuff = reinterpret_cast<uint64_t>(rb);
  c.count = count;
  c.datatype = dt;
  c.op = op;
  c.root = root;
  c.comm = reinterpret_cast<uint64_t>(comm);
  return c;
}

// Run `launch` (where NCCL adds its nodes to `g`, the graph being captured) and record what it
// added as one launch unit of `calls`; `error` is CGR_NCCL_UNIT_OK or what went wrong before.
template <typename F>
nccl_result record_unit(CUgraph g, std::vector<cgr_nccl_call>&& calls, bool grouped, int error,
                        F&& launch) {
  Unit u;
  memset(&u.u, 0, sizeof u.u);
  u.u.first_node = node_count(g);
  nccl_result r;
  {
    Noting noting(&u.choices);  // NCCL tunes the unit's collectives inside the launch
    r = launch();
  }
  u.u.end_node = node_count(g);
  u.u.grouped = grouped;
  u.u.error = error != CGR_NCCL_UNIT_OK ? error
              : r == kNcclSuccess      ? CGR_NCCL_UNIT_OK
                                       : CGR_NCCL_UNIT_FAILED;
  u.calls = std::move(calls);
  std::lock_guard<std::mutex> lk(g_nccl_mu);
  g_units[g].push_back(std::move(u));
  return r;
}

size_t nccl_type_size(int t) {
  static const size_t sizes[] = {1, 1, 4, 4, 8, 8, 2, 4, 8, 2, 1, 1};
  return t >= 0 && t < (int)(sizeof sizes / sizeof sizes[0]) ? sizes[t] : 0;
}

// The audit of an eager NCCL call: every byte its buffers span, a count per rank for the buffers
// of gathers, scatters and all-to-all.
void audit_nccl(const cgr_nccl_call& c) {
  const uint64_t n = c.count * nccl_type_size(c.datatype);
  uint64_t per_rank = n;
  if (c.kind == CGR_NCCL_ALL_GATHER || c.kind == CGR_NCCL_REDUCE_SCATTER ||
      c.kind == CGR_NCCL_ALL_TO_ALL || c.kind == CGR_NCCL_GATHER || c.kind == CGR_NCCL_SCATTER) {
    typedef nccl_result (*count_fn)(nccl_comm, int*);
    static auto comm_count = reinterpret_cast<count_fn>(nccl_real("ncclCommCount"));
    int ranks = 0;
    if (comm_count(reinterpret_cast<nccl_comm>(c.comm), &ranks) == kNcclSuccess && ranks > 0)
      per_rank = n * static_cast<uint64_t>(ranks);
  }
  const bool all_send = c.kind == CGR_NCCL_REDUCE_SCATTER || c.kind == CGR_NCCL_SCATTER ||
                        c.kind == CGR_NCCL_ALL_TO_ALL;
  const bool all_recv = c.kind == CGR_NCCL_ALL_GATHER || c.kind == CGR_NCCL_GATHER ||
                        c.kind == CGR_NCCL_ALL_TO_ALL;
  audit_spans({{c.sendbuff, c.sendbuff ? (all_send ? per_rank : n) : 0},
               {c.recvbuff, c.recvbuff ? (all_recv ? per_rank : n) : 0}},
              "NCCL");
}

// Run `launch`, the real call; if its stream is being captured, record it as a unit, or as part
// of the enclosing group.
template <typename F>
nccl_result record(cgr_nccl_call c, void* stream, F&& launch) {
  InNccl in_nccl;  // NCCL's own buffers are not a library constructor's
  if (t_issuing) return launch();
  CUgraph g = capture_graph(stream);
  if (!g) {
    if (g_audit_on.load(std::memory_order_relaxed)) audit_nccl(c);
    return launch();
  }
  {
    std::lock_guard<std::mutex> lk(g_nccl_mu);
    auto it = g_premul.find({c.comm, c.op});
    if (it != g_premul.end()) {
      c.premul = 1;
      c.premul_datatype = it->second.premul_datatype;
      c.premul_residence = it->second.premul_residence;
      c.premul_scalar_ptr = it->second.premul_scalar_ptr;
      memcpy(c.premul_scalar, it->second.premul_scalar, sizeof c.premul_scalar);
    }
  }
  if (t_group_depth > 0) {
    if (!t_group_graph)
      t_group_graph = g;
    else if (t_group_graph != g)
      t_group_error = CGR_NCCL_UNIT_TWO_CAPTURES;
    t_group_calls.push_back(c);
    return launch();  // enqueued; the nodes appear at the outermost ncclGroupEnd
  }
  return record_unit(g, {c}, false, CGR_NCCL_UNIT_OK, launch);
}

}  // namespace

// NCCL's tuner plugin interfaces: version 5 (NCCL 2.28 to 2.30) and version 4 (NCCL 2.24 to 2.27,
// and later ones too). NCCL takes the newest it finds; both share getCollInfo.
struct cgr_nccl_tuner_v5 {
  const char* name;
  nccl_result (*init)(void**, uint64_t, size_t, size_t, nccl_logger, void*, void*);
  nccl_result (*get_coll_info)(void*, int, size_t, int, float**, int, int, int, int*);
  nccl_result (*finalize)(void*);
};
struct cgr_nccl_tuner_v4 {
  const char* name;
  nccl_result (*init)(size_t, size_t, nccl_logger, void**);
  nccl_result (*get_coll_info)(void*, int, size_t, int, float**, int, int, int, int*);
  nccl_result (*destroy)(void*);
};
extern "C" {
__attribute__((visibility("default"))) cgr_nccl_tuner_v5 ncclTunerPlugin_v5 = {
    "cgreuse", tuner_init, tuner_coll_info, tuner_finalize};
__attribute__((visibility("default"))) cgr_nccl_tuner_v4 ncclTunerPlugin_v4 = {
    "cgreuse", tuner_init_v4, tuner_coll_info, tuner_finalize};
}

// How many communicators NCCL has handed to this tuner: 0 means NCCL did not load it.
CGR_EXPORT int cgr_nccl_tuner_inits() { return g_tuner_inits.load(); }
CGR_EXPORT void cgr_offer_tuner() { offer_tuner(); }

#define NCCL_REAL(name, ...) \
  static auto real_fn = reinterpret_cast<nccl_result (*)(__VA_ARGS__)>(nccl_real(#name))

CGR_EXPORT nccl_result ncclAllReduce(const void* sb, void* rb, size_t count, int dt, int op,
                                     nccl_comm comm, void* stream) {
  NCCL_REAL(ncclAllReduce, const void*, void*, size_t, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_ALL_REDUCE, sb, rb, count, dt, op, 0, comm), stream,
                [&] { return real_fn(sb, rb, count, dt, op, comm, stream); });
}

CGR_EXPORT nccl_result ncclBroadcast(const void* sb, void* rb, size_t count, int dt, int root,
                                     nccl_comm comm, void* stream) {
  NCCL_REAL(ncclBroadcast, const void*, void*, size_t, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_BROADCAST, sb, rb, count, dt, 0, root, comm), stream,
                [&] { return real_fn(sb, rb, count, dt, root, comm, stream); });
}

CGR_EXPORT nccl_result ncclReduce(const void* sb, void* rb, size_t count, int dt, int op, int root,
                                  nccl_comm comm, void* stream) {
  NCCL_REAL(ncclReduce, const void*, void*, size_t, int, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_REDUCE, sb, rb, count, dt, op, root, comm), stream,
                [&] { return real_fn(sb, rb, count, dt, op, root, comm, stream); });
}

CGR_EXPORT nccl_result ncclAllGather(const void* sb, void* rb, size_t sendcount, int dt,
                                     nccl_comm comm, void* stream) {
  NCCL_REAL(ncclAllGather, const void*, void*, size_t, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_ALL_GATHER, sb, rb, sendcount, dt, 0, 0, comm), stream,
                [&] { return real_fn(sb, rb, sendcount, dt, comm, stream); });
}

CGR_EXPORT nccl_result ncclReduceScatter(const void* sb, void* rb, size_t recvcount, int dt, int op,
                                         nccl_comm comm, void* stream) {
  NCCL_REAL(ncclReduceScatter, const void*, void*, size_t, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_REDUCE_SCATTER, sb, rb, recvcount, dt, op, 0, comm), stream,
                [&] { return real_fn(sb, rb, recvcount, dt, op, comm, stream); });
}

CGR_EXPORT nccl_result ncclAlltoAll(const void* sb, void* rb, size_t count, int dt, nccl_comm comm,
                                    void* stream) {
  NCCL_REAL(ncclAlltoAll, const void*, void*, size_t, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_ALL_TO_ALL, sb, rb, count, dt, 0, 0, comm), stream,
                [&] { return real_fn(sb, rb, count, dt, comm, stream); });
}

CGR_EXPORT nccl_result ncclGather(const void* sb, void* rb, size_t count, int dt, int root,
                                  nccl_comm comm, void* stream) {
  NCCL_REAL(ncclGather, const void*, void*, size_t, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_GATHER, sb, rb, count, dt, 0, root, comm), stream,
                [&] { return real_fn(sb, rb, count, dt, root, comm, stream); });
}

CGR_EXPORT nccl_result ncclScatter(const void* sb, void* rb, size_t count, int dt, int root,
                                   nccl_comm comm, void* stream) {
  NCCL_REAL(ncclScatter, const void*, void*, size_t, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_SCATTER, sb, rb, count, dt, 0, root, comm), stream,
                [&] { return real_fn(sb, rb, count, dt, root, comm, stream); });
}

CGR_EXPORT nccl_result ncclSend(const void* sb, size_t count, int dt, int peer, nccl_comm comm,
                                void* stream) {
  NCCL_REAL(ncclSend, const void*, size_t, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_SEND, sb, nullptr, count, dt, 0, peer, comm), stream,
                [&] { return real_fn(sb, count, dt, peer, comm, stream); });
}

CGR_EXPORT nccl_result ncclRecv(void* rb, size_t count, int dt, int peer, nccl_comm comm,
                                void* stream) {
  NCCL_REAL(ncclRecv, void*, size_t, int, int, nccl_comm, void*);
  return record(make_call(CGR_NCCL_RECV, nullptr, rb, count, dt, 0, peer, comm), stream,
                [&] { return real_fn(rb, count, dt, peer, comm, stream); });
}

CGR_EXPORT nccl_result ncclGroupStart() {
  NCCL_REAL(ncclGroupStart, void);
  if (!t_issuing) ++t_group_depth;
  return real_fn();
}

CGR_EXPORT nccl_result ncclGroupEnd() {
  NCCL_REAL(ncclGroupEnd, void);
  InNccl in_nccl;
  if (t_issuing || t_group_depth == 0) return real_fn();
  if (--t_group_depth > 0 || t_group_calls.empty()) return real_fn();
  // The outermost end of a group that recorded calls under capture: the launch happens here.
  CUgraph g = t_group_graph;
  const int error = t_group_error;
  std::vector<cgr_nccl_call> calls = std::move(t_group_calls);
  t_group_calls.clear();
  t_group_graph = nullptr;
  t_group_error = CGR_NCCL_UNIT_OK;
  return record_unit(g, std::move(calls), true, error, [&] { return real_fn(); });
}

// Communicators made inside a library constructor (a group's first use) keep their buffers out
// of the library area too.
struct nccl_unique_id {
  char internal[128];
};
CGR_EXPORT nccl_result ncclCommInitRankConfig(nccl_comm* comm, int nranks, nccl_unique_id id,
                                              int rank, void* config) {
  NCCL_REAL(ncclCommInitRankConfig, nccl_comm*, int, nccl_unique_id, int, void*);
  InNccl in_nccl;
  return real_fn(comm, nranks, id, rank, config);
}

CGR_EXPORT nccl_result ncclCommInitRank(nccl_comm* comm, int nranks, nccl_unique_id id, int rank) {
  NCCL_REAL(ncclCommInitRank, nccl_comm*, int, nccl_unique_id, int);
  InNccl in_nccl;
  return real_fn(comm, nranks, id, rank);
}

CGR_EXPORT nccl_result ncclCommSplit(nccl_comm comm, int color, int key, nccl_comm* newcomm,
                                     void* config) {
  NCCL_REAL(ncclCommSplit, nccl_comm, int, int, nccl_comm*, void*);
  InNccl in_nccl;
  return real_fn(comm, color, key, newcomm, config);
}

CGR_EXPORT nccl_result ncclRedOpCreatePreMulSum(int* op, void* scalar, int dt, int residence,
                                                nccl_comm comm) {
  NCCL_REAL(ncclRedOpCreatePreMulSum, int*, void*, int, int, nccl_comm);
  nccl_result r = real_fn(op, scalar, dt, residence, comm);
  if (r == kNcclSuccess && !t_issuing) {
    cgr_nccl_call t;
    memset(&t, 0, sizeof t);
    t.premul_datatype = dt;
    t.premul_residence = residence;
    if (residence == 1) {  // ncclScalarHostImmediate: the value is read now
      size_t n = std::min(nccl_type_size(dt), sizeof t.premul_scalar);
      memcpy(t.premul_scalar, scalar, n);
    } else {
      t.premul_scalar_ptr = reinterpret_cast<uint64_t>(scalar);
    }
    std::lock_guard<std::mutex> lk(g_nccl_mu);
    g_premul[{reinterpret_cast<uint64_t>(comm), *op}] = t;
  }
  return r;
}

// The units recorded for `graph`: returns their number and sets *num_calls and *num_choices.
CGR_EXPORT int cgr_nccl_count(uint64_t graph, int* num_calls, int* num_choices) {
  std::lock_guard<std::mutex> lk(g_nccl_mu);
  auto it = g_units.find(reinterpret_cast<CUgraph>(graph));
  int units = 0, calls = 0, choices = 0;
  if (it != g_units.end()) {
    units = (int)it->second.size();
    for (auto& u : it->second) calls += (int)u.calls.size(), choices += (int)u.choices.size();
  }
  *num_calls = calls;
  *num_choices = choices;
  return units;
}

// Hands out the units recorded for `graph` (as many as cgr_nccl_count said), with their calls and
// NCCL's choices, and forgets them.
CGR_EXPORT int cgr_nccl_take(uint64_t graph, cgr_nccl_unit* units, cgr_nccl_call* calls,
                             cgr_nccl_choice* choices) {
  std::lock_guard<std::mutex> lk(g_nccl_mu);
  auto it = g_units.find(reinterpret_cast<CUgraph>(graph));
  if (it == g_units.end()) return 0;
  uint32_t k = 0, m = 0;
  int n = 0;
  for (auto& u : it->second) {
    units[n] = u.u;
    units[n].first_call = k;
    units[n].num_calls = (uint32_t)u.calls.size();
    units[n].first_choice = m;
    units[n].num_choices = (uint32_t)u.choices.size();
    for (auto& c : u.calls) calls[k++] = c;
    for (auto& c : u.choices) choices[m++] = c;
    ++n;
  }
  g_units.erase(it);
  return n;
}

// Issue `calls` (in one group if `grouped`) on `stream`, as recorded but for the communicators,
// which the caller has set to this process's. Not recorded. NCCL is made to pick `choices` (the
// unit's noted choices, in the order NCCL tunes them); `report` says how that went. 0, or NCCL's
// error.
CGR_EXPORT int cgr_nccl_issue(const cgr_nccl_call* calls, int n, int grouped, uint64_t stream,
                              const cgr_nccl_choice* choices, int num_choices,
                              cgr_nccl_issue_report* report) {
  typedef nccl_result (*premul_fn)(int*, void*, int, int, nccl_comm);
  typedef nccl_result (*destroy_fn)(int, nccl_comm);
  static auto premul = reinterpret_cast<premul_fn>(nccl_real("ncclRedOpCreatePreMulSum"));
  static auto destroy = reinterpret_cast<destroy_fn>(nccl_real("ncclRedOpDestroy"));
  struct Issuing {
    Enforcing e;
    Issuing(const cgr_nccl_choice* c, int n, cgr_nccl_issue_report* r) : e{c, n, 0, r} {
      t_issuing = true;
      t_enforcing = &e;
    }
    ~Issuing() {
      t_issuing = false;
      t_enforcing = nullptr;
    }
  } issuing(choices, num_choices, report);
  memset(report, 0, sizeof *report);
  void* s = reinterpret_cast<void*>(stream);
  std::vector<std::pair<int, nccl_comm>> made;
  nccl_result r = grouped ? ncclGroupStart() : kNcclSuccess;
  for (int i = 0; i < n && r == kNcclSuccess; ++i) {
    const cgr_nccl_call& c = calls[i];
    nccl_comm comm = reinterpret_cast<nccl_comm>(c.comm);
    const void* sb = reinterpret_cast<const void*>(c.sendbuff);
    void* rb = reinterpret_cast<void*>(c.recvbuff);
    int op = c.op;
    if (c.premul) {
      uint8_t value[sizeof c.premul_scalar];
      memcpy(value, c.premul_scalar, sizeof value);
      void* scalar = c.premul_residence == 1 ? static_cast<void*>(value)
                                             : reinterpret_cast<void*>(c.premul_scalar_ptr);
      r = premul(&op, scalar, c.premul_datatype, c.premul_residence, comm);
      if (r != kNcclSuccess) break;
      made.emplace_back(op, comm);
    }
    switch (c.kind) {
      case CGR_NCCL_ALL_REDUCE: r = ncclAllReduce(sb, rb, c.count, c.datatype, op, comm, s); break;
      case CGR_NCCL_BROADCAST: r = ncclBroadcast(sb, rb, c.count, c.datatype, c.root, comm, s); break;
      case CGR_NCCL_REDUCE: r = ncclReduce(sb, rb, c.count, c.datatype, op, c.root, comm, s); break;
      case CGR_NCCL_ALL_GATHER: r = ncclAllGather(sb, rb, c.count, c.datatype, comm, s); break;
      case CGR_NCCL_REDUCE_SCATTER:
        r = ncclReduceScatter(sb, rb, c.count, c.datatype, op, comm, s);
        break;
      case CGR_NCCL_ALL_TO_ALL: r = ncclAlltoAll(sb, rb, c.count, c.datatype, comm, s); break;
      case CGR_NCCL_GATHER: r = ncclGather(sb, rb, c.count, c.datatype, c.root, comm, s); break;
      case CGR_NCCL_SCATTER: r = ncclScatter(sb, rb, c.count, c.datatype, c.root, comm, s); break;
      case CGR_NCCL_SEND: r = ncclSend(sb, c.count, c.datatype, c.root, comm, s); break;
      case CGR_NCCL_RECV: r = ncclRecv(rb, c.count, c.datatype, c.root, comm, s); break;
      default: r = -1;
    }
  }
  if (grouped) {
    nccl_result e = ncclGroupEnd();
    if (r == kNcclSuccess) r = e;
  }
  for (auto& m : made) destroy(m.first, m.second);  // the enqueued operations keep what they need
  if (issuing.e.next < num_choices)
    differ(report, "NCCL tuned %d collectives, %d were noted", issuing.e.next, num_choices);
  return r;
}

// ------------------------------------------------------------------ the audit's interface
// Start auditing [lo, hi) ranges (2n values, sorted and disjoint). 0, or -1 when CGREUSE_AUDIT is
// not set (the launch wrappers are not in place then).
CGR_EXPORT int cgr_audit_start(const uint64_t* ranges, int n) {
  if (!audit_enabled()) return -1;
  std::lock_guard<std::mutex> lk(g_audit_mu);
  g_audit_ranges.clear();
  for (int i = 0; i < n; ++i) g_audit_ranges.emplace_back(ranges[2 * i], ranges[2 * i + 1]);
  g_audit_hits.clear();
  for (auto& c : g_audit_seen) c.store(0);
  g_audit_on.store(true);
  return 0;
}

// What the running (or last) audit saw (out[0..3]): eager kernel launches, copies, memsets, and
// words in audited memory that it left out as stale.
CGR_EXPORT void cgr_audit_counts(uint64_t* out) {
  for (int i = 0; i < SEEN_COUNT; ++i) out[i] = g_audit_seen[i].load();
}

// The stale rules alone, for tests (tests/stale_test.py): the byte ranges of argument `arg` (bytes
// `raw`, `n` of them) of kernel `name`, launched with `grid` blocks in x, that hold no address the
// kernel reads, as (start, end) pairs in out[0..2 * cap); [lo, hi): the window. Returns their
// number.
CGR_EXPORT int cgr_stale_ranges(const char* name, int arg, const char* raw, uint64_t n,
                                unsigned grid, uint64_t lo, uint64_t hi, uint64_t* out, int cap) {
  stale::Ranges r = stale::unread(name, arg, raw, n, grid, lo, hi);
  for (int i = 0; i < (int)r.size() && i < cap; ++i) out[2 * i] = r[i].first, out[2 * i + 1] = r[i].second;
  return (int)r.size();
}

// Stop; returns the number of (range, operation) hits, which cgr_audit_hit() reads.
CGR_EXPORT int cgr_audit_stop() {
  g_audit_on.store(false);
  std::lock_guard<std::mutex> lk(g_audit_mu);
  return (int)g_audit_hits.size();
}

// Hit i: its range, count, first address, operation, kernel argument index and byte offset (-1
// and 0 for copies, memsets and NCCL), the launch's gridDim.x (0 for those), and up to raw_cap
// bytes of that argument (*raw_n: how many).
CGR_EXPORT int cgr_audit_hit(int i, int* range, uint64_t* count, uint64_t* first, char* op,
                             int op_cap, int* arg, int* offset, unsigned* grid, char* raw,
                             int raw_cap, int* raw_n) {
  std::lock_guard<std::mutex> lk(g_audit_mu);
  if (i < 0 || i >= (int)g_audit_hits.size()) return -1;
  auto it = g_audit_hits.begin();
  std::advance(it, i);
  *range = std::get<0>(it->first);
  *count = it->second.count;
  *first = it->second.first;
  snprintf(op, op_cap, "%s", std::get<1>(it->first).c_str());
  *arg = std::get<2>(it->first);
  *offset = std::get<3>(it->first);
  *grid = it->second.grid;
  *raw_n = (int)std::min(it->second.raw.size(), (size_t)raw_cap);
  memcpy(raw, it->second.raw.data(), *raw_n);
  return 0;
}

// ------------------------------------------------------------------ library placement's interface
// Begin / end placing this thread's allocations and reservations in the library area. begin: 0,
// or -1 when the area could not be reserved.
CGR_EXPORT int cgr_library_begin() {
  {
    std::lock_guard<std::mutex> lk(g_mu);
    ensure_reserved();
  }
  if (!g_lib_ok) return -1;
  ++t_placing;
  return 0;
}

CGR_EXPORT void cgr_library_end() {
  if (t_placing > 0) --t_placing;
}

// The library area's mapped ranges: kind 0 (a placed cuMemAlloc), 1 (local memory the library
// mapped), 2 (a peer's memory it imported). Returns their number, fills at most `cap`.
CGR_EXPORT int cgr_library_ranges(uint64_t* bases, uint64_t* sizes, int* kinds, int cap) {
  std::lock_guard<std::mutex> lk(g_mu);
  int i = 0;
  for (auto& kv : g_lib)
    if (kv.second.kind == 0) {
      if (i < cap) bases[i] = kv.first, sizes[i] = kv.second.size, kinds[i] = 0;
      ++i;
    }
  for (auto& kv : g_lib_maps) {
    if (i < cap) bases[i] = kv.first, sizes[i] = kv.second.first, kinds[i] = kv.second.second;
    ++i;
  }
  return i;
}
