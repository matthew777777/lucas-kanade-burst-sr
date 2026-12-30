// SPDX-License-Identifier: Apache-2.0
#include "lkrl_gpu.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <set>
#include <thread>
#include <vector>

#include "srp_context.h"
#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <vulkan/vulkan_android.h>
#endif

namespace lkrl {

namespace {
std::atomic<int> g_hangs{0};
std::atomic<uint64_t> g_sent{0}, g_back{0};
std::atomic<int64_t> g_last_back_ms{0};
}
int Gpu::HangCount() { return g_hangs.load(); }
std::string Gpu::Activity() {
  const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const uint64_t back = g_back.load(), sent = g_sent.load();
  char b[120];
  std::snprintf(b, sizeof(b), "%llu sent, %llu back, last back %lld ms ago", (unsigned long long)sent, (unsigned long long)back,
                back ? (long long)(now - g_last_back_ms.load()) : -1LL);
  return b;
}

namespace {
double NowMs() {
  return std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Timed {
  double& total;
  double start = NowMs();
  ~Timed() { total += NowMs() - start; }
};
constexpr uint32_t kMaxSets = 256;
constexpr uint32_t kMaxBindings = 12;
// Compiled pipelines of earlier devices in this process (every merge creates up to three devices
// and compiles the same shaders on each). The driver checks the blob's header itself.
std::mutex g_cache_mu;
std::vector<uint8_t> g_cache_blob;
std::string g_cache_file;   // optional copy on disk, so a new process starts warm too
// Slow phones (Redmi with PowerVR, 2026-12-29: a photo was taken while the shaders were still being prepared): once one shader has taken
// this long, finished ones are shared at once instead of at the end, and two devices never build the same one at the same time.
std::atomic<bool> g_slow_compile{false};
uint64_t g_cache_version = 0;   // counts the changes of g_cache_blob
bool g_cache_unsaved = false;
double g_cache_saved_ms = 0;
std::set<uint64_t> g_compiling;
std::condition_variable g_compiled_cv;   // with g_cache_mu

double SlowCompileMs() {
  static const double ms = std::getenv("LKRL_SLOW_COMPILE_MS") ? std::atof(std::getenv("LKRL_SLOW_COMPILE_MS")) : 500.0;   // for tests
  return ms;
}

void SaveBlobLocked() {
  g_cache_unsaved = false;
  g_cache_saved_ms = NowMs();
  if (g_cache_file.empty() || g_cache_blob.empty()) return;
  const std::string tmp = g_cache_file + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return;
  const bool ok = std::fwrite(g_cache_blob.data(), 1, g_cache_blob.size(), f) == g_cache_blob.size();
  std::fclose(f);
  if (ok) std::rename(tmp.c_str(), g_cache_file.c_str()); else std::remove(tmp.c_str());
}
}  // namespace

void Gpu::SetPipelineCacheFile(const std::string& path) {
  std::lock_guard<std::mutex> l(g_cache_mu);
  if (path == g_cache_file) return;
  g_cache_file = path;
  if (!g_cache_blob.empty() || path.empty()) return;
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n > 0 && n < (64L << 20)) {
      g_cache_blob.resize(size_t(n));
      if (std::fread(g_cache_blob.data(), 1, size_t(n), f) != size_t(n)) g_cache_blob.clear();
    }
    std::fclose(f);
  }
}

namespace {
std::mutex g_step_mu;
std::string g_step_file;
int g_step_count = 0;

void NoteStep(const char* what, uint32_t hash, size_t bytes) {
  std::lock_guard<std::mutex> l(g_step_mu);
  if (g_step_file.empty()) return;
  if (FILE* f = std::fopen(g_step_file.c_str(), "wb")) {   // closed before the driver is called, so a crash there keeps it
    std::fprintf(f, "%s %d hash %08x bytes %zu\n", what, ++g_step_count, hash, bytes);
    std::fclose(f);
  }
}
// Waits for a fence without trusting the driver to come back: on the Zenfone 9 (Adreno 730, driver 0615) vkWaitForFences ignored its own
// time limit after a GPU reset, so a hung merge never ended (2026-12-27). A thread of its own asks for the state and is left behind if even
// that blocks. The thread touches only what it holds itself. It also hands the work in, because vkQueueSubmit can block on a lost device too.
VkResult WatchFence(VkDevice dev, VkQueue queue, VkCommandBuffer cmd, VkFence fence, double limit_ms) {
  struct Watch { std::mutex mu; std::condition_variable cv; VkResult result = VK_NOT_READY; std::atomic<bool> stop{false}; };
  auto w = std::make_shared<Watch>();
  std::thread([w, dev, queue, cmd, fence] {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult r = vkQueueSubmit(queue, 1, &si, fence);
    if (r == VK_SUCCESS) r = VK_NOT_READY;
    while (r == VK_NOT_READY && !w->stop) {
      r = vkGetFenceStatus(dev, fence);
      if (r == VK_NOT_READY) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    { std::lock_guard<std::mutex> l(w->mu); w->result = r; }
    w->cv.notify_one();
  }).detach();
  std::unique_lock<std::mutex> l(w->mu);
  w->cv.wait_for(l, std::chrono::duration<double, std::milli>(limit_ms), [&] { return w->result != VK_NOT_READY; });
  w->stop = true;
  return w->result == VK_NOT_READY ? VK_TIMEOUT : w->result;
}
uint32_t CodeHash(const uint32_t* code, size_t bytes) {   // FNV-1a over the words
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < bytes / 4; ++i) h = (h ^ code[i]) * 16777619u;
  return h;
}
}  // namespace

void Gpu::SetStepFile(const std::string& path) {
  std::lock_guard<std::mutex> l(g_step_mu);
  if (path.empty() && !g_step_file.empty()) std::remove(g_step_file.c_str());
  g_step_file = path;
  g_step_count = 0;
}

Gpu::Gpu() {
  NoteStep("device", 0, 0);
  if (srp::Create(&ctx_) != srp::Status::kOk) {
    ctx_ = nullptr;
    return;
  }
  dev_ = srp::NativeDevice(ctx_);
  phys_ = srp::NativePhysicalDevice(ctx_);
  storage16_ = srp::HasStorage16(ctx_);
  if (dev_ == VK_NULL_HANDLE) return;
  vkGetDeviceQueue(dev_, srp::ComputeQueueFamily(ctx_), 0, &queue_);
  vkGetPhysicalDeviceMemoryProperties(phys_, &memprops_);
  {
    // Old Adreno drivers (Qualcomm reports 512.<minor>.x; Zenfone 9 AI2202 Adreno 730 0615 hung in the Vulkan UNet /
    // learned-rejection convs, 2026-12-09; 0800 and 0842 run them fine).
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(phys_, &pr);
    vendor_ = pr.vendorID; driver_ = pr.driverVersion;
    const char* flk = std::getenv("LKRL_NO_FLK");   // "1": as on such a phone, for tests
    fine_align_unsafe_ = std::strstr(pr.deviceName, "Mali-G1-") || (flk && *flk == '1');
    vk_net_unsafe_ = (pr.vendorID == 0x5143 && VK_VERSION_MINOR(pr.driverVersion) < 700) || VulkanNetHangRecorded(vendor_, driver_);
    // Half floats in buffers come out wrong on Qualcomm drivers before 0700: LK-R v2 with far too little green, different at every run
    // (Adreno 730, driver 0615 of 07/2022 and 01/2023; Galaxy S22 Ultra, Z Fold4, Tab S8 Ultra, 2026-12-27). Full floats are right there
    // and not slower.
    const char* no_half = std::getenv("LKRL_NO_HALF");   // "1": as on such a phone, for tests; "0": never
    if (no_half ? *no_half == '1' : pr.vendorID == 0x5143 && VK_VERSION_MINOR(pr.driverVersion) < 700) storage16_ = false;
    // The same drivers reset the GPU when one submission runs too long: short ones, and a single dispatch each after a hang.
    const char* cut = std::getenv("LKRL_CUT");   // dispatches in the first submission, 0 = never cut; for tests
    // PowerVR Rogue too: on a Redmi with a GE8320 (2026-12-29) no tile came back in 10 minutes and the 20 s limit never ended the wait.
    // Not the newer PowerVR of the Pixel 10 and 11, which report another name.
    const bool rogue = pr.vendorID == 0x1010 && std::strstr(pr.deviceName, "Rogue");
    qualcomm_ = pr.vendorID == 0x5143;
    cut_ = cut ? std::atoi(cut) : HangCount() > 0 ? 1 : vk_net_unsafe_ || rogue ? 4 : 0;
    cut_max_ = !cut && HangCount() > 0 ? 1 : 64;
    const char* watch = std::getenv("LKRL_WATCH");
    watch_ = watch ? *watch == '1' : cut_ > 0;
  }

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = srp::ComputeQueueFamily(ctx_);
  vkCreateCommandPool(dev_, &pci, nullptr, &pool_);
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool_;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  vkAllocateCommandBuffers(dev_, &cai, &cmd_);
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  vkCreateFence(dev_, &fci, nullptr, &fence_);

  const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxSets * kMaxBindings},
                                      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxSets * 2}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxSets}};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = kMaxSets;
  dpi.poolSizeCount = 3;
  dpi.pPoolSizes = ps;
  vkCreateDescriptorPool(dev_, &dpi, nullptr, &dpool_);
  VkSamplerCreateInfo smi{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  smi.magFilter = smi.minFilter = VK_FILTER_NEAREST;
  smi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  smi.addressModeU = smi.addressModeV = smi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  vkCreateSampler(dev_, &smi, nullptr, &nearest_);

  std::vector<uint8_t> seed;
  {
    std::lock_guard<std::mutex> l(g_cache_mu);
    seed = g_cache_blob;
    cache_version_ = g_cache_version;
  }
  VkPipelineCacheCreateInfo cci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  cci.initialDataSize = seed.size();
  cci.pInitialData = seed.empty() ? nullptr : seed.data();
  if (vkCreatePipelineCache(dev_, &cci, nullptr, &pcache_) != VK_SUCCESS) pcache_ = VK_NULL_HANDLE;
}

Gpu::~Gpu() {
  for (auto& f : at_destroy_) f();
  if (hung_) return;   // vkDeviceWaitIdle / vkDestroyDevice would block on the hung work: leak the device
  if (dev_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(dev_);
    const auto images = live_images_;
    for (auto kv : images) free(kv.second);
    if (!live_.empty() || !live_pipes_.empty()) {
      size_t bytes = 0;
      for (const auto& kv : live_) bytes += kv.second.bytes;
      char msg[160];
      std::snprintf(msg, sizeof(msg), "lkr: %zu buffers (%.1f MiB) and %zu pipelines were not released by their owner; freed with the device",
                    live_.size(), double(bytes) / 1048576.0, live_pipes_.size());
      std::fprintf(stderr, "%s\n", msg);
#ifdef __ANDROID__
      __android_log_print(ANDROID_LOG_WARN, "RawLensLkr", "%s", msg);
#endif
      const auto bufs = live_;
      for (auto kv : bufs) free(kv.second);
      const auto pipes = live_pipes_;
      for (auto kv : pipes) destroy(kv.second);
    }
    if (pcache_) {
      std::lock_guard<std::mutex> l(g_cache_mu);
      if (g_slow_compile) takeSharedCacheLocked();
      if (shareCacheLocked() || g_cache_unsaved) SaveBlobLocked();
      vkDestroyPipelineCache(dev_, pcache_, nullptr);
    }
    if (qpool_) vkDestroyQueryPool(dev_, qpool_, nullptr);
    vkDestroyDescriptorPool(dev_, dpool_, nullptr);
    if (nearest_) vkDestroySampler(dev_, nearest_, nullptr);
    vkDestroyFence(dev_, fence_, nullptr);
    vkDestroyCommandPool(dev_, pool_, nullptr);
  }
  srp::Destroy(ctx_);
}

std::string Gpu::info() const { return srp::DeviceInfo(ctx_); }

void HostSync::fetch() {
  if (!stale) return;
  std::lock_guard<std::mutex> l(mu);   // another thread that reads the same buffer waits until it is up to date
  if (!stale) return;
  const double t0 = NowMs();
  const VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0, VK_WHOLE_SIZE};
  vkInvalidateMappedMemoryRanges(dev, 1, &r);
  if (us) *us += int64_t(1000.0 * (NowMs() - t0));
  stale = false;
}

Buffer Gpu::alloc(size_t bytes, bool host_read, bool tracked) {
  Timed timer{stats_.alloc_ms};
  Buffer b;
  if (bytes == 0) bytes = 4;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
             VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vkCreateBuffer(dev_, &bi, nullptr, &b.buf) != VK_SUCCESS) return Buffer{};
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev_, b.buf, &req);
  const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
  const VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const VkMemoryPropertyFlags CA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  std::vector<VkMemoryPropertyFlags> want;
  if (host_read) want = {HV | CA | HC, HV | CA};
  want.push_back(DL | HV | HC);
  want.push_back(HV | HC);
  uint32_t type = UINT32_MAX;
  for (VkMemoryPropertyFlags f : want) {
    for (uint32_t i = 0; i < memprops_.memoryTypeCount && type == UINT32_MAX; ++i)
      if ((req.memoryTypeBits & (1u << i)) && (memprops_.memoryTypes[i].propertyFlags & f) == f) type = i;
    if (type != UINT32_MAX) break;
  }
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = type;
  if (type == UINT32_MAX || vkAllocateMemory(dev_, &ai, nullptr, &b.mem) != VK_SUCCESS) {
    vkDestroyBuffer(dev_, b.buf, nullptr);
    return Buffer{};
  }
  vkBindBufferMemory(dev_, b.buf, b.mem, 0);
  vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map);
  b.bytes = bytes;
  ++stats_.allocations;
  stats_.allocated_bytes += bytes;
  stats_.live_bytes += bytes;
  stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.live_bytes);
  const VkMemoryPropertyFlags got = memprops_.memoryTypes[type].propertyFlags;
  b.type = type;
  b.cached = (got & CA) != 0;
  b.coherent = (got & HC) != 0;
  static const bool sync_all = std::getenv("LKRL_SYNC_ALL") && std::getenv("LKRL_SYNC_ALL")[0] == '1';   // as before 2026-12-30, for comparisons
  if (!b.coherent && tracked && !sync_all) {
    tracked_.push_back(std::make_unique<HostSync>());
    b.sync = tracked_.back().get();
    b.sync->dev = dev_; b.sync->mem = b.mem; b.sync->us = &fetch_us_;
  } else if (!b.coherent) noncoherent_.push_back(b);
  live_[b.buf] = b;
  return b;
}

Buffer Gpu::importAhwb(void* ahb, size_t bytes) {
  Buffer b;
#ifdef __ANDROID__
  auto props = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
      vkGetDeviceProcAddr(dev_, "vkGetAndroidHardwareBufferPropertiesANDROID"));
  if (!props || !ahb) return b;
  AHardwareBuffer* hb = static_cast<AHardwareBuffer*>(ahb);
  VkAndroidHardwareBufferPropertiesANDROID hp{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
  if (props(dev_, hb, &hp) != VK_SUCCESS) return b;
  VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.pNext = &eb;
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vkCreateBuffer(dev_, &bi, nullptr, &b.buf) != VK_SUCCESS) return Buffer{};
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev_, b.buf, &req);
  const uint32_t bits = hp.memoryTypeBits & req.memoryTypeBits;
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; i < memprops_.memoryTypeCount && type == UINT32_MAX; ++i) if (bits & (1u << i)) type = i;
  VkImportAndroidHardwareBufferInfoANDROID ii{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID};
  ii.buffer = hb;
  VkMemoryDedicatedAllocateInfo di{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  di.pNext = &ii;
  di.buffer = b.buf;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &di;
  ai.allocationSize = hp.allocationSize;
  ai.memoryTypeIndex = type;
  if (type == UINT32_MAX || vkAllocateMemory(dev_, &ai, nullptr, &b.mem) != VK_SUCCESS) {
    ai.pNext = &ii;   // some drivers refuse the dedicated form for buffers
    if (type == UINT32_MAX || vkAllocateMemory(dev_, &ai, nullptr, &b.mem) != VK_SUCCESS) { vkDestroyBuffer(dev_, b.buf, nullptr); return Buffer{}; }
  }
  if (vkBindBufferMemory(dev_, b.buf, b.mem, 0) != VK_SUCCESS) {
    vkDestroyBuffer(dev_, b.buf, nullptr); vkFreeMemory(dev_, b.mem, nullptr); return Buffer{};
  }
  b.bytes = bytes;
  if (memprops_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map);
  stats_.live_bytes += b.bytes;
  live_[b.buf] = b;
#else
  (void)ahb; (void)bytes;
#endif
  return b;
}

Buffer Gpu::image(uint32_t w, uint32_t h, uint32_t layers, VkFormat format) {
  Timed timer{stats_.alloc_ms};
  Buffer b;
  VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ii.imageType = VK_IMAGE_TYPE_2D;
  ii.format = format;
  ii.extent = {w, h, 1};
  ii.mipLevels = 1;
  ii.arrayLayers = layers;
  ii.samples = VK_SAMPLE_COUNT_1_BIT;
  ii.tiling = VK_IMAGE_TILING_OPTIMAL;
  ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
  VkImageFormatProperties fp;
  if (vkGetPhysicalDeviceImageFormatProperties(phys_, format, ii.imageType, ii.tiling, ii.usage, 0, &fp) != VK_SUCCESS ||
      w > fp.maxExtent.width || h > fp.maxExtent.height || layers > fp.maxArrayLayers) return b;
  if (vkCreateImage(dev_, &ii, nullptr, &b.img) != VK_SUCCESS) return Buffer{};
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(dev_, b.img, &req);
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; i < memprops_.memoryTypeCount && type == UINT32_MAX; ++i)
    if ((req.memoryTypeBits & (1u << i)) && (memprops_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
        !(memprops_.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT))) type = i;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = type;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = b.img;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
  if (type == UINT32_MAX || vkAllocateMemory(dev_, &ai, nullptr, &b.mem) != VK_SUCCESS || vkBindImageMemory(dev_, b.img, b.mem, 0) != VK_SUCCESS ||
      vkCreateImageView(dev_, &vi, nullptr, &b.view) != VK_SUCCESS) {
    vkDestroyImage(dev_, b.img, nullptr);
    if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
    return Buffer{};
  }
  b.bytes = size_t(req.size);
  ++stats_.allocations;
  stats_.allocated_bytes += b.bytes;
  stats_.live_bytes += b.bytes;
  stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.live_bytes);
  live_images_[b.img] = b;
  new_images_.push_back(b.img);
  if (recording_) layoutNewImages();
  return b;
}

Buffer Gpu::linearTexture(uint32_t w, uint32_t h, VkFormat format, size_t* row_pitch) {
  Timed timer{stats_.alloc_ms};
  Buffer b;
  VkFormatProperties f;
  vkGetPhysicalDeviceFormatProperties(phys_, format, &f);
  VkImageFormatProperties fp;
  if (!(f.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) ||
      vkGetPhysicalDeviceImageFormatProperties(phys_, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, 0, &fp) != VK_SUCCESS ||
      w > fp.maxExtent.width || h > fp.maxExtent.height) return b;
  VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ii.imageType = VK_IMAGE_TYPE_2D;
  ii.format = format;
  ii.extent = {w, h, 1};
  ii.mipLevels = ii.arrayLayers = 1;
  ii.samples = VK_SAMPLE_COUNT_1_BIT;
  ii.tiling = VK_IMAGE_TILING_LINEAR;
  ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
  if (vkCreateImage(dev_, &ii, nullptr, &b.img) != VK_SUCCESS) return Buffer{};
  const VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
  VkSubresourceLayout at;
  vkGetImageSubresourceLayout(dev_, b.img, &sub, &at);
  VkMemoryRequirements ri, rb{};
  vkGetImageMemoryRequirements(dev_, b.img, &ri);
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size_t(at.rowPitch) * h;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  bool ok = at.offset == 0 && vkCreateBuffer(dev_, &bi, nullptr, &b.buf) == VK_SUCCESS;
  if (ok) vkGetBufferMemoryRequirements(dev_, b.buf, &rb);
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; ok && i < memprops_.memoryTypeCount && type == UINT32_MAX; ++i)
    if ((ri.memoryTypeBits & rb.memoryTypeBits & (1u << i)) && (memprops_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
        !(memprops_.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT))) type = i;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = std::max(ri.size, rb.size);
  ai.memoryTypeIndex = type;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = b.img;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (!ok || type == UINT32_MAX || vkAllocateMemory(dev_, &ai, nullptr, &b.mem) != VK_SUCCESS || vkBindImageMemory(dev_, b.img, b.mem, 0) != VK_SUCCESS ||
      vkBindBufferMemory(dev_, b.buf, b.mem, 0) != VK_SUCCESS || vkCreateImageView(dev_, &vi, nullptr, &b.view) != VK_SUCCESS) {
    if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
    vkDestroyImage(dev_, b.img, nullptr);
    if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
    return Buffer{};
  }
  *row_pitch = size_t(at.rowPitch);
  b.bytes = size_t(ai.allocationSize);
  ++stats_.allocations;
  stats_.allocated_bytes += b.bytes;
  stats_.live_bytes += b.bytes;
  stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.live_bytes);
  live_images_[b.img] = b;
  new_images_.push_back(b.img);
  if (recording_) layoutNewImages();
  return b;
}

Buffer Gpu::textureOf(const Buffer& of, uint32_t w, uint32_t h, VkFormat format, size_t texel_bytes) {
  Buffer b;
  VkFormatProperties f;
  vkGetPhysicalDeviceFormatProperties(phys_, format, &f);
  VkImageFormatProperties fp;
  if (!of.buf || !(f.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) ||
      vkGetPhysicalDeviceImageFormatProperties(phys_, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, 0, &fp) != VK_SUCCESS ||
      w > fp.maxExtent.width || h > fp.maxExtent.height) return b;
  VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ii.imageType = VK_IMAGE_TYPE_2D;
  ii.format = format;
  ii.extent = {w, h, 1};
  ii.mipLevels = ii.arrayLayers = 1;
  ii.samples = VK_SAMPLE_COUNT_1_BIT;
  ii.tiling = VK_IMAGE_TILING_LINEAR;
  ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
  ii.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;   // the memory already holds the plane
  if (vkCreateImage(dev_, &ii, nullptr, &b.img) != VK_SUCCESS) return Buffer{};
  const VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
  VkSubresourceLayout at;
  vkGetImageSubresourceLayout(dev_, b.img, &sub, &at);
  VkMemoryRequirements ri, rb;
  vkGetImageMemoryRequirements(dev_, b.img, &ri);
  vkGetBufferMemoryRequirements(dev_, of.buf, &rb);
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = b.img;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (at.offset != 0 || at.rowPitch != w * texel_bytes || ri.size > rb.size || !(ri.memoryTypeBits >> of.type & 1) ||
      vkBindImageMemory(dev_, b.img, of.mem, 0) != VK_SUCCESS || vkCreateImageView(dev_, &vi, nullptr, &b.view) != VK_SUCCESS) {
    vkDestroyImage(dev_, b.img, nullptr);
    return Buffer{};
  }
  live_images_[b.img] = b;
  kept_images_.push_back(b.img);
  if (recording_) layoutNewImages();
  return b;
}

void Gpu::layoutNewImages() {
  std::vector<VkImageMemoryBarrier> ib;
  for (VkImage i : new_images_) {
    VkImageMemoryBarrier m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    m.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    m.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    m.image = i;
    m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
    ib.push_back(m);
  }
  new_images_.clear();
  for (VkImage i : kept_images_) {   // textureOf: contents stay
    VkImageMemoryBarrier m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    m.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
    m.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    m.image = i;
    m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ib.push_back(m);
  }
  kept_images_.clear();
  if (!ib.empty())
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, uint32_t(ib.size()), ib.data());
}

void Gpu::free(Buffer& b) {
  if (b.img != VK_NULL_HANDLE) {
    if (!hung_) {
      stats_.live_bytes -= b.bytes;
      live_images_.erase(b.img);
      new_images_.erase(std::remove(new_images_.begin(), new_images_.end(), b.img), new_images_.end());
      kept_images_.erase(std::remove(kept_images_.begin(), kept_images_.end(), b.img), kept_images_.end());
      vkDestroyImageView(dev_, b.view, nullptr);
      vkDestroyImage(dev_, b.img, nullptr);
      if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);   // linearTexture
      vkFreeMemory(dev_, b.mem, nullptr);
    }
    b = Buffer{};
    return;
  }
  if (b.buf == VK_NULL_HANDLE) return;
  if (hung_) { b = Buffer{}; return; }   // may still be in use by the hung submission: leak
  stats_.live_bytes -= b.bytes;
  live_.erase(b.buf);
  for (size_t i = 0; i < noncoherent_.size(); ++i)
    if (noncoherent_[i].buf == b.buf) { noncoherent_.erase(noncoherent_.begin() + long(i)); break; }
  if (b.sync)
    for (size_t i = 0; i < tracked_.size(); ++i)
      if (tracked_[i].get() == b.sync) { tracked_.erase(tracked_.begin() + long(i)); break; }
  if (b.map) vkUnmapMemory(dev_, b.mem);
  vkDestroyBuffer(dev_, b.buf, nullptr);
  vkFreeMemory(dev_, b.mem, nullptr);
  b = Buffer{};
}

static VkDescriptorType BindingType(const Pipeline& p, uint32_t i) {
  return p.sampled >> i & 1 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : p.stored >> i & 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}

Pipeline Gpu::pipeline(const uint32_t* spv, size_t spv_bytes, uint32_t nbind, uint32_t push_bytes, uint32_t sampled, uint32_t stored) {
  Timed timer{stats_.pipeline_ms};
  ++stats_.pipelines;
  Pipeline p;
  p.nbind = nbind;
  p.push = push_bytes;
  p.sampled = sampled;
  p.stored = stored;
  p.code_hash = CodeHash(spv, spv_bytes);
  p.code_bytes = uint32_t(spv_bytes);
  NoteStep("module", p.code_hash, p.code_bytes);
  VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mi.codeSize = spv_bytes;
  mi.pCode = spv;
  vkCreateShaderModule(dev_, &mi, nullptr, &p.mod);
  std::vector<VkDescriptorSetLayoutBinding> b(nbind);
  for (uint32_t i = 0; i < nbind; ++i)
    b[i] = {i, BindingType(p, i), 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = nbind;
  li.pBindings = b.data();
  vkCreateDescriptorSetLayout(dev_, &li, nullptr, &p.dsl);
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &p.dsl;
  pli.pushConstantRangeCount = push_bytes ? 1 : 0;
  pli.pPushConstantRanges = &pr;
  vkCreatePipelineLayout(dev_, &pli, nullptr, &p.layout);
  p.lazy = lazyPipelines;
  if (!p.lazy) compile(p);
  return p;
}

// What other devices of this process have built since this one last looked.
void Gpu::takeSharedCacheLocked() {
  if (!pcache_ || cache_version_ == g_cache_version || g_cache_blob.empty()) return;
  cache_version_ = g_cache_version;
  VkPipelineCacheCreateInfo cci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  cci.initialDataSize = g_cache_blob.size();
  cci.pInitialData = g_cache_blob.data();
  VkPipelineCache other = VK_NULL_HANDLE;
  if (vkCreatePipelineCache(dev_, &cci, nullptr, &other) != VK_SUCCESS) return;
  vkMergePipelineCaches(dev_, pcache_, 1, &other);
  vkDestroyPipelineCache(dev_, other, nullptr);
}

bool Gpu::shareCacheLocked() {
  size_t n = 0;
  if (!pcache_ || vkGetPipelineCacheData(dev_, pcache_, &n, nullptr) != VK_SUCCESS || n <= g_cache_blob.size()) return false;
  std::vector<uint8_t> blob(n);
  if (vkGetPipelineCacheData(dev_, pcache_, &n, blob.data()) != VK_SUCCESS) return false;
  blob.resize(n);
  g_cache_blob.swap(blob);
  cache_version_ = ++g_cache_version;
  g_cache_unsaved = true;
  return true;
}

bool Gpu::compile(const Pipeline& p) {
  const uint64_t key = uint64_t(p.code_hash) << 1 | (cfa_spec_[0] != 0);
  bool mine = false;
  if (g_slow_compile) {
    std::unique_lock<std::mutex> l(g_cache_mu);
    // Another device is building this one: its result is a cache hit here. The limit is for a driver that never comes back.
    g_compiled_cv.wait_for(l, std::chrono::seconds(120), [&] { return g_compiling.count(key) == 0; });
    mine = g_compiling.insert(key).second;
    takeSharedCacheLocked();
  }
  const double t0 = NowMs();
  const bool ok = build(p);
  const double ms = NowMs() - t0;
  if (ms >= SlowCompileMs()) g_slow_compile = true;
  if (g_slow_compile) {
    std::lock_guard<std::mutex> l(g_cache_mu);
    // Shared as soon as it is worth more than the copy; on disk every few seconds, so closing the app loses little.
    if (ms >= 0.2 * SlowCompileMs()) shareCacheLocked();
    if (g_cache_unsaved && NowMs() - g_cache_saved_ms > 5000.0) SaveBlobLocked();
    if (mine) g_compiling.erase(key);
  }
  if (mine) g_compiled_cv.notify_all();
  return ok;
}

bool Gpu::build(const Pipeline& p) {
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  const VkSpecializationMapEntry spec_map[3] = {{900, 0, 4}, {901, 4, 4}, {902, 8, 4}};
  const VkSpecializationInfo spec{3, spec_map, sizeof(cfa_spec_), cfa_spec_};
  const bool block = cfa_spec_[0] != 0;
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
              VK_SHADER_STAGE_COMPUTE_BIT, p.mod, "main", block ? &spec : nullptr};
  ci.layout = p.layout;
  NoteStep("pipeline", p.code_hash, p.code_bytes);
  if (vkCreateComputePipelines(dev_, pcache_, 1, &ci, nullptr, &p.pipe) != VK_SUCCESS || !p.pipe) {
    p.pipe = VK_NULL_HANDLE;
    ++failed_pipelines;
    std::fprintf(stderr, "lkr: pipeline creation failed\n");
  }
  if (p.pipe) live_pipes_[p.pipe] = p;
  return p.pipe != VK_NULL_HANDLE;
}

void Gpu::destroy(Pipeline& p) {
  if (hung_) { p = Pipeline{}; return; }
  live_pipes_.erase(p.pipe);
  if (p.pipe) vkDestroyPipeline(dev_, p.pipe, nullptr);
  if (p.layout) vkDestroyPipelineLayout(dev_, p.layout, nullptr);
  if (p.dsl) vkDestroyDescriptorSetLayout(dev_, p.dsl, nullptr);
  if (p.mod) vkDestroyShaderModule(dev_, p.mod, nullptr);
  p = Pipeline{};
}

VkDescriptorSet Gpu::set(const Pipeline& p, std::initializer_list<const Buffer*> bufs) {
  Timed timer{stats_.sets_ms};
  ++stats_.sets;
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = dpool_;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &p.dsl;
  VkDescriptorSet s = VK_NULL_HANDLE;
  if (vkAllocateDescriptorSets(dev_, &ai, &s) != VK_SUCCESS) {
    std::fprintf(stderr, "lkr: descriptor pool exhausted\n");
    return VK_NULL_HANDLE;
  }
  std::vector<VkDescriptorBufferInfo> info;
  std::vector<VkWriteDescriptorSet> w;
  std::vector<VkDescriptorImageInfo> images;
  images.reserve(bufs.size());
  info.reserve(bufs.size());
  uint32_t i = 0;
  for (const Buffer* b : bufs) { info.push_back({b->buf, 0, VK_WHOLE_SIZE}); images.push_back({nearest_, b->view, VK_IMAGE_LAYOUT_GENERAL}); }
  for (i = 0; i < info.size(); ++i) {
    VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    x.dstSet = s;
    x.dstBinding = i;
    x.descriptorCount = 1;
    x.descriptorType = BindingType(p, i);
    if (x.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) x.pBufferInfo = &info[i]; else x.pImageInfo = &images[i];
    w.push_back(x);
  }
  vkUpdateDescriptorSets(dev_, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
  return s;
}

void Gpu::resetSets() { if (!hung_) vkResetDescriptorPool(dev_, dpool_, 0); }

void Gpu::profile(bool on) {
  if (!on || qpool_) return;
  VkPhysicalDeviceProperties pr;
  vkGetPhysicalDeviceProperties(phys_, &pr);
  ts_period_ns_ = pr.limits.timestampPeriod;
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = 1024;
  vkCreateQueryPool(dev_, &qi, nullptr, &qpool_);
}

std::string Gpu::profileReport() const {
  std::string out;
  char b[96];
  for (size_t i = 0; i < prof_.size(); ++i) {
    const auto& e = prof_[i];
    std::snprintf(b, sizeof(b), "%s%p:%.1f#%d", out.empty() ? "" : " ", (const void*)e.first, e.second, profn_[i]);
    out += b;
  }
  return out;
}

void Gpu::begin() {
  if (hung_) return;   // the command buffer still belongs to the hung submission
  since_cut_ = 0;
  sent_.clear();
  record_start_ms_ = NowMs();
  vkResetCommandBuffer(cmd_, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd_, &bi);
  if (qpool_) vkCmdResetQueryPool(cmd_, qpool_, 0, 1024);
  nq_ = 0;
  qwho_.clear();
  recording_ = true;
  layoutNewImages();
}

void Gpu::barrier() {
  if (hung_) return;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb,
                       0, nullptr, 0, nullptr);
}

void Gpu::dispatch(const Pipeline& p, VkDescriptorSet s, const void* push, uint32_t gx, uint32_t gy,
                   uint32_t gz) {
  if (hung_) return;
  if (s == VK_NULL_HANDLE) { bad_pipe_ = true; return; }   // pool exhausted: submit() reports it, a driver may take the phone down with it
  if (!p.pipe) {
    Timed timer{stats_.pipeline_ms};
    if (!compile(p)) { bad_pipe_ = true; return; }   // submit() then reports the failure
  }
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
  vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &s, 0, nullptr);
  if (p.push) vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push);
  const bool prof = qpool_ && nq_ + 2 <= 1024;
  if (prof) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool_, nq_++);
  vkCmdDispatch(cmd_, gx, gy, gz);
  if (prof) {
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, nq_++);
    qwho_.push_back(&p);
  }
  barrier();
  ++ndispatch_;
  ++stats_.dispatches;
  if (watch_) sent_.push_back(p.code_hash);
  // LKRL_PROF_WALL=1 (with profile(true)): one submission per dispatch, wall time in place of timestamps (drivers without them)
  static const bool wall = std::getenv("LKRL_PROF_WALL") != nullptr;
  if (wall && prof) {
    const double t0 = NowMs();
    submit();
    const double dt = NowMs() - t0;
    for (auto& e : prof_) if (e.first == &p) { e.second += dt; break; }
    begin();
  } else if (cut_ > 0 && ++since_cut_ >= cut_) {
    const double t0 = NowMs();
    if (!submit() && !bad_pipe_) cut_failed_ = true;   // the caller's next submit() reports it
    const double ms = NowMs() - t0;
    if (ms > 100) cut_ = std::max(1, cut_ / 2); else if (ms < 30) cut_ = std::min(cut_max_, cut_ * 2);
    begin();
  }
}

void Gpu::copy(const Buffer& src, const Buffer& dst, size_t bytes) {
  if (hung_) return;
  ++stats_.copies;
  VkBufferCopy r{0, 0, bytes};
  vkCmdCopyBuffer(cmd_, src.buf, dst.buf, 1, &r);
  barrier();
}

void Gpu::fill(const Buffer& dst, uint32_t value) {
  if (hung_) return;
  vkCmdFillBuffer(cmd_, dst.buf, 0, VK_WHOLE_SIZE, value);
  barrier();
}

bool Gpu::submit() {
  if (hung_) { if (recording_) { vkEndCommandBuffer(cmd_); recording_ = false; } last_error = 1000 + int(VK_TIMEOUT); return false; }
  if (cut_failed_) {   // part of this work was already lost
    if (recording_) { vkEndCommandBuffer(cmd_); recording_ = false; }
    cut_failed_ = false;
    return false;
  }
  if (!recording_) return true;
  // Host writes before submit are visible (coherent memory + submit is a
  // host->device domain operation); add the device->host barrier for reads.
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  vkEndCommandBuffer(cmd_);
  stats_.record_ms += NowMs() - record_start_ms_;
  ++stats_.submissions;
  recording_ = false;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  std::vector<VkMappedMemoryRange> ranges;
  for (const Buffer& b : noncoherent_)
    ranges.push_back({VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, VK_WHOLE_SIZE});
  const size_t always = ranges.size();
  for (const auto& t : tracked_) if (t->dirty.exchange(false)) ranges.push_back({VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, t->mem, 0, VK_WHOLE_SIZE});
  const double t_flush = NowMs();
  if (!ranges.empty()) vkFlushMappedMemoryRanges(dev_, uint32_t(ranges.size()), ranges.data());   // CPU writes -> GPU
  ranges.resize(always);
  stats_.coherency_ms += NowMs() - t_flush;
  vkResetFences(dev_, 1, &fence_);
  const double t_queue = NowMs();
  ++g_sent;
  const VkResult rs = watch_ ? VK_SUCCESS : vkQueueSubmit(queue_, 1, &si, fence_);   // watch_: WatchFence hands it in
  stats_.queue_ms += NowMs() - t_queue;
  if (rs != VK_SUCCESS && rs != VK_ERROR_DEVICE_LOST) { last_error = int(rs); return false; }
  const double t_wait = NowMs();
  // Bounded wait (2026-12-09, Zenfone 9 AI2202 Adreno 730 driver 0615): a GPU hang there left this wait blocked
  // forever (LK-R 160 s+ with no progress, every later merge queued behind it). One submission normally takes
  // milliseconds; past kHangMs the device counts as hung: submit fails, the merge errors out, and nothing waits on
  // or frees this device again (free / destroy / ~Gpu leak instead of blocking in the driver).
  static const double kHangMs = std::getenv("LKRL_HANG_MS") ? std::atof(std::getenv("LKRL_HANG_MS")) : 0.0;
  const double limit = kHangMs > 0 ? kHangMs : watch_ && qualcomm_ ? 12000.0 : 20000.0;   // the old Adreno driver resets the GPU after 10 s
  VkResult rw = rs == VK_SUCCESS ? VK_TIMEOUT : rs;
  if (watch_) {
    rw = WatchFence(dev_, queue_, cmd_, fence_, limit);
    // The kernel resets the GPU after 10 s and may then report the fence as done: the work was thrown away, and the next call on this
    // device blocks (Zenfone 9, 2026-12-29). Work this short never takes that long by itself.
    if (qualcomm_ && rw == VK_SUCCESS && NowMs() - t_wait > 8000.0) rw = VK_ERROR_DEVICE_LOST;
  }
  else while (rw == VK_TIMEOUT && NowMs() - t_wait < limit) rw = vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 1000000000ULL);
  stats_.wait_ms += NowMs() - t_wait;
  if (rw == VK_SUCCESS) { ++g_back; g_last_back_ms = int64_t(NowMs()); }
  if (rw == VK_TIMEOUT || rw == VK_ERROR_DEVICE_LOST) {
    hung_ = true;
    g_hangs.fetch_add(1);
    RecordVulkanNetHang(vendor_, driver_);
#ifdef __ANDROID__
    __android_log_print(ANDROID_LOG_ERROR, "RawLensLkr", "gpu: submission %s after %.0f ms; device abandoned",
                        rw == VK_TIMEOUT ? "hung" : "lost", NowMs() - t_wait);
    std::string names;   // what the hung submission ran, by SPIR-V hash (as in SetStepFile's file)
    char h[12];
    for (uint32_t v : sent_) { std::snprintf(h, sizeof(h), " %08x", v); names += h; }
    if (!names.empty()) __android_log_print(ANDROID_LOG_ERROR, "RawLensLkr", "gpu: shaders in it:%.900s", names.c_str());
#endif
  }
  if (rw != VK_SUCCESS) last_error = 1000 + int(rw);
  const bool ok = rw == VK_SUCCESS;
  for (const auto& t : tracked_) t->stale = true;   // invalidated when the CPU asks for them
  const double t_invalidate = NowMs();
  if (ok && !ranges.empty()) vkInvalidateMappedMemoryRanges(dev_, uint32_t(ranges.size()), ranges.data());   // GPU writes -> CPU
  stats_.coherency_ms += NowMs() - t_invalidate;
  if (ok && qpool_ && nq_) {
    Timed timer{stats_.query_ms};
    std::vector<uint64_t> ts(nq_);
    vkGetQueryPoolResults(dev_, qpool_, 0, nq_, nq_ * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    for (size_t i = 0; i < qwho_.size(); ++i) {
      const double ms = double(ts[2 * i + 1] - ts[2 * i]) * ts_period_ns_ * 1e-6;
      bool found = false;
      for (size_t q = 0; q < prof_.size(); ++q)
        if (prof_[q].first == qwho_[i]) { prof_[q].second += ms; ++profn_[q]; found = true; }
      if (!found) { prof_.push_back({qwho_[i], ms}); profn_.push_back(1); }
    }
  }
  return ok && !bad_pipe_;
}

}  // namespace lkrl
