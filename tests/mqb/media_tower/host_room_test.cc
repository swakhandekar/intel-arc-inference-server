// host_room_test - common::check_host_room, the --vision-placement host bar: host memory must hold the
// tower's weights and keep kHostKept free for the rest of the process. Host only: no card, no checkpoint.
#include <cstdint>
#include <cstdio>

#include "check.h"
#include "common/host_memory.h"

namespace {

bool refuses(size_t weights, uint64_t available, bool known) {
  try {
    common::check_host_room(weights, common::HostMemory{.available = available, .known = known});
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  constexpr size_t weights = 943'304'960;   // a Qwen tower's weights, docs/13-loader.md
  // one byte short of the weights plus kHostKept: refused; exactly the bar passes
  CHECK(refuses(weights, weights + common::kHostKept - 1, true));
  CHECK(refuses(weights, weights + 1, true));
  CHECK(!refuses(weights, weights + common::kHostKept, true));
  // unknown memory (no MemAvailable) passes, as before
  CHECK(!refuses(weights, 0, false));
  std::printf("PASS\n");
  return 0;
}
