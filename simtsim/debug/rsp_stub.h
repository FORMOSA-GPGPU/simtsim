#pragma once

#include <fmt/core.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "if_debug.h"

enum class PacketResult {
  Handled,
  Resume,
  Disconnect,
};

class RSPStub : public IF_DEBUG_HOOK {
 public:
  RSPStub() = delete;
  RSPStub(uint64_t mem_size, int port, bool log);
  ~RSPStub();
  void set_debug_if(IF_DEBUG *);
  void connect(int port);

  bool should_break(int tid, uint64_t pc) override;
  void on_break(int tid) override;

 private:
  int debug_lane_;
  int debug_target_;
  bool send_stop;
  using Handler = PacketResult (RSPStub::*)(const std::string &);
  std::unordered_map<char, Handler> handlers_;

  PacketResult handle_status(const std::string &p);      // '?'
  PacketResult handle_read_regs(const std::string &p);   // 'g'
  PacketResult handle_write_regs(const std::string &p);  // 'G'
  PacketResult handle_read_reg(const std::string &p);    // 'p'
  PacketResult handle_breakpoint(const std::string &p);  // 'Z', 'z'
  PacketResult handle_memory(const std::string &p);      // 'm', 'M'
  PacketResult handle_query(const std::string &p);       // 'q'
  PacketResult handle_thread_op(const std::string &p);   // 'H'
  PacketResult handle_step(const std::string &p);        // 's'
  PacketResult handle_continue(const std::string &p);    // 'c'
  PacketResult handle_vCont(const std::string &p);       // 'vCont'
  PacketResult handle_kill(const std::string &p);

  std::string build_stop_packet(int tid);
  using QueryHandler = PacketResult (RSPStub::*)(const std::string &params);
  struct QueryEntry {
    std::string prefix;
    QueryHandler handler;
  };
  PacketResult handle_qSupported(const std::string &params);
  PacketResult handle_qOffsets(const std::string &params);
  PacketResult handle_qfThreadInfo(const std::string &params);
  PacketResult handle_qsThreadInfo(const std::string &params);
  PacketResult handle_qHostInfo(const std::string &params);
  PacketResult handle_qProcessInfo(const std::string &params);
  PacketResult handle_qRcmd(const std::string &params);
  PacketResult handle_qC(const std::string &params);
  PacketResult handle_qXfer_features(const std::string &params);
  PacketResult handle_qXfer_memory_map(const std::string &params);
  PacketResult perform_xfer_read(const std::string &full_data,
                                 const std::string &args);
  PacketResult handle_qThreadStopInfo(const std::string &params);
  PacketResult handle_jThreadsInfo(const std::string &params);
  static const std::vector<QueryEntry> query_handlers_;

  using CustomCMDHandler = std::string (RSPStub::*)(const std::string &);
  struct CustomCMDEntry {
    std::string prefix;
    CustomCMDHandler handler;
  };
  std::string handle_cmd_lane(const std::string &params);
  std::string handle_set_debug_warp(const std::string &params);
  std::string handle_get_lane_reg_bytes(const std::string &params);
  static const std::vector<CustomCMDEntry> custom_cmd_handlers_;

  IF_DEBUG *debug_ = nullptr;
  bool enable_log = false;
  int server_fd;
  int client_fd;
  bool need_to_resp;
  uint64_t mem_size;

  enum RunState {
    FREE_RUN,
    SINGLE_STEP,
  } state_;
  std::unordered_set<uint64_t> breakpoint_;

  void log(const char *fmt...);
  void send_packet(const std::string &packet);
  void send_ack();
  void wait_ack();
  std::string receive_packet();
  PacketResult handle_packet(const std::string &packet);
  std::string serialize_regs(const std::array<uint64_t, 32> &reg, uint64_t pc,
                             uint64_t infop, uint64_t hartid, bool active);
  std::string serialize_byte(uint8_t val);
  std::array<int64_t, 32> deserialize_regs(const std::string &data);
  std::tuple<uint64_t, size_t> parse_mem_req(const std::string &packet);
  std::string ascii_hex_encode(const std::string &str);
  std::string ascii_hex_decode(const std::string &str);
};
