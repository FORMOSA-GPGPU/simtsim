#include "rsp_stub.h"

#include <arpa/inet.h>
#include <fmt/core.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "if_debug.h"

const char TARGET_XML[] = R"(<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target>
  <architecture>riscv:rv64</architecture>
  <feature name="org.gnu.gdb.riscv.cpu">
    <reg name="zero" bitsize="64" type="int" regnum="0" dwarf_regnum="0" ehframe_regnum="0"/>
    <reg name="ra" bitsize="64" type="code_ptr" regnum="1" dwarf_regnum="1" ehframe_regnum="1" generic="ra"/>
    <reg name="sp" bitsize="64" type="data_ptr" regnum="2" dwarf_regnum="2" ehframe_regnum="2" generic="sp"/>
    <reg name="gp" bitsize="64" type="data_ptr" regnum="3" dwarf_regnum="3" ehframe_regnum="3"/>
    <reg name="tp" bitsize="64" type="data_ptr" regnum="4" dwarf_regnum="4" ehframe_regnum="4"/>
    <reg name="t0" bitsize="64" type="int" regnum="5" dwarf_regnum="5" ehframe_regnum="5"/>
    <reg name="t1" bitsize="64" type="int" regnum="6" dwarf_regnum="6" ehframe_regnum="6"/>
    <reg name="t2" bitsize="64" type="int" regnum="7" dwarf_regnum="7" ehframe_regnum="7"/>
    <reg name="s0" bitsize="64" type="data_ptr" regnum="8" dwarf_regnum="8" ehframe_regnum="8" generic="fp" altname="fp"/>
    <reg name="s1" bitsize="64" type="int" regnum="9" dwarf_regnum="9" ehframe_regnum="9"/>
    <reg name="a0" bitsize="64" type="int" regnum="10" dwarf_regnum="10" ehframe_regnum="10" generic="arg1"/>
    <reg name="a1" bitsize="64" type="int" regnum="11" dwarf_regnum="11" ehframe_regnum="11" generic="arg2"/>
    <reg name="a2" bitsize="64" type="int" regnum="12" dwarf_regnum="12" ehframe_regnum="12" generic="arg3"/>
    <reg name="a3" bitsize="64" type="int" regnum="13" dwarf_regnum="13" ehframe_regnum="13" generic="arg4"/>
    <reg name="a4" bitsize="64" type="int" regnum="14" dwarf_regnum="14" ehframe_regnum="14" generic="arg5"/>
    <reg name="a5" bitsize="64" type="int" regnum="15" dwarf_regnum="15" ehframe_regnum="15" generic="arg6"/>
    <reg name="a6" bitsize="64" type="int" regnum="16" dwarf_regnum="16" ehframe_regnum="16" generic="arg7"/>
    <reg name="a7" bitsize="64" type="int" regnum="17" dwarf_regnum="17" ehframe_regnum="17" generic="arg8"/>
    <reg name="s2" bitsize="64" type="int" regnum="18" dwarf_regnum="18" ehframe_regnum="18"/>
    <reg name="s3" bitsize="64" type="int" regnum="19" dwarf_regnum="19" ehframe_regnum="19"/>
    <reg name="s4" bitsize="64" type="int" regnum="20" dwarf_regnum="20" ehframe_regnum="20"/>
    <reg name="s5" bitsize="64" type="int" regnum="21" dwarf_regnum="21" ehframe_regnum="21"/>
    <reg name="s6" bitsize="64" type="int" regnum="22" dwarf_regnum="22" ehframe_regnum="22"/>
    <reg name="s7" bitsize="64" type="int" regnum="23" dwarf_regnum="23" ehframe_regnum="23"/>
    <reg name="s8" bitsize="64" type="int" regnum="24" dwarf_regnum="24" ehframe_regnum="24"/>
    <reg name="s9" bitsize="64" type="int" regnum="25" dwarf_regnum="25" ehframe_regnum="25"/>
    <reg name="s10" bitsize="64" type="int" regnum="26" dwarf_regnum="26" ehframe_regnum="26"/>
    <reg name="s11" bitsize="64" type="int" regnum="27" dwarf_regnum="27" ehframe_regnum="27"/>
    <reg name="t3" bitsize="64" type="int" regnum="28" dwarf_regnum="28" ehframe_regnum="28"/>
    <reg name="t4" bitsize="64" type="int" regnum="29" dwarf_regnum="29" ehframe_regnum="29"/>
    <reg name="t5" bitsize="64" type="int" regnum="30" dwarf_regnum="30" ehframe_regnum="30"/>
    <reg name="t6" bitsize="64" type="int" regnum="31" dwarf_regnum="31" ehframe_regnum="31"/>
    <reg name="pc" bitsize="64" type="code_ptr" regnum="32" dwarf_regnum="32" ehframe_regnum="32" generic="pc"/>
  </feature>

  <feature name="com.formosa.gpu">
    <reg name="infop" bitsize="64" type="int" regnum="33" group="gpu"/>
    <reg name="hartid"  bitsize="64" type="int" regnum="34" group="gpu"/>
    <reg name="amask" bitsize="64" type="int" regnum="35" group="gpu"/>
  </feature>
</target>
)";

constexpr std::string_view MEM_MAP_XML = R"(
<?xml version="1.0"?>
<!DOCTYPE memory-map PUBLIC "+//IDN gnu.org//DTD GDB Memory Map V1.0//EN" "http://sourceware.org/gdb/gdb-memory-map.dtd">
<memory-map>
    <memory type="ram" start="0x0" length="0x{:x}"/>
</memory-map>
)";

#define LOG(fmt_str, ...)                 \
  {                                       \
    if (enable_log) {                     \
      fmt::print(fmt_str, ##__VA_ARGS__); \
    }                                     \
  }

RSPStub::RSPStub(uint64_t mem_size, int port, bool log)
    : debug_lane_(0),
      debug_target_(-1),
      send_stop(false),
      enable_log(log),
      server_fd(-1),
      client_fd(-1),
      mem_size(mem_size),
      state_(SINGLE_STEP) {
  connect(port);
  // Register handlers
  handlers_['?'] = &RSPStub::handle_status;
  handlers_['g'] = &RSPStub::handle_read_regs;
  handlers_['G'] = &RSPStub::handle_write_regs;
  handlers_['p'] = &RSPStub::handle_read_reg;
  handlers_['m'] = &RSPStub::handle_memory;
  handlers_['M'] = &RSPStub::handle_memory;
  handlers_['Z'] = &RSPStub::handle_breakpoint;
  handlers_['z'] = &RSPStub::handle_breakpoint;
  handlers_['q'] = &RSPStub::handle_query;
  handlers_['j'] = &RSPStub::handle_query;
  handlers_['c'] = &RSPStub::handle_continue;
  handlers_['s'] = &RSPStub::handle_step;
  handlers_['H'] = &RSPStub::handle_thread_op;
  handlers_['k'] = &RSPStub::handle_kill;
  handlers_['v'] = &RSPStub::handle_vCont;
}

void RSPStub::connect(int port) {
  server_fd = socket(AF_INET, SOCK_STREAM, 0);
  if (server_fd == -1) {
    throw std::runtime_error("Failed to create RSPStub server socket");
  }

  int opt = 1;
  if (setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
    throw std::runtime_error("Failed to set RSPStub socket for reuse");
  }

  sockaddr_in server_addr = {};
  server_addr.sin_family = AF_INET;
  server_addr.sin_addr.s_addr = INADDR_ANY;
  server_addr.sin_port = htons(port);

  int res =
      bind(server_fd, (struct sockaddr *)&server_addr, sizeof(server_addr));
  if (res == -1) {
    throw std::runtime_error("Failed to bind socket.");
  }

  res = listen(server_fd, 1);
  if (res == -1) {
    throw std::runtime_error("Failed to listen on socket.");
  }

  fmt::print("Waiting for GDB connection on port {}\n", port);
  client_fd = accept(server_fd, nullptr, nullptr);
  if (client_fd == -1) {
    throw std::runtime_error("Failed to accept connections");
  }

  // GDB protocol operates with small packets, and thus we need to disable
  // the sending delay (Nagle's Algorithm). Otherwise gdb commands would have
  // noticeable lag.
  int flag = 1;
  setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY,
             reinterpret_cast<char *>(&flag), sizeof(int));

  fmt::print("GDB client connected\n");
}

RSPStub::~RSPStub() {
  if (client_fd != -1) {
    close(client_fd);
  }
  if (server_fd != -1) {
    close(server_fd);
  }
}

void RSPStub::set_debug_if(IF_DEBUG *if_) { debug_ = if_; }

std::string RSPStub::receive_packet() {
  char buffer[4096];
  std::string packet;
  bool found_start = false;
  LOG("Waiting for packet\n");
  while (true) {
    ssize_t len = recv(client_fd, buffer, sizeof(buffer), 0);
    if (len < 0) {
      throw std::runtime_error("Connection closed or error receiving");
    }
    for (ssize_t i = 0; i < len; i++) {
      char c = buffer[i];
      if (!found_start && c == '$') {
        found_start = true;
        packet.clear();
        continue;
      }

      if (c == '#') {
        LOG(">{}\n", packet);
        send_ack();
        return packet;
      }
      packet += c;
    }
  }
}

void RSPStub::send_ack() {
  int res = send(client_fd, "+", 1, 0);
  if (res == -1) {
    throw std::runtime_error("Failed to send acknowledgment.");
  }
  LOG("<+\n");
}

void RSPStub::send_packet(const std::string &packet) {
  uint8_t checksum = 0;
  for (auto &c : packet) {
    checksum += c;
  }
  std::string resp = fmt::format("${}#{:02x}", packet, checksum & 0xff);
  int res = send(client_fd, resp.c_str(), resp.size(), 0);
  if (res == -1) {
    throw std::runtime_error("Failed to send packet to GDB");
  }
  LOG("<{}\n", resp);
  wait_ack();
}

void RSPStub::wait_ack() {
  char ack;
  size_t len = recv(client_fd, &ack, 1, 0);
  if (len <= 0) {
    throw std::runtime_error("Failed to receive ack");
  }

  if (ack != '+') {
    throw std::runtime_error("Should receive ack '+'");
  }
  LOG(">+\n");
}

std::string RSPStub::ascii_hex_encode(const std::string &str) {
  std::string res;
  for (auto &c : str) {
    res += fmt::format("{:02x}", c);
  }
  return res;
}

std::string RSPStub::ascii_hex_decode(const std::string &str) {
  std::string res;
  for (int i = 0; i < str.size(); i += 2) {
    int num = std::stoi(str.substr(i, 2), nullptr, 16);
    res += static_cast<char>(num);
  }
  return res;
}

#define CMD_NOT_SUPPORTED send_packet("")

PacketResult RSPStub::handle_packet(const std::string &packet) {
  char command = packet[0];
  auto it = handlers_.find(command);

  if (it != handlers_.end()) {
    return (this->*(it->second))(packet);
  }

  CMD_NOT_SUPPORTED;

  return PacketResult::Handled;
}

std::string RSPStub::serialize_regs(const std::array<uint64_t, 32> &reg,
                                    uint64_t pc, uint64_t infop,
                                    uint64_t hartid, bool active) {
  std::string res;
  uint64_t temp;
  for (auto &r : reg) {
    temp = r;
    for (int i = 0; i < 8; i++) {
      res += serialize_byte(temp & 0xff);
      temp >>= 8;
    }
  }

  std::vector<uint64_t> vals = {pc, infop, hartid, active};
  for (auto &v : vals) {
    temp = v;
    for (int i = 0; i < 8; i++) {
      res += serialize_byte(temp & 0xff);
      temp >>= 8;
    }
  }
  return res;
}

std::array<int64_t, 32> RSPStub::deserialize_regs(const std::string &data) {
  std::array<int64_t, 32> res = {0};
  for (int i = 1; i < 32; i++) {
    int64_t temp = 0;
    for (int j = 0; j < 8; j++) {
      temp |= std::stoull(data.substr(i * 16 + j * 2, 2));
      temp <<= 8;
    }
    res[i] = temp;
  }
  return res;
}

std::tuple<uint64_t, size_t> RSPStub::parse_mem_req(const std::string &packet) {
  size_t comma_pos = packet.find(',');
  size_t colon_pos = packet.find(':');
  if (comma_pos == std::string::npos) {
    throw std::invalid_argument("memory packet");
  }

  /*
    colon_pos is used becasue `M` packets has one. For `m` packets colon_pos
    is simply std::string::npos.
  */
  uint64_t addr = std::stoull(packet.substr(1, comma_pos - 1), nullptr, 16);
  size_t size = std::stoull(
      packet.substr(comma_pos + 1, colon_pos - (comma_pos + 1)), nullptr, 16);
  return std::make_tuple(addr, size);
}

std::string RSPStub::serialize_byte(uint8_t val) {
  return fmt::format("{:02x}", val);
}

bool RSPStub::should_break(int tid, uint64_t pc) {
  if (tid != debug_target_) {
    return false;
  }
  if (state_ == SINGLE_STEP || breakpoint_.count(pc)) {
    return true;
  }
  return false;
}

std::string RSPStub::build_stop_packet(int tid) {
  std::string res = fmt::format("T05thread:{:x};", tid);
  /* List all threads */
  res += "threads:";
  for (int i = 0; i < debug_->get_num_threads(); i++) {
    res += fmt::format("{:x}", debug_->get_thread_id(i) + 1);
    if (i < debug_->get_num_threads() - 1) {
      res += ",";
    }
  }
  res += ";";
  /* List all active thread pcs */
  res += "thread-pcs:";
  for (int i = 0; i < debug_->get_num_threads(); i++) {
    res += fmt::format("{:x}", debug_->get_pc(debug_lane_, i));
    if (i < debug_->get_num_threads() - 1) {
      res += ",";
    }
  }
  res += ";";
  return res;
}

void RSPStub::on_break(int tid) {
  state_ = FREE_RUN;
  if (send_stop) {
    /* Send stop reason */
    /* rsp thread id starts from 1 to avoid conflict with 0 */
    tid += 1;
    send_packet(build_stop_packet(tid));
    send_stop = false;
  }

  while (true) {
    auto packet = receive_packet();
    auto res = handle_packet(packet);
    if (res == PacketResult::Resume) {
      return;
    }
  }
}

PacketResult RSPStub::handle_status(const std::string &p) {
  send_packet("T05thread:-1;");
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_read_regs(const std::string &p) {
  std::array<uint64_t, 32> reg = debug_->get_regs(debug_lane_);
  int tid = debug_->get_thread_c();
  uint64_t pc = debug_->get_pc(debug_lane_, tid);
  uint64_t infop = debug_->get_infop(tid);
  uint64_t hartid = debug_->get_hartid(debug_lane_, tid);
  uint64_t active = debug_->get_amask(debug_lane_, tid);
  std::string res = serialize_regs(reg, pc, infop, hartid, active);
  send_packet(res);
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_write_regs(const std::string &p) {
  auto write_val = deserialize_regs(p.substr(1));
  for (int i = 1; i < 32; i++) {
    debug_->write_reg(debug_lane_, i, write_val[i]);
  }
  send_packet("OK");
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_read_reg(const std::string &p) {
  auto idx = std::stoi(p.substr(1), nullptr, 16);
  auto reg = debug_->get_regs(debug_lane_);
  auto pc = debug_->get_pc(debug_lane_, debug_->get_thread_c());

  uint64_t temp;
  if (idx == 32) {
    temp = pc;
  } else {
    temp = reg[idx];
  }

  std::string res;
  for (int i = 0; i < 8; i++) {
    res += serialize_byte(temp & 0xff);
    temp >>= 8;
  }
  send_packet(res);

  return PacketResult::Handled;
}

PacketResult RSPStub::handle_breakpoint(const std::string &p) {
  uint64_t addr = std::stoull(p.substr(3, p.find(',', 3) - 3), nullptr, 16);

  if (p[1] != '1' && p[1] != '0') {
    CMD_NOT_SUPPORTED;
    return PacketResult::Handled;
  }

  if (p[0] == 'Z') {
    breakpoint_.insert(addr);
  } else if (p[0] == 'z') {
    breakpoint_.erase(addr);
  }
  send_packet("OK");
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_memory(const std::string &p) {
  const auto req = parse_mem_req(p);
  if (p[0] == 'm') {
    /* Read memory */
    std::string res;
    try {
      for (size_t i = 0; i < std::get<1>(req); i++) {
        res += serialize_byte(debug_->load_byte(std::get<0>(req) + i));
      }
      send_packet(res);
    } catch (const std::exception &e) {
      send_packet("E08");
    }
  } else if (p[0] == 'M') {
    /* Write memory */
    std::string data_str = p.substr(p.find(':') + 1);
    try {
      for (size_t i = 0; i < std::get<1>(req); i++) {
        uint8_t val = std::stoul(data_str.substr(i * 2, 2), nullptr, 16);
        debug_->store_byte(std::get<0>(req), val);
      }
      send_packet("OK");
    } catch (const std::exception &e) {
      send_packet("E08");
    }
  }

  return PacketResult::Handled;
}

PacketResult RSPStub::handle_thread_op(const std::string &p) {
  /* Set debug thread (warp) */
  std::string thread_str = p.substr(2);
  int thread = std::stol(thread_str, nullptr, 16) - 1;
  send_packet("OK");
  if (p[1] == 'g') {
    debug_->set_thread_g(thread);
  } else if (p[1] == 'c') {
    debug_->set_thread_c(thread);
  }
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_step(const std::string &p) {
  // Will respond "why the machine halts" when next breakpoint occurs
  state_ = SINGLE_STEP;
  send_stop = true;
  return PacketResult::Resume;
}
PacketResult RSPStub::handle_continue(const std::string &p) {
  // Will respond "why the machine halts" when next breakpoint occurs
  state_ = FREE_RUN;
  send_stop = true;
  return PacketResult::Resume;
}

PacketResult RSPStub::handle_kill(const std::string &p) {
  fmt::print("Recevied kill signal from debugger\n");
  exit(-1);
}

PacketResult RSPStub::handle_vCont(const std::string &p) {
  if (p == "vCont?") {
    send_packet("vCont;c;s");
    return PacketResult::Handled;
  }

  /* Skip "vCont;" prefix */
  std::string actions = p.substr(6);

  /* Execute only the first given action */
  char action = actions[0];
  uint64_t tid = 0;

  size_t colon_pos = actions.find(':');
  if (colon_pos != std::string::npos) {
    /* Parse Hex Thread ID */
    /* Note: simplified to stop at end of string or next ';' */
    std::string tid_str = actions.substr(colon_pos + 1);
    size_t next_semi = tid_str.find(';');
    if (next_semi != std::string::npos) {
      tid_str = tid_str.substr(0, next_semi);
    }
    tid = std::stoul(tid_str, nullptr, 16);
  }

  /* GGDB only supports debugging one warp in one run */
  int curr_tid = debug_->get_thread_id(debug_->get_thread_c());
  if (tid - 1 != curr_tid) {
    fmt::print("vCont target thread {} and current debug target {} mismatch\n",
               tid - 1, curr_tid);
  }

  if (action == 's') {
    return handle_step("");
  } else if (action == 'c') {
    return handle_continue("");
  }

  send_packet("");
  return PacketResult::Handled;
}

const std::vector<RSPStub::QueryEntry> RSPStub::query_handlers_ = {
    {"qSupported", &RSPStub::handle_qSupported},
    {"qOffsets", &RSPStub::handle_qOffsets},
    {"qfThreadInfo", &RSPStub::handle_qfThreadInfo},
    {"qsThreadInfo", &RSPStub::handle_qsThreadInfo},
    {"qHostInfo", &RSPStub::handle_qHostInfo},
    {"qProcessInfo", &RSPStub::handle_qProcessInfo},
    {"qRcmd,", &RSPStub::handle_qRcmd},
    {"qXfer:features:read:", &RSPStub::handle_qXfer_features},
    {"qXfer:memory-map:read::", &RSPStub::handle_qXfer_memory_map},
    {"qC", &RSPStub::handle_qC},
    {"qThreadStopInfo", &RSPStub::handle_qThreadStopInfo},
};

PacketResult RSPStub::handle_query(const std::string &p) {
  for (const auto &entry : query_handlers_) {
    if (p.find(entry.prefix) == 0) {
      return (this->*entry.handler)(p.substr(entry.prefix.size()));
    }
  }

  CMD_NOT_SUPPORTED;
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qSupported(const std::string &params) {
  send_packet(
      "PacketSize=4096;hwbreak+;qThreadExtraInfo+;qXfer:features:read+;"
      "qXfer:memory-map:read+;qThreadStopInfo+;vContSupported+");
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qOffsets(const std::string &params) {
  send_packet("Text=0;Data=0;Bss=0");
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qfThreadInfo(const std::string &params) {
  std::string ids = "m";
  int count = debug_->get_num_threads();
  int start = debug_->get_thread_c();
  for (int i = 0; i < count; i++) {
    ids += fmt::format("{:x}", debug_->get_thread_id(start % count) + 1);
    if (i + 1 != count) {
      ids += ",";
    }
    start++;
  }
  send_packet(ids);
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qsThreadInfo(const std::string &params) {
  send_packet("l");
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qHostInfo(const std::string &params) {
  send_packet(fmt::format("triple:{};ptrsize:8;endian:little;",
                          ascii_hex_encode("riscv64-unknown-unknown-elf")));
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qProcessInfo(const std::string &params) {
  std::string triple_hex = ascii_hex_encode("riscv64-unknown-unknown-elf");
  send_packet(fmt::format(
      "pid:1;parent-pid:1;triple:{};ptrsize:8;endian:little;", triple_hex));
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qRcmd(const std::string &params) {
  std::string cmd = ascii_hex_decode(params);
  for (const auto &entry : custom_cmd_handlers_) {
    if (cmd.find(entry.prefix) == 0) {
      send_packet((this->*entry.handler)(cmd.substr(entry.prefix.size())));
      return PacketResult::Handled;
    }
  }
  send_packet("Invalid command");
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qC(const std::string &params) {
  send_packet(
      fmt::format("QC{:x}", debug_->get_thread_id(debug_->get_thread_c())));
  return PacketResult::Handled;
}

PacketResult RSPStub::perform_xfer_read(const std::string &full_data,
                                        const std::string &args) {
  size_t comma = args.find(',');

  uint64_t offset = std::stoull(args.substr(0, comma));
  uint64_t length = std::stoull(args.substr(comma + 1));

  if (offset >= full_data.length()) {
    send_packet("l");
    return PacketResult::Handled;
  }

  size_t chunk_len = std::min(length, full_data.length() - offset);
  std::string chunk = full_data.substr(offset, chunk_len);

  std::string prefix =
      (offset + chunk.length() < full_data.length()) ? "m" : "l";
  send_packet(prefix + chunk);
  return PacketResult::Handled;
}

PacketResult RSPStub::handle_qXfer_features(const std::string &params) {
  /* params: "target.xml:<offset>,<length>" */
  size_t colon = params.find(':');

  std::string annex = params.substr(0, colon);
  std::string range = params.substr(colon + 1);

  if (annex != "target.xml") {
    send_packet("");
    return PacketResult::Handled;
  }

  return perform_xfer_read(TARGET_XML, range);
}

PacketResult RSPStub::handle_qXfer_memory_map(const std::string &params) {
  std::string map = fmt::format(MEM_MAP_XML, mem_size);
  return perform_xfer_read(map, params);
}

PacketResult RSPStub::handle_qThreadStopInfo(const std::string &params) {
  auto tid = std::stol(params, nullptr, 16) - 1;
  if (tid != debug_->get_thread_id(debug_->get_thread_c())) {
    send_packet(fmt::format("T00thread:{};", params));
  } else {
    send_packet(fmt::format("T05thread:{};", params));
  }
  return PacketResult::Handled;
}

static std::string reg_to_hex(uint64_t value) {
  std::stringstream ss;
  uint8_t *bytes = reinterpret_cast<uint8_t *>(&value);
  for (int i = 0; i < 8; ++i) {
    ss << fmt::format("{:02x}", bytes[i]);
  }
  return ss.str();
}

PacketResult RSPStub::handle_jThreadsInfo(const std::string &params) {
  int saved_debug_g = debug_->get_thread_g();
  std::stringstream json;
  json << "[";

  bool first_thread = true;
  for (int i = 0; i < debug_->get_num_threads(); i++) {
    if (!first_thread) json << ",";
    first_thread = false;

    uint64_t tid = debug_->get_thread_id(i);
    uint64_t active_tid = debug_->get_thread_id(debug_->get_thread_c());
    int signal = (tid == active_tid) ? 5 : 0;

    json << "{";
    json << "\"tid\":" << tid + 1 << ",";
    json << "\"signal\":" << signal << ",";

    if (tid == active_tid) {
      json << "\"reason\":\"trace\",";
    }

    json << "\"registers\":{";

    /* gpr */
    debug_->set_thread_g(tid);
    auto regs = debug_->get_regs(debug_lane_);
    for (int i = 0; i < 32; ++i) {
      if (i > 0) json << ",";
      json << "\"" << i << "\":\"" << reg_to_hex(regs[i]) << "\"";
    }

    /* pc */
    json << ",\"32\":\"" << reg_to_hex(debug_->get_pc(debug_lane_, i)) << "\"";
    /* end regs */
    json << "}";
    /* end all */
    json << "}";
  }
  debug_->set_thread_g(saved_debug_g);

  json << "]";
  send_packet(ascii_hex_encode(json.str()));
  return PacketResult::Handled;
}

static std::vector<std::string> split_string(const std::string &input) {
  std::istringstream iss(input);
  std::vector<std::string> args;
  std::string token;

  /* operator>> skips whitespace automatically */
  while (iss >> token) {
    args.push_back(token);
  }

  return args;
}

const std::vector<RSPStub::CustomCMDEntry> RSPStub::custom_cmd_handlers_ = {
    {"ggdb::lane", &RSPStub::handle_cmd_lane},
    {"ggdb::set_debug_warp", &RSPStub::handle_set_debug_warp},
    {"ggdb::get_lane_reg_bytes", &RSPStub::handle_get_lane_reg_bytes},
};

std::string RSPStub::handle_cmd_lane(const std::string &params) {
  auto params_arr = split_string(params);
  if (params.size() < 1) {
    return "lane requires one lane id";
  }
  try {
    int lid = std::stoi(params_arr[0]);
    if (lid < 0 || lid >= 4) {
      throw std::invalid_argument("Lane id out of bound");
    }
    debug_lane_ = lid;
    return fmt::format("Set to lane {}", lid);
  } catch (...) {
    return fmt::format("Invalid lane id {}", params_arr[0]);
  }
}

std::string RSPStub::handle_set_debug_warp(const std::string &params) {
  auto params_arr = split_string(params);
  if (params.size() < 1) {
    return "set_debug_warp requires one wid";
  }
  try {
    int wid = std::stoi(params_arr[0]);
    this->debug_target_ = wid;
    if (wid < 0) {
      throw;
    }
    return fmt::format("Set debug warp to {}", wid);
  } catch (...) {
    return fmt::format("Invalid warp id {}", params_arr[0]);
  }
}

/* reg values gpr[32] + pc are returned as serialized string, see `g` packets */
std::string RSPStub::handle_get_lane_reg_bytes(const std::string &params) {
  auto params_arr = split_string(params);
  if (params.size() < 1) {
    return "set_debug_warp requires one wid";
  }
  try {
    int lid = std::stoi(params_arr[0]);
    if (lid < 0 || lid > 4) {
      throw;
    }
    std::array<uint64_t, 32> reg = debug_->get_regs(lid);
    int tid = debug_->get_thread_c();
    uint64_t pc = debug_->get_pc(lid, tid);
    uint64_t infop = debug_->get_infop(tid);
    uint64_t hartid = debug_->get_hartid(lid, tid);
    uint64_t active = debug_->get_amask(lid, tid);
    std::string res = serialize_regs(reg, pc, infop, hartid, active);
    return res;
  } catch (...) {
    return fmt::format("Invalid lane id {}", params_arr[0]);
  }
}
