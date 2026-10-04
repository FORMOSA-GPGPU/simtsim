import lldb
import shlex
import struct


def connect(debugger, command, result, internal_dict):
    """
    Connect to uscsim target with port
    Usage: ggdb-conect <port>
    """
    args = shlex.split(command)
    if len(args) != 1:
        result.SetError("Usage: ggdb-connect <port>")
        return

    port = args[0]
    cmd = f"gdb-remote {port}"
    cmd_res = lldb.SBCommandReturnObject()
    debugger.GetCommandInterpreter().HandleCommand(cmd, cmd_res)

    if cmd_res.Succeeded():
        result.AppendMessage(
            f"""Connected to target {port}
    Next step:
    1. Set target warp with `ggdb-warp <warp id>`
    2. Set breakpoint
    3. Start execution with `s` or `c`
"""
        )
    else:
        result.SetError(f"Failed: {cmd_res.GetError()}")


def set_warp(debugger, command, result, internal_dict):
    """
    Set target debug warp
    Usage: ggdb-warp <warp id>
    """
    args = shlex.split(command)
    if len(args) != 1:
        result.SetError("Usage: ggdb-warp <warp id>")
        return

    wid = args[0]
    cmd = f"process plugin packet monitor ggdb::set_debug_warp {wid}"
    cmd_res = lldb.SBCommandReturnObject()
    debugger.GetCommandInterpreter().HandleCommand(cmd, cmd_res)

    if cmd_res.Succeeded():
        result.AppendMessage(f"Switched to target Warp {wid}")
    else:
        result.SetError(f"Failed: {cmd_res.GetError()}")


CURR_LANE = 0


def set_lane(debugger, command, result, internal_dict):
    """
    Set target debug lane
    Usage: ggdb-lane <lane id>
    """
    global CURR_LANE
    args = shlex.split(command)
    if len(args) != 1:
        result.SetError("Usage: ggdb-lane <lane id>")
        return

    lid = args[0]
    cmd = f"process plugin packet monitor ggdb::lane {lid}"
    cmd_res = lldb.SBCommandReturnObject()
    debugger.GetCommandInterpreter().HandleCommand(cmd, cmd_res)

    if cmd_res.Succeeded():
        result.AppendMessage(f"Switched to target lane {lid}")
        CURR_LANE = int(lid)
    else:
        result.SetError(f"Failed: {cmd_res.GetError()}")


def fetch_lane_regs_hex(debugger, lane_id):
    cmd = f"process plugin packet monitor ggdb::get_lane_reg_bytes {lane_id}"

    res = lldb.SBCommandReturnObject()
    debugger.GetCommandInterpreter().HandleCommand(cmd, res)

    if res.Succeeded():
        # The response contains the sent packet and the response, filter out the junks
        output = res.GetOutput().strip()
        raw_hex = output.split("response:")[1].strip()
        return raw_hex
    else:
        return None


REG_COUNT = 33
REG_SIZE = 8
REG_NAMES = [
    "zero",
    "ra",
    "sp",
    "gp",
    "tp",
    "t0",
    "t1",
    "t2",
    "s0",
    "s1",
    "a0",
    "a1",
    "a2",
    "a3",
    "a4",
    "a5",
    "a6",
    "a7",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "s7",
    "s8",
    "s9",
    "s10",
    "s11",
    "t3",
    "t4",
    "t5",
    "t6",
    "pc",
    "infop",
    "hartid",
    "active",
]


def parse_riscv_hex(hex_str):
    regs = {}

    expected_len = REG_COUNT * REG_SIZE * 2
    if len(hex_str) < expected_len:
        return None

    for i, name in enumerate(REG_NAMES):
        # Iterate 8 bytes (16 hex chars) at a time
        start = i * REG_SIZE * 2
        end = start + (REG_SIZE * 2)
        chunk = hex_str[start:end]

        try:
            # <Q = Little Endian Unsigned Long Long
            raw_bytes = bytes.fromhex(chunk)
            val = struct.unpack("<Q", raw_bytes)[0]
            regs[name] = val
        except:
            regs[name] = 0

    return regs


def print_regs(debugger, command, result, internal_dict):
    """
    Custom command: ggdb-reg
    Fetches and displays registers for all 4 lanes.
    """
    args = shlex.split(command)
    if len(args) > 1:
        result.SetError("Usage: ggdb-reg [<reg_name>]")
        return

    if len(args) == 1:
        target_reg = args[0]
        if args[0].isdigit():
            reg_num = int(args[0])
            if reg_num >= len(REG_NAMES):
                result.SetError("reg num out of bound")
                return
            target_reg = REG_NAMES[reg_num]
        if target_reg not in REG_NAMES:
            result.SetError(f"No reg named {target_reg}")
            return
    else:
        target_reg = "x"

    lanes_data = []
    for lane_id in range(4):
        hex_data = fetch_lane_regs_hex(debugger, lane_id)
        if hex_data:
            regs = parse_riscv_hex(hex_data)
            lanes_data.append(regs)
        else:
            lanes_data.append(None)

    global CURR_LANE
    GREEN = "\033[92m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    RESET = "\033[0m"
    RESET_COLOR = "\033[39m"
    header_parts = [f"{'Reg':<6}"]
    for i in range(4):
        title = f"Lane {i}"
        padded_title = f"{title:<18}"
        if i == CURR_LANE:
            header_parts.append(f"{GREEN}{BOLD}{padded_title}{RESET}")
        else:
            header_parts.append(padded_title)
    header_str = " | ".join(header_parts)
    row_len = len(
        f"{'Reg':<6} | {'Lane 0':<18} | {'Lane 1':<18} | {'Lane 2':<18} | {'Lane 3':<18}"
    )
    result.AppendMessage(header_str)
    result.AppendMessage("-" * row_len)

    for reg_name in REG_NAMES:
        row = ""
        if target_reg == reg_name:
            row += f"{UNDERLINE}"
        row += f"{reg_name:<6}"
        for i in range(4):
            data = lanes_data[i]
            val_str = "N/A"
            if data and reg_name in data:
                val = data[reg_name]
                val_str = f"0x{val:x}"
            padded_val = f"{val_str:<18}"
            if i == CURR_LANE:
                row += f" | {GREEN}{padded_val}{RESET_COLOR}"
            else:
                row += f" | {padded_val}"
        row += f"{RESET}"
        result.AppendMessage(row)


def __lldb_init_module(debugger, internal_dict):
    debugger.HandleCommand("command script add -f ggdb_command.connect ggdb-connect")
    debugger.HandleCommand("command script add -f ggdb_command.set_warp ggdb-warp")
    debugger.HandleCommand("command script add -f ggdb_command.set_lane ggdb-lane")
    debugger.HandleCommand("command script add -f ggdb_command.print_regs ggdb-reg")
    print(
        """ggdb commands installed:
    * ggdb-connect
    * ggdb-warp
    * ggdb-lane
    * ggdb-reg
"""
    )
