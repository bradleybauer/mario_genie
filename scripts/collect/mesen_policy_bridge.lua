-- mesen_policy_bridge.lua
-- Template Lua bridge driven by scripts/collect/fork_savestates.py over localhost TCP.
-- Works identically in headless (--testRunner) and live GUI (--watch) modes.

local PORT = __BRIDGE_PORT__
local SHOW_HUD = __SHOW_HUD__

local socket = require("socket.core")
local sock = assert(socket.tcp())
sock:settimeout(30)
assert(sock:connect("127.0.0.1", PORT))
sock:setoption("tcp-nodelay", true)
assert(sock:send("HELLO\n"))

local MEM_RAM = emu.memType.nesInternalRam
local MEM_PPU = emu.memType.nesPpuMemory

local active = false
local loading_pending = false
local exec_cb_ref = nil
local recording = false
local pending_out_base = nil
local warmup_remaining = 0
local frames_done = 0
local target_frames = 0
local cur_action = 0
local hud_line1 = ""
local hud_line2 = ""
local quitting = false

local function read_ram_2048()
  local parts = {}
  local idx = 1
  for addr = 0, 2044, 4 do
    local v = emu.read32(addr, MEM_RAM)
    if v < 0 then v = v + 4294967296 end
    local b0 = v % 256
    local r1 = math.floor(v / 256)
    local b1 = r1 % 256
    local r2 = math.floor(r1 / 256)
    local b2 = r2 % 256
    local b3 = math.floor(r2 / 256) % 256
    parts[idx] = string.char(b0, b1, b2, b3)
    idx = idx + 1
  end
  return table.concat(parts)
end

local function apply_mem_patches(patch_str)
  if not patch_str or patch_str == "" or patch_str == "NONE" then
    return
  end
  for entry in string.gmatch(patch_str, "[^,]+") do
    -- Supports "P:<addr>:<val>" (nesPpuMemory) or "<addr>:<val>" / "R:<addr>:<val>" (nesInternalRam)
    local space, a_s, v_s = string.match(entry, "^([RP]):([^:]+):([^:]+)$")
    if not space then
      space = "R"
      a_s, v_s = string.match(entry, "^([^:]+):([^:]+)$")
    end
    if a_s and v_s then
      local addr = tonumber(a_s)
      local val = tonumber(v_s)
      if addr and val then
        if space == "P" then
          -- Only overwrite active HUD tiles (skip 0x24 blank spaces on title/intermission screens)
          if emu.read(addr, MEM_PPU) ~= 0x24 then
            emu.write(addr, val, MEM_PPU)
          end
        else
          emu.write(addr, val, MEM_RAM)
        end
      end
    end
  end
end

local function split_tabs(line)
  local fields = {}
  local start_i = 1
  while true do
    local tab_i = string.find(line, "\t", start_i, true)
    if not tab_i then
      fields[#fields + 1] = string.sub(line, start_i)
      break
    end
    fields[#fields + 1] = string.sub(line, start_i, tab_i - 1)
    start_i = tab_i + 1
  end
  return fields
end

local function action_byte_to_table(b)
  local function bit_set(mask)
    return (math.floor(b / mask) % 2) == 1
  end
  return {
    up = bit_set(1),
    down = bit_set(2),
    left = bit_set(4),
    right = bit_set(8),
    start = bit_set(16),
    select = bit_set(32),
    b = bit_set(64),
    a = bit_set(128),
  }
end

local function finish_and_exit()
  if quitting then return end
  quitting = true
  if exec_cb_ref then
    pcall(function() emu.removeMemoryCallback(exec_cb_ref, emu.callbackType.exec, 0x0000, 0xFFFF) end)
    exec_cb_ref = nil
  end
  if recording then
    emu.stopDataRecording()
    recording = false
  end
  pcall(function() sock:close() end)
  emu.stop(0)
end

local function fetch_next_job()
  local line, err = sock:receive("*l")
  if not line then
    finish_and_exit()
    return false
  end
  local fields = split_tabs(line)
  local cmd = fields[1]
  if cmd == "QUIT" then
    finish_and_exit()
    return false
  end
  if cmd ~= "JOB" then
    emu.log("Unexpected bridge command: " .. tostring(cmd))
    finish_and_exit()
    return false
  end

  local mss_path = fields[2]
  local out_base = fields[3]
  local num_frames = tonumber(fields[4]) or 1000
  local patch_str = fields[5] or "NONE"
  local warmup_n = tonumber(fields[6]) or 0
  hud_line1 = fields[7] or ""

  local fh = io.open(mss_path, "rb")
  if not fh then
    emu.log("Failed to open savestate: " .. tostring(mss_path))
    assert(sock:send("ERR\topen_failed\n"))
    return false
  end
  local state_bytes = fh:read("*a")
  fh:close()

  -- Mesen requires emu.loadSavestate inside a main-CPU exec callback; register a
  -- one-shot callback that immediately unregisters itself for zero runtime overhead.
  loading_pending = true
  exec_cb_ref = emu.addMemoryCallback(function()
    if exec_cb_ref then
      emu.removeMemoryCallback(exec_cb_ref, emu.callbackType.exec, 0x0000, 0xFFFF)
      exec_cb_ref = nil
    end
    loading_pending = false
    local ok = emu.loadSavestate(state_bytes)
    if not ok then
      emu.log("emu.loadSavestate failed for: " .. tostring(mss_path))
      pcall(function() sock:send("ERR\tload_failed\n") end)
      return
    end

    apply_mem_patches(patch_str)

    local want_record = (out_base and out_base ~= "" and out_base ~= "NONE")
    warmup_remaining = math.max(0, warmup_n)
    if want_record and warmup_remaining == 0 then
      emu.startDataRecording(out_base, 0)
      recording = true
      pending_out_base = nil
    elseif want_record then
      recording = false
      pending_out_base = out_base
    else
      recording = false
      pending_out_base = nil
    end

    frames_done = 0
    target_frames = num_frames
    cur_action = 0
    hud_line2 = ""
    active = true
  end, emu.callbackType.exec, 0x0000, 0xFFFF)
  return false
end

emu.addEventCallback(function()
  if quitting or loading_pending then return end

  if active and warmup_remaining == 0 and frames_done >= target_frames then
    if recording then
      emu.stopDataRecording()
      recording = false
    end
    active = false
    pending_out_base = nil
    local sent_ok = sock:send("DONE\n")
    if not sent_ok then
      finish_and_exit()
      return
    end
  end

  if not active then
    fetch_next_job()
    return
  end

  -- Start recording right after unrecorded warmup completes so PPU HUD & timers are 100% synced.
  if warmup_remaining == 0 and pending_out_base then
    emu.startDataRecording(pending_out_base, 0)
    recording = true
    pending_out_base = nil
  end

  -- Send current 2KB NES RAM and receive next action byte from Python BC policy
  local ram_bytes = read_ram_2048()
  local ok_s = sock:send("RAM\n" .. ram_bytes)
  if not ok_s then
    finish_and_exit()
    return
  end

  local reply, err = sock:receive("*l")
  if not reply then
    finish_and_exit()
    return
  end
  local rfields = split_tabs(reply)
  cur_action = tonumber(rfields[1]) or 0
  hud_line2 = rfields[2] or ""
  if warmup_remaining > 0 then
    warmup_remaining = warmup_remaining - 1
  else
    frames_done = frames_done + 1
  end

  if SHOW_HUD then
    emu.drawRectangle(2, 2, 252, 22, 0xB0000000, true, 1)
    local prog_str = (warmup_remaining > 0)
      and string.format("[WARM -%d] %s", warmup_remaining, hud_line1)
      or string.format("[%d/%d] %s", frames_done, target_frames, hud_line1)
    emu.drawString(5, 4, prog_str, 0x00FFFF00, 0xFF000000)
    emu.drawString(5, 13, hud_line2, 0x00FFFFFF, 0xFF000000)
  end
end, emu.eventType.startFrame)

emu.addEventCallback(function()
  if active and not quitting then
    emu.setInput(action_byte_to_table(cur_action), 0)
  end
end, emu.eventType.inputPolled)
