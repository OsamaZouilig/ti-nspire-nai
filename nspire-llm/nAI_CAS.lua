-- nAI v2.3 Native TI-OS CAS Launcher (Ndless luaext bootstrapper)
-- Runs 100% of LLM inference, SMLABB matmul_q4, and RGB565 UI in pure ARM C
-- while passing a live apilevel 2.4 math.evalStr callback to C.
platform.apilevel = '2.4'

local loaded_ok, load_err = pcall(function()
    if nspire_llm == nil then
        nrequire("nspire_llm")
    end
end)

local status_msg = "Launching nAI v2.3 (TI-OS Lua CAS)..."
local probe_info = "unprobed"
local ran_once = false

local function cas_eval_fn(expr)
    if math == nil or math.evalStr == nil then
        return nil, "no math.evalStr"
    end
    local res, err = math.evalStr(expr)
    if res ~= nil then
        return tostring(res), nil
    end
    return nil, tostring(err)
end

local function probe_ti_cas()
    if math == nil or math.evalStr == nil then
        return "ERR:no-evalStr"
    end
    local ok1, res1, err1 = pcall(math.evalStr, "\226\136\171(x^2,x)")
    if ok1 and res1 ~= nil and tostring(res1) ~= "" then
        return "OK:" .. tostring(res1)
    end
    local ok2, res2, err2 = pcall(math.evalStr, "integral(x^2,x)")
    if ok2 and res2 ~= nil and tostring(res2) ~= "" then
        return "OK:" .. tostring(res2)
    end
    local e = ok1 and err1 or res1
    if ok2 and err2 ~= nil then
        e = err2
    end
    return "ERR:" .. tostring(e or "nil")
end

local function launch_c_app()
    if not loaded_ok or nspire_llm == nil or nspire_llm.run == nil then
        status_msg = "Missing nspire_llm.luax.tns in /documents/"
        platform.window:invalidate()
        return
    end
    probe_info = probe_ti_cas()
    ran_once = true
    local ok, err = pcall(nspire_llm.run, cas_eval_fn, probe_info)
    if not ok then
        status_msg = "Runtime error: " .. tostring(err)
    else
        status_msg = "nAI v2.3 exited. Press Enter to relaunch."
    end
    platform.window:invalidate()
end

function on.construction()
    if loaded_ok and nspire_llm ~= nil then
        timer.start(0.1)
    else
        status_msg = "Load failed: " .. tostring(load_err)
    end
end

function on.timer()
    timer.stop()
    if not ran_once then
        launch_c_app()
    end
end

function on.enterKey()
    launch_c_app()
end

function on.paint(gc)
    local w = platform.window:width()
    local h = platform.window:height()
    -- Graphite + Instrument Teal fallback card (matches nAI v2.3 UI)
    gc:setColorRGB(16, 20, 22)
    gc:fillRect(0, 0, w, h)
    gc:setColorRGB(8, 12, 16)
    gc:fillRect(0, 0, w, 24)
    gc:setColorRGB(42, 214, 184)
    gc:setFont("sansserif", "b", 10)
    gc:drawString("nAI v2.3  CAS Launcher", 10, 4, "top")

    gc:setColorRGB(238, 242, 245)
    gc:setFont("sansserif", "r", 9)
    gc:drawString(status_msg, 12, 46, "top")

    gc:setColorRGB(42, 214, 184)
    gc:drawString("CAS probe: " .. tostring(probe_info), 12, 66, "top")

    gc:setColorRGB(164, 169, 174)
    gc:drawString("Keep nspire_llm.luax.tns in the same", 12, 92, "top")
    gc:drawString("folder (or under /documents/nspire-llm/).", 12, 108, "top")
    gc:drawString("Enter: relaunch   |   Esc/Doc: close", 12, 140, "top")
end
