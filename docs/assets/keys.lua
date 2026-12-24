-- Keys as keycaps: `Ctrl+P`{.key} is drawn as the keys Ctrl and P, joined by a plus, and
-- `s`{.key} as s (not S: Sweet's keys are case-sensitive). They're Great Docs' keycaps, as its
-- `keys` shortcode draws them, in a `<code>` so the page's Markdown copy still has `Ctrl+P`.
-- A `+` with nothing before it is the plus key itself: `+`{.key}, `Ctrl++`{.key}.

local TITLES = { ["←"] = "Left", ["↑"] = "Up", ["→"] = "Right", ["↓"] = "Down" }

local function escape(text)
    return (text:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;"))
end

local function keycap(key)
    local class = key:match("^F%d%d?$") and "gd-keys gd-keys-fn" or "gd-keys"
    local title = TITLES[key] and (' title="' .. TITLES[key] .. '"') or ""
    return '<kbd class="' .. class .. '"' .. title .. ">" .. escape(key) .. "</kbd>"
end

--- The keys of a combination: "Ctrl+Shift+P" is Ctrl, Shift, P; "Ctrl++" is Ctrl, +.
local function split(combination)
    local keys, rest = {}, combination
    while rest ~= "" do
        local key, after = rest:match("^(.-)%+(.*)$")
        if key == nil then
            key, after = rest, ""
        elseif key == "" then
            key, after = "+", after
        end
        table.insert(keys, key)
        rest = after
    end
    return keys
end

function Code(code)
    if not code.classes:includes("key") or not FORMAT:match("html") then
        return nil
    end
    local caps = {}
    for _, key in ipairs(split(code.text)) do
        table.insert(caps, keycap(key))
    end
    local joined = table.concat(caps, '<span class="gd-keys-sep">+</span>')
    return pandoc.RawInline("html", '<code class="sw-key">' .. joined .. "</code>")
end
