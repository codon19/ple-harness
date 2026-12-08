#!/usr/bin/env python3
"""PLE agent harness: planner -> worker -> verifier, with an evidence ledger.

Design:
- Planner explores the task container and writes a structured plan:
  deliverables (path/format), constraints, evidence sources, verification steps.
- Worker executes with bash/file/MCP tools. It must create deliverable
  skeletons early (deliverable-first) so a crash still leaves graded files.
- Verifier runs in a fresh conversation (task + plan + worker summary only),
  inspects the deliverables, and returns PASS or a numbered issue list.
  Issues go back to the worker for up to two fix rounds.
- Every model call reports usage; time budgets are enforced per stage.

Model access is OpenAI Chat Completions compatible. Environment:
  MODEL_BASE_URL / OPENAI_BASE_URL, MODEL_API_KEY / OPENAI_API_KEY,
  MODEL_NAME. Optional: MAX_OUTPUT_TOKENS, REASONING_EFFORT,
  COMPACT_AT_TOKENS, HARNESS_MODE (full|worker-only).
"""

import asyncio
import base64
import json
import os
import time

import httpx
import websockets

MODEL = os.environ.get("MODEL_NAME", "")
BASE_URL = (os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
API_KEY = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "high")
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "400000"))
MODE = os.environ.get("HARNESS_MODE", "full")

PLAN_SHARE = 0.10        # planner wraps up after 10% of task time
CHECK_SHARE = 0.25       # worker wraps up when 25% remains
VERIFY_SHARE = 0.125     # verifier wraps up when 12.5% remains
WRAP_UP_SEC = 240
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2
TOOL_OUTPUT_CAP = 30000  # chars kept per tool result


class Cancelled(Exception):
    pass


class Session:
    """One task connection: send requests, await matching results."""

    def __init__(self, ws, task):
        self.ws = ws
        self.instruction = task.get("instruction", "")
        self.workdir = task.get("workdir", "/app")
        self.limits = task.get("limits") or {}
        self.mcp_servers = task.get("mcp_servers") or []
        self.deadline = None
        timeout = self.limits.get("agent_timeout_sec")
        if timeout:
            self.deadline = time.monotonic() + float(timeout)
        self._n = 0
        self._pending = {}
        self._reader = asyncio.create_task(self._read_loop())
        self.final_message = "Work in progress; deliverables may be partial."

    async def _read_loop(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") == "cancel":
                    for fut in self._pending.values():
                        if not fut.done():
                            fut.set_exception(Cancelled())
                    self._pending.clear()
                elif msg.get("type") == "result":
                    fut = self._pending.pop(msg.get("id"), None)
                    if fut and not fut.done():
                        fut.set_result(msg)
        except Exception:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(Cancelled())
            self._pending.clear()

    def time_left(self):
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    async def request(self, payload):
        self._n += 1
        rid = str(self._n)
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self.ws.send(json.dumps({**payload, "id": rid}))
        return await fut

    async def send_oneway(self, payload):
        try:
            await self.ws.send(json.dumps(payload))
        except Exception:
            pass

    async def log(self, text):
        await self.send_oneway({"type": "log", "text": str(text)[:2000]})

    async def usage(self, usage):
        if not usage:
            return
        await self.send_oneway({
            "type": "usage",
            "model": MODEL or None,
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "cache_read_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        })

    async def exec(self, command, timeout_sec=300):
        left = self.time_left()
        if left is not None:
            timeout_sec = max(1, min(timeout_sec, int(left) - 5))
        r = await self.request({"type": "exec", "command": command, "timeout_sec": timeout_sec})
        return r

    async def read_file(self, path):
        r = await self.request({"type": "read_file", "path": path})
        if not r.get("ok"):
            return None, r.get("error", "read failed")
        return base64.b64decode(r.get("content_b64") or ""), None

    async def write_file(self, path, data: bytes):
        chunk = 8 * 1024 * 1024
        first = True
        for i in range(0, max(len(data), 1), chunk):
            part = data[i:i + chunk]
            r = await self.request({
                "type": "write_file", "path": path,
                "content_b64": base64.b64encode(part).decode(),
                "append": not first,
            })
            first = False
            if not r.get("ok"):
                return r.get("error", "write failed")
        return None

    async def http(self, url, method="POST", headers=None, body=b""):
        r = await self.request({
            "type": "http", "url": url, "method": method,
            "headers": headers or {},
            "body_b64": base64.b64encode(body).decode(),
            "timeout_sec": 300,
        })
        return r


class MCPClient:
    """Minimal Streamable-HTTP MCP client over the session http request."""

    def __init__(self, session, server):
        self.session = session
        self.name = server.get("name", "mcp")
        self.url = server.get("url", "")
        self.headers = {"Accept": "application/json, text/event-stream",
                        "Content-Type": "application/json"}
        self.tools = []
        self._id = 0

    async def _rpc(self, method, params=None, notify=False):
        self._id += 1
        payload = {"jsonrpc": "2.0", "method": method}
        if not notify:
            payload["id"] = self._id
        if params is not None:
            payload["params"] = params
        r = await self.session.http(self.url, headers=dict(self.headers),
                                    body=json.dumps(payload).encode())
        if not r.get("ok"):
            raise RuntimeError(r.get("error", "mcp http failed"))
        for k, v in (r.get("headers") or {}).items():
            if k.lower() == "mcp-session-id":
                self.headers["Mcp-Session-Id"] = v
        raw = base64.b64decode(r.get("body_b64") or b"").decode("utf-8", "replace")
        if notify or not raw.strip():
            return None
        # Body is JSON or SSE (data: lines).
        texts = [raw] if raw.lstrip().startswith("{") else [
            line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
        for text in reversed(texts):
            try:
                msg = json.loads(text)
            except Exception:
                continue
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError(str(msg["error"])[:500])
                return msg.get("result")
        return None

    async def connect(self):
        result = await self._rpc("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "ple-harness", "version": "0.1"},
        })
        version = (result or {}).get("protocolVersion")
        if version:
            self.headers["MCP-Protocol-Version"] = version
        await self._rpc("notifications/initialized", notify=True)
        listed = await self._rpc("tools/list", {})
        self.tools = (listed or {}).get("tools") or []
        return self.tools

    async def call(self, name, arguments):
        result = await self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        parts = []
        for item in (result or {}).get("content") or []:
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(f"[{item.get('type')} content omitted]")
        if (result or {}).get("structuredContent") is not None:
            parts.append(json.dumps(result["structuredContent"])[:TOOL_OUTPUT_CAP])
        return "\n".join(parts) or json.dumps(result)[:TOOL_OUTPUT_CAP]


def truncate(text, cap=TOOL_OUTPUT_CAP):
    if len(text) <= cap:
        return text
    head, tail = cap * 2 // 3, cap // 3
    return text[:head] + f"\n... [truncated {len(text) - cap} chars] ...\n" + text[-tail:]


CORE_TOOLS = [
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a bash command in the task container. Each call is a fresh subshell; files persist, cd/env do not.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer", "description": "Default 300, max 600."}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file from the task container (up to 10 MB).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write a text file in the task container, creating parent directories.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace an exact string in a file (must occur exactly once).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["path", "old", "new"]}}},
]

MCP_META_TOOLS = [
    {"type": "function", "function": {
        "name": "mcp_find",
        "description": "Search task MCP tools by keyword. Returns tool names and schemas.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "mcp_call",
        "description": "Call a task MCP tool by its full name (server/tool) with JSON arguments.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}, "arguments": {"type": "object"}},
            "required": ["name"]}}},
]


class Agent:
    def __init__(self, session, mcp_clients):
        self.s = session
        self.mcp = mcp_clients  # list[MCPClient]
        self.mcp_index = {}     # "server/tool" -> (client, tool)
        for client in mcp_clients:
            for tool in client.tools:
                self.mcp_index[f"{client.name}/{tool.get('name')}"] = (client, tool)
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(1800.0, connect=30.0))

    def toolset(self, names):
        tools = [t for t in CORE_TOOLS if t["function"]["name"] in names]
        if self.mcp_index and "mcp" in names:
            schema_chars = sum(len(json.dumps(t.get("inputSchema") or {}))
                               for _, t in self.mcp_index.values())
            if len(self.mcp_index) <= 64 and schema_chars < 40000:
                for full, (_, tool) in self.mcp_index.items():
                    tools.append({"type": "function", "function": {
                        "name": full.replace("/", "__"),
                        "description": (tool.get("description") or "")[:1000],
                        "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}}}})
            else:
                tools.extend(MCP_META_TOOLS)
        return tools

    async def run_tool(self, name, args):
        s = self.s
        try:
            if name == "bash":
                r = await s.exec(args.get("command", ""), int(args.get("timeout_sec") or 300))
                out = r.get("output") or ""
                return truncate(f"exit_code={r.get('exit_code')} timed_out={r.get('timed_out')}\n{out}")
            if name == "read_file":
                data, err = await s.read_file(args.get("path", ""))
                if err:
                    return f"ERROR: {err}"
                return truncate(data.decode("utf-8", "replace"))
            if name == "write_file":
                err = await s.write_file(args.get("path", ""), (args.get("content") or "").encode())
                return f"ERROR: {err}" if err else "written"
            if name == "edit_file":
                data, err = await s.read_file(args.get("path", ""))
                if err:
                    return f"ERROR: {err}"
                text = data.decode("utf-8", "replace")
                if text.count(args.get("old", "")) != 1:
                    return f"ERROR: old string occurs {text.count(args.get('old', ''))} times"
                err = await s.write_file(args["path"],
                                         text.replace(args["old"], args.get("new", "")).encode())
                return f"ERROR: {err}" if err else "edited"
            if name == "mcp_find":
                q = (args.get("query") or "").lower()
                hits = []
                for full, (_, tool) in self.mcp_index.items():
                    blob = (full + " " + (tool.get("description") or "")).lower()
                    if all(w in blob for w in q.split()):
                        hits.append({"name": full, "description": (tool.get("description") or "")[:500],
                                     "schema": tool.get("inputSchema")})
                    if len(hits) >= 20:
                        break
                return truncate(json.dumps(hits, indent=1)) if hits else "no matching tools"
            if name == "mcp_call":
                entry = self.mcp_index.get(args.get("name", ""))
                if not entry:
                    return "ERROR: unknown MCP tool; use mcp_find first"
                client, tool = entry
                return truncate(await client.call(tool.get("name"), args.get("arguments") or {}))
            if "__" in name:
                full = name.replace("__", "/", 1)
                entry = self.mcp_index.get(full)
                if entry:
                    client, tool = entry
                    return truncate(await client.call(tool.get("name"), args))
            return f"ERROR: unknown tool {name}"
        except Cancelled:
            raise
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {e}"[:2000]

    async def model_call(self, messages, tools):
        body = {"model": MODEL, "messages": messages, "tools": tools,
                "max_completion_tokens": MAX_OUTPUT_TOKENS}
        if REASONING_EFFORT:
            body["reasoning_effort"] = REASONING_EFFORT
        headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
        last_err = None
        for attempt in range(5):
            try:
                resp = await self.client.post(f"{BASE_URL}/chat/completions",
                                              json=body, headers=headers)
                if resp.status_code == 400 and "max_completion_tokens" in resp.text:
                    body["max_tokens"] = body.pop("max_completion_tokens")
                    continue
                if resp.status_code == 400 and "reasoning_effort" in resp.text:
                    body.pop("reasoning_effort", None)
                    continue
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}"
                    await asyncio.sleep(min(120, 5 * 2 ** attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                await self.s.usage(data.get("usage"))
                return data["choices"][0]["message"]
            except Cancelled:
                raise
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(min(120, 5 * 2 ** attempt))
        raise RuntimeError(f"model call failed: {last_err}")

    @staticmethod
    def compact(messages):
        """Trim old tool outputs when the prompt gets long."""
        size = sum(len(json.dumps(m)) for m in messages)
        if size < COMPACT_AT_TOKENS * 3:
            return messages
        out = []
        for i, m in enumerate(messages):
            if m.get("role") == "tool" and i < len(messages) - 12:
                m = {**m, "content": truncate(m.get("content") or "", 2000)}
            out.append(m)
        return out

    async def run(self, system, user, tool_names, wrap_up_at):
        """Tool-calling loop until the model stops or wrap_up_at (monotonic) passes."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        tools = self.toolset(tool_names)
        final = ""
        while True:
            if wrap_up_at and time.monotonic() > wrap_up_at:
                messages.append({"role": "user", "content":
                                 "Time budget for this stage is nearly used. Stop using tools "
                                 "and reply with your best summary now."})
                msg = await self.model_call(self.compact(messages), [])
                return msg.get("content") or final, messages
            msg = await self.model_call(self.compact(messages), tools)
            messages.append({k: v for k, v in msg.items()
                             if k in ("role", "content", "tool_calls") and v is not None})
            calls = msg.get("tool_calls") or []
            if not calls:
                return msg.get("content") or final, messages
            for call in calls:
                fn = call.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                result = await self.run_tool(fn.get("name", ""), args)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": result})


COMMON = """You are an autonomous engineering agent working inside an isolated task
container. There is no internet. Project files, drawings, specs and local
applications (via MCP tools, when present) are your only sources. Never invent
values: every number in a deliverable must trace to a source file, a cited
code clause/table, or a shown calculation. Watch units and unit conversions;
state them explicitly. Prefer writing small Python scripts to compute, and
re-run them to verify, over mental arithmetic."""

PLANNER = COMMON + """

ROLE: PLANNER. Explore the container (file tree, key documents, MCP tools).
Do NOT produce deliverables yet. Reply with a structured plan:
1. Deliverables: exact paths, formats, and what each must contain.
2. Evidence ledger: every constraint/requirement in the task, where its
   source lives (file + page/section), and how it will be checked.
3. Method: engineering approach per deliverable, formulas/code clauses to use.
4. Risks: ambiguous inputs, missing data, likely traps (units, revisions,
   superseded drawings, conflicting documents) and how to resolve them.
5. Verification: concrete checks the verifier should run at the end."""

WORKER = COMMON + """

ROLE: WORKER. Execute the plan and produce every deliverable.
Rules:
- Deliverable-first: create a valid skeleton of each deliverable early, then
  improve it. A partial deliverable scores; a missing one scores zero.
- Keep an evidence ledger file next to your work notes: constraint -> source
  -> value used -> check result. Update it as you go.
- Compute with scripts; print intermediate values; sanity-check magnitudes
  and units before writing results into deliverables.
- When documents conflict, prefer the latest revision and note the conflict.
- Finish with a summary: files produced (paths), key results, assumptions,
  and anything left unresolved."""

VERIFIER = COMMON + """

ROLE: VERIFIER. You did not do this work. Inspect the deliverables against
the task and the plan: existence, format, completeness, internal consistency,
units, arithmetic spot-checks (recompute a sample yourself), and every
constraint in the evidence ledger. Reply with exactly PASS if everything is
acceptable, otherwise a numbered list of concrete issues (file, location,
what is wrong, what it should be). Do not fix anything yourself."""


async def solve(session):
    mcp_clients = []
    for server in session.mcp_servers:
        client = MCPClient(session, server)
        try:
            await client.connect()
            mcp_clients.append(client)
            await session.log(f"MCP {client.name}: {len(client.tools)} tools")
        except Exception as e:
            await session.log(f"MCP {server.get('name')} failed: {e}")
    agent = Agent(session, mcp_clients)
    total = session.time_left() or 21600
    start = time.monotonic()
    task = session.instruction

    if MODE == "worker-only":
        summary, _ = await agent.run(
            WORKER, task, {"bash", "read_file", "write_file", "edit_file", "mcp"},
            start + total - WRAP_UP_SEC)
        return summary

    plan, _ = await agent.run(
        PLANNER, task, {"bash", "read_file", "mcp"},
        start + total * PLAN_SHARE)
    await session.log("planner done")
    worker_user = f"TASK:\n{task}\n\nPLAN:\n{plan}"
    summary, worker_messages = await agent.run(
        WORKER, worker_user, {"bash", "read_file", "write_file", "edit_file", "mcp"},
        start + total * (1 - CHECK_SHARE))
    session.final_message = summary
    await session.log("worker done")

    for round_no in range(MAX_FIX_ROUNDS):
        left = session.time_left()
        if left is not None and left < MIN_STEP_SEC + WRAP_UP_SEC:
            break
        verdict, _ = await agent.run(
            VERIFIER,
            f"TASK:\n{task}\n\nPLAN:\n{plan}\n\nWORKER SUMMARY:\n{summary}",
            {"bash", "read_file", "mcp"},
            start + total * (1 - VERIFY_SHARE))
        await session.log(f"verifier round {round_no + 1}: {verdict[:200]}")
        if verdict.strip().upper().startswith("PASS"):
            break
        left = session.time_left()
        if left is not None and left < MIN_STEP_SEC + WRAP_UP_SEC:
            break
        worker_messages.append({"role": "user", "content":
                                "An independent verifier found these issues. Fix them, "
                                f"then reply with an updated summary.\n\n{verdict}"})
        # Continue the worker conversation with the fix request.
        summary = await continue_worker(agent, worker_messages,
                                        start + total - WRAP_UP_SEC)
        session.final_message = summary
    return summary


async def continue_worker(agent, messages, wrap_up_at):
    tools = agent.toolset({"bash", "read_file", "write_file", "edit_file", "mcp"})
    while True:
        if wrap_up_at and time.monotonic() > wrap_up_at:
            messages.append({"role": "user", "content":
                             "Time is nearly up. Stop using tools and reply with your "
                             "best final summary now."})
            msg = await agent.model_call(agent.compact(messages), [])
            return msg.get("content") or ""
        msg = await agent.model_call(agent.compact(messages), tools)
        messages.append({k: v for k, v in msg.items()
                         if k in ("role", "content", "tool_calls") and v is not None})
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content") or ""
        for call in calls:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            result = await agent.run_tool(fn.get("name", ""), args)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                             "content": result})


async def handle(ws):
    task = json.loads(await ws.recv())
    session = Session(ws, task)
    try:
        summary = await solve(session)
        session.final_message = summary or session.final_message
    except Cancelled:
        pass
    except Exception as e:
        await session.log(f"harness error: {type(e).__name__}: {e}")
    await session.send_oneway({"type": "done", "final_message": session.final_message})


async def main():
    port = int(os.environ.get("PORT", "8765"))
    async with websockets.serve(handle, "0.0.0.0", port,
                                max_size=16 * 2 ** 20, ping_interval=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
