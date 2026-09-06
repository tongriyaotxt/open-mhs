"""MCP server integration for MHS.

Exposes MHS devices as MCP tools that AI agents can use.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any, Dict, List, Optional

try:
    from mcp.server import Server
    from mcp.types import ImageContent, TextContent, Tool
    HAS_MCP = True
except ImportError:
    HAS_MCP = False

from openmhs.core.protocol import Command, CommandType, MHSProtocol
from openmhs.core.registry import DeviceRegistry


class MHSMcpServer:
    """MCP server that exposes MHS devices as tools."""

    def __init__(self, registry: Optional[DeviceRegistry] = None, name: str = "mhs"):
        self.registry = registry or DeviceRegistry()
        self.protocol = MHSProtocol(self.registry)
        self.name = name
        self._server: Optional[Any] = None
        # Cerebellum: closed-loop skill layer, exposed as high-level tools
        from openmhs.cerebellum import Cerebellum
        self.cerebellum = Cerebellum(self.registry)
        self.cerebellum.register_defaults()
        # Default per-skill wall-clock timeout for mhs_skill_run; launchers
        # with slower-than-realtime sims (e.g. MuJoCo + live viewer) raise it.
        self.skill_timeout_s = 60.0
        # background skill execution state
        self._skill_task: Optional[asyncio.Task] = None
        self._skill_last: Optional[Dict[str, Any]] = None

    async def _run_skill_tracked(self, skill: str, device_id: str,
                                 params: Dict[str, Any]) -> None:
        """Background mhs_skill_run body; stores the summary when done."""
        try:
            result = await self.cerebellum.run(
                skill_name=skill, device_id=device_id,
                timeout=self.skill_timeout_s, **params)
            self._skill_last = _skill_summary(result)
        except Exception as e:
            self._skill_last = {"skill": skill, "status": "ERROR",
                                "detail": str(e)}

    async def list_tools(self) -> List[Dict[str, Any]]:
        """List available MHS tools for MCP."""
        tools = []
        
        # Global discovery tool
        tools.append({
            "name": "mhs_discover_devices",
            "description": "Discover all available hardware devices",
            "inputSchema": {
                "type": "object",
                "properties": {},
            },
        })

        # Per-device tools
        for device_id in self.registry.list_devices():
            device = self.registry.get_device(device_id)
            if device is None:
                continue
            meta = device.metadata
            
            for cap in meta.capabilities:
                tool_name = f"mhs_{device_id}_{cap.name}"
                desc = f"{cap.description} on {meta.manufacturer} {meta.model} ({device_id})"
                # cap.parameters is {name: description-string} in most adapters;
                # JSON Schema requires each property to be an object/boolean, so
                # wrap plain strings as description-only schemas (any type).
                props = {}
                for pname, pval in cap.parameters.items():
                    if isinstance(pval, dict):
                        props[pname] = pval
                    else:
                        props[pname] = {"description": str(pval)}
                schema = {
                    "type": "object",
                    "properties": props,
                }
                if not cap.read_only:
                    schema["required"] = list(cap.parameters.keys())
                
                tools.append({
                    "name": tool_name,
                    "description": desc,
                    "inputSchema": schema,
                })

        # Cerebellum skill tools (high-level, closed-loop actions)
        tools.append({
            "name": "mhs_skill_list",
            "description": "List available closed-loop motion skills (motor primitives) provided by the cerebellum layer",
            "inputSchema": {"type": "object", "properties": {}},
        })
        tools.append({
            "name": "mhs_skill_run",
            "description": (
                "Run a closed-loop skill on a device (e.g. reach, grasp). "
                "The cerebellum handles real-time feedback, error correction "
                "and reflexes; the brain only supplies intent and parameters. "
                "Set background=true to start it asynchronously and poll "
                "mhs_skill_status while you keep observing/planning."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "description": "Skill name, see mhs_skill_list"},
                    "device_id": {"type": "string", "description": "Target device ID"},
                    "params": {"type": "object", "description": "Skill parameters"},
                    "background": {"type": "boolean", "default": False,
                                   "description": "Run asynchronously; poll mhs_skill_status"},
                },
                "required": ["skill", "device_id"],
            },
        })
        tools.append({
            "name": "mhs_skill_status",
            "description": "Check a background skill started with mhs_skill_run(background=true)",
            "inputSchema": {"type": "object", "properties": {}},
        })
        tools.append({
            "name": "mhs_request",
            "description": (
                "Ask the cerebellum to handle a task through learned habits "
                "(the unconscious pathway). If a habit covers the request and "
                "the scene matches what it learned, it executes immediately "
                "with zero further planning. Returns {'learned': false} when "
                "no habit applies — then plan it yourself with the other tools."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "device_id": {"type": "string"},
                    "goal": {"type": "object", "default": {}},
                },
                "required": ["device_id"],
            },
        })
        tools.append({
            "name": "mhs_skill_stop",
            "description": "Abort the currently running skill",
            "inputSchema": {"type": "object", "properties": {}},
        })
        # Learning tools: teach by demonstration, consolidate, habits
        tools.append({
            "name": "mhs_record_start",
            "description": (
                "Start recording a teaching session: you (the brain) control the "
                "device with normal read/write calls while the cerebellum records "
                "the trajectory for later skill learning. Set full=true to also "
                "capture every sensory channel (odometry, depth, safety, vision "
                "and camera frames) plus every action — an RL-style trajectory "
                "dataset without rewards, for imitation learning."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Task label, e.g. 'pick_cup'"},
                    "device_id": {"type": "string"},
                    "full": {"type": "boolean", "default": False,
                             "description": "Full-sensory episode recording (all channels + camera)"},
                },
                "required": ["label", "device_id"],
            },
        })
        tools.append({
            "name": "mhs_record_stop",
            "description": "Stop the teaching session and store the demonstration",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "success": {"type": "boolean", "default": True},
                },
            },
        })
        tools.append({
            "name": "mhs_consolidate",
            "description": (
                "Crystallize recorded demonstrations into a learned skill "
                "(needs enough consistent demos; returns practice advice otherwise)"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "device_id": {"type": "string"},
                    "autonomy": {"type": "string", "default": "suggest",
                                 "description": "Habit autonomy: off/suggest/auto"},
                },
                "required": ["label", "device_id"],
            },
        })
        tools.append({
            "name": "mhs_habits",
            "description": "List learned habits and their autonomy levels (off/suggest/auto)",
            "inputSchema": {"type": "object", "properties": {}},
        })

        return tools

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Execute an MHS tool call."""
        if name == "mhs_discover_devices":
            summary = self.registry.get_metadata_summary()
            return [{"type": "text", "text": str(summary)}]

        # Cerebellum skill tools
        if name == "mhs_skill_list":
            return [{"type": "text", "text": str(self.cerebellum.list_skills())}]
        if name == "mhs_skill_stop":
            self.cerebellum.stop_current()
            if self._skill_task is not None and not self._skill_task.done():
                self._skill_task.cancel()
            return [{"type": "text", "text": "Stop requested"}]
        if name == "mhs_skill_status":
            running = self._skill_task is not None and not self._skill_task.done()
            return [{"type": "text", "text": str({
                "running": running,
                "result": self._skill_last,
            })}]
        if name == "mhs_request":
            try:
                outcome = await self.cerebellum.habit_check(
                    arguments.get("device_id", ""),
                    arguments.get("goal") or {})
            except Exception as e:
                return [{"type": "text", "text": f"Error: {e}"}]
            if outcome is None:
                return [{"type": "text", "text": str({"learned": False})}]
            outcome = dict(outcome)
            outcome["learned"] = True
            return [{"type": "text", "text": str(outcome)}]
        if name == "mhs_skill_run":
            if arguments.get("background"):
                if self._skill_task is not None and not self._skill_task.done():
                    return [{"type": "text", "text":
                             "Another skill is already running in the background"}]
                self._skill_last = None
                self._skill_task = asyncio.create_task(self._run_skill_tracked(
                    arguments.get("skill", ""),
                    arguments.get("device_id", ""),
                    arguments.get("params") or {}))
                return [{"type": "text", "text": str({
                    "started": True, "skill": arguments.get("skill", ""),
                    "hint": "poll mhs_skill_status"})}]
            try:
                result = await self.cerebellum.run(
                    skill_name=arguments.get("skill", ""),
                    device_id=arguments.get("device_id", ""),
                    timeout=self.skill_timeout_s,
                    **(arguments.get("params") or {}),
                )
            except Exception as e:
                return [{"type": "text", "text": f"Skill error: {e}"}]
            summary = _skill_summary(result)
            return [{"type": "text", "text": str(summary)}]

        # Learning tools
        if name == "mhs_record_start":
            try:
                await self.cerebellum.begin_recording(
                    arguments.get("label", ""), arguments.get("device_id", ""),
                    full=bool(arguments.get("full", False)))
                mode = "full-sensory (all channels + camera)" \
                    if arguments.get("full") else "trajectory"
                return [{"type": "text", "text":
                         f"Recording started ({mode}). Now control the device; "
                         "the cerebellum is watching."}]
            except Exception as e:
                return [{"type": "text", "text": f"Error: {e}"}]
        if name == "mhs_record_stop":
            try:
                info = await self.cerebellum.end_recording(
                    success=bool(arguments.get("success", True)))
                return [{"type": "text", "text": str(info or "Demo discarded")}]
            except Exception as e:
                return [{"type": "text", "text": f"Error: {e}"}]
        if name == "mhs_consolidate":
            try:
                label = arguments.get("label", "")
                device_id = arguments.get("device_id", "")
                if self.cerebellum._episodes.get(label):
                    from openmhs.cerebellum.habit import Autonomy
                    aut = Autonomy(arguments.get("autonomy", "suggest"))
                    result = self.cerebellum.consolidate_episode_habit(
                        label, device_id, autonomy=aut)
                    return [{"type": "text", "text": str(result)}]
                result = self.cerebellum.consolidate(label, device_id)
                return [{"type": "text", "text": result.message}]
            except Exception as e:
                return [{"type": "text", "text": f"Error: {e}"}]
        if name == "mhs_habits":
            return [{"type": "text", "text": str(self.cerebellum.habits.list())}]

        # Parse tool name: mhs_{device_id}_{capability}. Device IDs may
        # themselves contain underscores (e.g. "duck_001"), so match against
        # known device IDs (longest first) instead of naive splitting.
        device_id: Optional[str] = None
        capability = ""
        for candidate in sorted(self.registry.list_devices(), key=len, reverse=True):
            prefix = f"mhs_{candidate}_"
            if name.startswith(prefix):
                device_id = candidate
                capability = name[len(prefix):]
                break
        if device_id is None:
            return [{"type": "text", "text": f"Unknown tool: {name}"}]

        # Determine if read or write
        device = self.registry.get_device(device_id)
        if device is None:
            return [{"type": "text", "text": f"Device not found: {device_id}"}]

        cap = None
        for c in device.metadata.capabilities:
            if c.name == capability:
                cap = c
                break

        if cap is None:
            return [{"type": "text", "text": f"Capability not found: {capability}"}]

        cmd_type = CommandType.READ if cap.read_only else CommandType.WRITE

        command = Command(
            command_id=f"mcp_{asyncio.get_event_loop().time()}",
            command_type=cmd_type,
            device_id=device_id,
            capability=capability,
            parameters=arguments,
        )

        response = await self.protocol.execute(command)
        
        if response.success:
            return _to_content_blocks(response.data)
        else:
            return [{"type": "text", "text": f"Error: {response.error_message}"}]


    async def run_stdio(self) -> None:
        """Run MCP server over stdio."""
        if not HAS_MCP:
            raise ImportError("mcp package not installed. Install with: pip install openmhs[mcp]")
        
        from mcp.server.stdio import stdio_server

        server = Server(self.name)
        self._server = server

        @server.list_tools()
        async def handle_list_tools() -> List[Tool]:
            tools = await self.list_tools()
            return [Tool(**t) for t in tools]

        @server.call_tool()
        async def handle_call_tool(name: str, arguments: Dict[str, Any]) -> list:
            results = await self.call_tool(name, arguments)
            blocks = []
            for r in results:
                if r.get("type") == "image":
                    blocks.append(ImageContent(**r))
                else:
                    blocks.append(TextContent(**r))
            return blocks

        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )

    async def run_http(self, host: str = "0.0.0.0", port: int = 8080) -> None:
        """Run MCP server over HTTP (simplified)."""
        from aiohttp import web

        async def tools_handler(request):
            tools = await self.list_tools()
            return web.json_response({"tools": tools})

        async def call_handler(request):
            data = await request.json()
            name = data.get("name", "")
            arguments = data.get("arguments", {})
            results = await self.call_tool(name, arguments)
            return web.json_response({"content": results})

        app = web.Application()
        app.router.add_get("/tools", tools_handler)
        app.router.add_post("/call", call_handler)
        
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        print(f"MHS MCP HTTP server running on http://{host}:{port}")
        
        while True:
            await asyncio.sleep(3600)


def _skill_summary(result: Any) -> Dict[str, Any]:
    return {
        "skill": result.skill,
        "status": result.status.name,
        "duration_s": round(result.duration_s, 3),
        "ticks": result.ticks,
        "max_prediction_error": round(result.max_prediction_error, 3),
        "corrections_applied": result.corrections_applied,
        "aborted_by": result.aborted_by,
        "detail": result.detail,
    }


def _to_content_blocks(data: Any) -> List[Dict[str, Any]]:
    """Convert a read/write result to MCP content blocks.

    Raw image payloads (e.g. a camera JPEG) are returned as proper ``image``
    blocks so vision-capable agents can actually *see* them, instead of
    stringifying bytes into the text channel.
    """
    if not isinstance(data, dict):
        return [{"type": "text", "text": str(data)}]

    blocks: List[Dict[str, Any]] = []
    text_data: Dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, (bytes, bytearray)) and bytes(value)[:2] == b"\xff\xd8":
            blocks.append({
                "type": "image",
                "data": base64.b64encode(bytes(value)).decode("ascii"),
                "mimeType": "image/jpeg",
            })
            text_data[key] = f"<attached as image block, {len(value)} bytes JPEG>"
        else:
            text_data[key] = value
    blocks.insert(0, {"type": "text", "text": str(text_data)})
    return blocks

