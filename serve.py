# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import posixpath
import re
import sys
import time
import types
from typing import Any

import openai
import checks
import readers
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

How to work:
- Read the whole task, then look at the files you were given before choosing an approach.
- Work in small, verified steps. Compute numbers with code rather than by hand, and check units.
- Start by listing the task's hard limits: safety, code and capacity limits, clearances, no clashes, and every item \
it requires. A result that breaks one of them fails however good the rest is, so check each one with code on your \
final files before you finish.
- For PDF, DXF and IFC files use inspect_file{view}; they parse the file properly, whatever the container has installed.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then \
improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the \
container, so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) \
and the key results. That answer is graded together with your files."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


# --- maker-checker: review settings, the token budget and the reviewer's prompts -------------------------------

REVIEW = os.environ.get("REVIEW", "1") != "0"  # "0" runs the worker alone
# After a fix round, a second reviewer in a new context compares the result with the files before it and answers
# KEEP or REVERT. "0" skips that: the fix then stays unless the file checks show something broke.
VERIFY_FIX = os.environ.get("VERIFY_FIX", "1") != "0"
VERIFY_MIN_SEC = int(os.environ.get("VERIFY_MIN_SEC", "180"))  # with less time left, the fix is not re-reviewed
# Time the fix round must leave unused, so that a rollback can finish before the task's clock runs out. A rollback
# cut short would leave half-restored files, and those are what gets graded.
ROLLBACK_RESERVE_SEC = int(os.environ.get("ROLLBACK_RESERVE_SEC", "120"))
# Weighted tokens one task may use (see Budget); the worker wraps up when they are spent.
MAX_TASK_TOKENS = int(os.environ.get("MAX_TASK_TOKENS", "8000000"))
REVIEW_SHARE = float(os.environ.get("REVIEW_SHARE", "0.15"))  # of the budget
REVIEW_TIME_SHARE = 0.25  # of the time left when the review starts
REVIEW_MAX_SEC = 1800
REVIEW_MIN_SEC = int(os.environ.get("REVIEW_MIN_SEC", "600"))  # with less time left, there is no review
FIX_MIN_SEC = int(os.environ.get("FIX_MIN_SEC", "300"))  # with less time left, gaps are not sent back
# Whether the model takes images: set VISION to "1" or "0", or leave it to the model's name.
VISION = os.environ.get("VISION", "auto")
VISION = MODEL.lower().startswith(("gemini", "claude")) if VISION == "auto" else VISION == "1"
IMAGE_TOKENS = 1500  # what one image counts for when the endpoint reports no usage

READER_TOOLS = [
    tool(
        "inspect_file",
        "Read a PDF, DXF or IFC file from the task container with a proper"
        " parser. PDF: the text of the pages asked for. DXF: layers, entity"
        " counts, extents, texts, dimensions and block inserts; pass query=<layer"
        " name> for the entities of one layer. IFC: schema, entity counts,"
        " storeys and units; pass query=<entity type>, such as IfcWall, for its"
        " instances and their property sets.",
        ["path"],
        path={"type": "string"},
        pages={
            "type": "string",
            "description": "PDF pages, such as '3', '2-5' or '1,4,7-9' (default: the first 5).",
        },
        query={"type": "string"},
    ),
]
if VISION:
  READER_TOOLS.append(
      tool(
          "view_page",
          "Look at one page of a PDF, or at an image file (png, jpg), from the"
          " task container. Use it for drawings, plans, details and scanned"
          " tables that text extraction does not capture.",
          ["path"],
          path={"type": "string"},
          page={"type": "integer", "description": "PDF page number, from 1."},
      )
  )
TOOLS = TOOLS + READER_TOOLS
READ_ONLY_TOOLS = [t for t in TOOLS if t["function"]["name"] == "read_file"] + READER_TOOLS
# A reviewer gets bash only while the harness holds a snapshot of the deliverables: what it changes is then undone.
REVIEW_TOOLS = [t for t in TOOLS if t["function"]["name"] == "bash"] + READ_ONLY_TOOLS
SHELL_LINE = (
    "bash (it starts in {workdir}), "
)
WITH_SHELL = (
    "Recompute the key numbers yourself with code, from the task's source files, with units. Write scratch files"
    " only under /tmp: any change you make to a deliverable is detected and undone."
)
WITHOUT_SHELL = (
    "Recompute key numbers from the source files with units. Code execution is not available in this review; say"
    " UNKNOWN for a requirement the read tools cannot verify."
)

REVIEWER = """You review another engineer's finished work on a task in a Linux container. Your tools act inside it: \
@SHELL@read_file (relative to {workdir}) and inspect_file{view} for PDF, DXF and IFC files. Do not create, change or \
delete any file of the task.

How to review:
- Begin with the hard limits: safety, code and capacity limits, clearances, clashes, and required items. Recompute \
each on the final files. One broken hard limit fails the result however good the rest is.
- List what the task requires: every deliverable with its path and format, every stated limit or constraint, and \
every number it asks for.
- Open each deliverable. Check its path, name, format and completeness against that list.
- @RECOMPUTE@ Do not rely on the engineer's summary.
- Report only what you checked and found wrong. No style advice.
- You have about {minutes} minutes.

Answer without calling a tool. If everything holds, answer with the single word PASS. Otherwise answer with a \
numbered list of gaps: for each, the file, what is wrong, and the value or content it should have."""

REVIEW_REQUEST = """# The task

{task}

# The engineer's summary

{summary}

# Automatic file checks (paths named in the task; some may be inputs or examples)

{checks}"""

REVIEW_WRAP_UP = (
    "Stop checking now: answer PASS only if every requirement was checked and holds; answer UNKNOWN if incomplete,"
    " otherwise the numbered list of gaps you found so far."
)

VERIFY_REQUEST = """# The task

{task}

# What a first review found wrong

{gaps}

# What the engineer reports after changing the files

{summary}

# Files that differ from before the fix

{changed}

# Automatic file checks now

{checks}

# Your job

Check the files as they are now. For each gap above, say whether it is fixed. Then check that the fix broke nothing: \
every hard limit of the task still holds and nothing required is now missing or malformed.

End with one last line that is exactly KEEP or REVERT. Answer REVERT only if you verified that the deliverables are \
now worse than before the fix: a requirement or hard limit that held before is now violated, or a deliverable is \
broken or missing. A gap that is still open is not a reason to revert."""

VERIFY_WRAP_UP = "Stop checking now and answer; end with one last line that is exactly KEEP or REVERT."

FIX_REQUEST = """A reviewer checked your deliverables against the task and found these gaps:

{gaps}

Fix each one in the files and open the files again to confirm. Do not change anything that already meets the task. \
Then answer with your final summary of the deliverables."""


class Budget:
  """Tokens a task has used, weighted roughly by price.

  Uncached input and output count in full; cached input counts a tenth.
  """

  def __init__(self, limit: int):
    self.limit = limit
    self.spent = 0.0

  def add(self, prompt: int, completion: int, cached: int = 0) -> None:
    # Odd numbers from a provider (missing, negative, fractional, cached above prompt) are clamped, never raised:
    # an accounting error must not end the task.
    prompt, completion, cached = (
        int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and 0 <= v < 1e12 else 0
        for v in (prompt, completion, cached)
    )
    cached = min(cached, prompt)
    self.spent += prompt - cached + completion + 0.1 * cached

  def left(self) -> float:
    return self.limit - self.spent


def budget_of(session: taskbridge.Session) -> Budget:
  """The task's one budget, shared by every agent of the session."""
  budget = getattr(session, "mc_budget", None)
  if budget is None:
    budget = Budget(MAX_TASK_TOKENS)
    session.mc_budget = budget
  return budget


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(
      self,
      session: taskbridge.Session,
      system: str | None = None,
      tools: list[dict[str, Any]] | None = None,
      instruction: str | None = None,
      use_mcp: bool = True,
      owns_final: bool = True,
      token_cap: float | None = None,
      time_cap: float | None = None,
      wrap_up: str | None = None,
  ):
    self.session = session
    self.system = system or SYSTEM
    self.instruction = session.instruction if instruction is None else instruction
    self.use_mcp = use_mcp
    # whether this agent's text may become the task's final message
    self.owns_final = owns_final
    self.budget = budget_of(session)
    self.token_start = self.budget.spent
    self.token_cap = token_cap
    self.time_cap = time_cap
    self.started = time.monotonic()
    self.wrap_up = wrap_up
    self.images: list[tuple[str, str, bytes]] = []  # (label, mime, bytes) to show
    self.tools = list(TOOLS if tools is None else tools)
    self.successful_reads = 0  # tool calls that returned content: evidence that a reviewer looked
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete.

    Returns:
      The final summary message produced by the agent.
    """
    mcp = await self.connect_mcp() if self.use_mcp else ""
    left = self.session.time_left()
    # time kept for the final summary: FINISH_MARGIN_SEC, or a quarter of a
    # short task's time
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    self.messages = [
        {
            "role": "system",
            "content": self.system.replace(
                "@SHELL@", SHELL_LINE if self.has("bash") else ""
            ).replace(
                "@RECOMPUTE@", WITH_SHELL if self.has("bash") else WITHOUT_SHELL
            ).format(
                workdir=self.session.workdir,
                mcp=mcp,
                minutes=self.minutes(left),
                view=" and view_page (to look at a page)" if VISION else "",
            ),
        },
        {"role": "user", "content": self.instruction},
    ]
    return await self.loop()

  def minutes(self, left: float | None) -> Any:
    """Minutes this agent has: the task's time left, or its own cap if lower."""
    if self.time_cap is not None:
      left = self.time_cap if left is None else min(left, self.time_cap)
    return int(left / 60) if left else "unlimited"

  def spent_up(self) -> str:
    """Why this agent must wrap up now, or "" when it may go on."""
    if self.budget.left() <= 0:
      return "The token budget for this task is used up."
    if (
        self.token_cap is not None
        and self.budget.spent - self.token_start >= self.token_cap
    ):
      return "Your token allowance is used up."
    if (
        self.time_cap is not None
        and time.monotonic() - self.started >= self.time_cap
    ):
      return "Your time is up."
    return ""

  def has(self, tool: str) -> bool:
    return any(t["function"]["name"] == tool for t in self.tools)

  async def resume(self, text: str) -> str:
    """Continues the same conversation with one more user message."""
    self.messages.append({"role": "user", "content": text})
    return await self.loop()

  async def loop(self) -> str:
    """The tool-calling loop, from the current messages to a final answer."""
    # head: the text of an answer cut off at the output limit
    nudges, head, stopped = 0, "", 0
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      why = self.spent_up()
      if why:
        return await self.finish(why)
      try:
        reply = await self.complete(head=head)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering."
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up.")
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      # A turn the endpoint stopped for a reason other than finishing or its output limit (a content filter, an
      # unknown reason): its tool calls are not run. The model is told and may send them again; three such turns
      # in a row end the run with what there is. A turn cut at the output limit keeps the kit's rule: a call whose
      # arguments arrived whole runs, a cut one is answered with an error.
      if reply.calls and reply.finish not in {"stop", "tool_calls", "length", "function_call"}:
        stopped += 1
        if stopped >= 3:
          return await self.finish("The endpoint keeps stopping the replies.")
        arguments = [
            f"error: the reply was stopped by the endpoint ({reply.finish}); nothing was run. Send the call again."
            for _ in arguments
        ]
      else:
        stopped = 0
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if text and self.owns_final:
        self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if visible(reply.text) or nudges >= 2:
          return text or (self.session.final_message if self.owns_final else "")
        nudges += 1  # only consecutive empty turns end the run
        self.messages.append({
            "role": "user",
            "content": (
                "Continue the task; when it is done, answer with "
                "your summary of the deliverables."
            ),
        })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if self.images:
        parts: list[dict[str, Any]] = []
        for label, mime, data in self.images:
          parts.append({"type": "text", "text": label})
          parts.append({
              "type": "image_url",
              "image_url": {
                  "url": f"data:{mime};base64," + base64.b64encode(data).decode()
              },
          })
        self.messages.append({"role": "user", "content": parts})
        self.images = []
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  async def finish(self, why: str) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.

    Returns:
      The final summary text, falling back to `self.session.final_message`.
    """
    self.messages.append({
        "role": "user",
        "content": f"{why} " + (
            self.wrap_up
            or "Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
        ),
    })
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    return text or (self.session.final_message if self.owns_final else "")

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    while True:
      try:
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self.remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token.

    Skips `output_items`, which repeat a Responses API turn's text and calls
    plus encrypted reasoning whose length does not track its token count.

    Returns:
      Estimated number of tokens in `self.messages`.
    """
    images = sum(
        1
        for m in self.messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    )
    return (
        sum(
            len(json.dumps({
                k: (
                    [p for p in v if not (isinstance(p, dict) and p.get("type") == "image_url")]
                    if k == "content" and isinstance(v, list)
                    else v
                )
                for k, v in m.items()
                if k != "output_items"
            }))
            for m in self.messages
        )
        // 4
        + images * IMAGE_TOKENS
    )

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=self.tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None and self.owns_final:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      # no usage reported: count the estimate, so the budget still binds
      self.budget.add(self.prompt_tokens, 0)
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    self.budget.add(usage.prompt_tokens or 0, usage.completion_tokens or 0, cached)
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    allowed = {t["function"]["name"] for t in self.tools}
    if name not in allowed:
      return "error: TOOL_NOT_AUTHORIZED"
    if not isinstance(args, dict):
      return "error: tool arguments must be an object"
    # Contents, command arguments and credentials must not leak into logs.
    await self.session.log(
        "tool: %s(%s)" % (name, ", ".join(f"{k}: {len(str(v))} chars" for k, v in sorted(args.items()))[:200])
    )
    try:
      if name == "mcp_call":
        if not self.use_mcp:
          return "error: TOOL_NOT_AUTHORIZED"
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        if not self.use_mcp:
          return "error: TOOL_NOT_AUTHORIZED"
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
          "inspect_file": self.inspect_file,
          "view_page": self.view_page,
      }.get(name)
      if handler is None:
        return f"error: there is no tool named {name}"
      result = clip(await handler(**args))
      if name in {"read_file", "inspect_file", "view_page", "bash"} and not result.startswith("error:"):
        self.successful_reads += 1
      return result
    except (taskbridge.TaskError, asyncio.TimeoutError, OSError) as exc:
      return f"error: {type(exc).__name__}: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def inspect_file(
      self, path: str, pages: str = "", query: str = ""
  ) -> str:
    """Parses a PDF, DXF or IFC file here, on bytes read from the container."""
    data = await self.session.read_file(self.path(path))
    return await readers.run_isolated("inspect", path, data, str(pages or ""), str(query or ""))

  async def view_page(self, path: str, page: int = 1) -> str:
    """Queues a PDF page or an image to be shown to the model after this turn's results."""
    if not VISION:
      return "error: this model does not take images; use inspect_file"
    if len(self.images) >= 4:
      return "error: at most 4 pages per turn; look at these first"
    data = await self.session.read_file(self.path(path))
    mime, image, label = await readers.run_isolated("page_png", path, data, int(page or 1))
    self.images.append((label, mime, image))
    return f"{label} follows as an image."

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes.
    """
    size = await self.session.write_file(self.path(path), content, append=bool(append))
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    result = await self.write_file(path, text.replace(old_text, new_text, -1 if replace_all else 1))
    if result.startswith("error:"):
      return result
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      await self.session.log(
          "context: the notes were cut short, so the turns are kept"
      )
      return bool(cuts)
    text = visible(notes.text)
    if not text:
      await self.session.log(
          "context: the notes came back empty, so the turns are kept"
      )
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier "
                "turns were removed to save context):\n"
                + text
            ),
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Runs the worker, then a review and at most one fix round.

  Args:
    session: Active task session.

  Returns:
    The final summary string for the grader.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s), review {REVIEW}",
      file=sys.stderr,
  )
  worker = Agent(session)
  summary = await worker.run()
  if not REVIEW:
    return summary
  try:
    return await review_and_fix(session, worker, summary)
  except taskbridge.Cancelled:
    raise
  except Exception as exc:  # pylint: disable=broad-exception-caught
    # The review is an extra: its failure must never cost the worker's result.
    await session.log(f"review skipped: {type(exc).__name__}: {str(exc)[:200]}")
    session.final_message = summary or session.final_message
    return summary


def _bare(line: str) -> str:
  """A line without markdown marks, list marks and a leading label such as "Verdict:"."""
  line = re.sub(r"[*_`#>]", "", line).strip()
  line = re.sub(r"^[-\u2013\u2014\u2022]\s*", "", line)
  return re.sub(r"^(?:final\s+)?(?:verdict|answer|result|decision)\s*[:\u2014-]\s*", "", line, flags=re.I).strip()


def has_numbered_gaps(verdict: str) -> bool:
  """A numbered finding still counts after a heading or a summary line.

  A line that opens with a decimal number ("3.5 MB", "1234.56 matches") is prose about a value and does not count as a list item.
  """
  return any(re.match(r"^\d+[.)](?!\d)\s*\S", _bare(line)) for line in verdict.splitlines())


def is_pass(verdict: str) -> bool:
  """Whether a review says PASS and nothing else: the whole answer, or its last line after the reasoning."""
  lines = [_bare(x) for x in verdict.strip().splitlines() if _bare(x)]
  return bool(lines) and re.fullmatch(r"pass[.!]?", lines[-1], flags=re.I) is not None and (
      not has_numbered_gaps(verdict)
  )


def last_word(text: str) -> str:
  """KEEP or REVERT as the second reviewer meant it, or "" when it did not say.

  The words count only in capitals, as the prompt asks for them. The last line decides; when it names neither, the
  whole answer does, if it names exactly one.
  """
  lines = [x for x in text.strip().splitlines() if x.strip()]
  for scope in (lines[-1:], lines):
    said = {w for line in scope for w in re.findall(r"\b(KEEP|REVERT)\b", line)}
    if len(said) == 1:
      return said.pop()
    if said:
      return ""
  return ""


async def guarded_review(
    session: taskbridge.Session, snap: "checks.Snapshot | None", **agent
) -> tuple[str, "Agent", bool]:
  """Runs a reviewing agent and returns (verdict, agent, intact).

  With a snapshot the reviewer may run code; whatever it changed under the watched paths is then put back, so
  "read-only" is enforced by comparison and restore rather than by asking. Without one it gets no shell at all.
  `intact` is False only when the reviewer changed the deliverables and they could not be put back.
  """
  reviewer = Agent(
      session,
      system=REVIEWER,
      tools=REVIEW_TOOLS if snap is not None else READ_ONLY_TOOLS,
      use_mcp=False,
      owns_final=False,
      **agent,
  )
  try:
    verdict = (await reviewer.run()).strip()
  finally:
    intact = True
    if snap is not None:
      diff = await checks.changed(session, snap)
      if diff is None or any(diff.values()):
        intact = await checks.restore(session, snap)
        await session.log(
            "reviewer changed watched files (%s); restored: %s"
            % ("unknown" if diff is None else {k: len(v) for k, v in diff.items()}, intact)
        )
  return verdict, reviewer, intact


async def review_and_fix(
    session: taskbridge.Session, worker: Agent, summary: str
) -> str:
  """Reviews the worker's deliverables, sends real gaps back once, and keeps the better of the two states.

  Every status this produces goes to the session log. The returned text is the answer the grader reads
  (docs/protocol.md: rubric graders read final_message), so it carries the worker's summary and nothing else.
  """
  budget = budget_of(session)
  left = session.time_left()
  if (left is not None and left < REVIEW_MIN_SEC) or budget.left() < 0.1 * budget.limit:
    await session.log("review: NOT RUN (too little time or budget left)")
    return summary

  paths = checks.deliverable_paths(session.instruction, session.workdir)
  before = await checks.preflight(session, paths)
  # First choice: the whole working folder, when it is small enough to hold here. Then nothing in it can be altered
  # by a reviewer, and a rollback returns all of it. Otherwise: the paths the task names.
  watch = paths + [session.workdir]
  snap = await checks.snapshot(session, watch, backups=False)
  if snap is None and paths:
    watch = paths
    snap = await checks.snapshot(session, watch)
  await session.log(
      "snapshot: none; the reviewer gets no shell and gaps are not sent back"
      if snap is None
      else f"snapshot: {len(snap.files)} file(s), {snap.held()} bytes held, {len(snap.unsafe)} link(s) left out"
  )
  verdict, reviewer, intact = await guarded_review(
      session,
      snap,
      instruction=REVIEW_REQUEST.format(
          task=session.instruction,
          summary=summary or "(no summary)",
          checks=checks.report(before) or "(none ran)",
      ),
      token_cap=REVIEW_SHARE * budget.limit,
      time_cap=(
          REVIEW_MAX_SEC
          if left is None
          else min(REVIEW_MAX_SEC, REVIEW_TIME_SHARE * left)
      ),
      wrap_up=REVIEW_WRAP_UP,
  )
  await session.log(f"review: {verdict[:300]}")
  if not intact:
    await session.log("review: BLOCKED (the reviewer changed deliverables and they could not be put back)")
    return summary
  if is_pass(verdict):
    await session.log(
        "review: PASS by the model after %d read(s); not an engineering acceptance" % reviewer.successful_reads
        if reviewer.successful_reads
        else "review: PASS WITHOUT ANY READ; counts as not reviewed"
    )
    return summary
  if not verdict or not reviewer.successful_reads or (
      not has_numbered_gaps(verdict)
      and _bare(verdict.splitlines()[0]).upper().startswith(("PASS", "UNKNOWN"))
  ):
    await session.log("review: NO USABLE VERDICT (empty, unknown, or nothing was read); nothing sent back")
    return summary

  left = session.time_left()
  if (left is not None and left < FIX_MIN_SEC + ROLLBACK_RESERVE_SEC) or budget.left() <= 0:
    await session.log("fix: NOT RUN (too little time or budget left); gaps remain")
    return summary
  if snap is None:
    await session.log("fix: BLOCKED (no complete snapshot to return to); gaps remain")
    return summary

  async def roll_back(why: str) -> str:
    restored = await checks.restore(session, snap)
    await session.log(
        f"fix: REVERTED ({why}); files match the snapshot hash by hash"
        if restored
        else f"fix: BLOCKED_ROLLBACK ({why}); the files could not be returned to the snapshot"
    )
    session.final_message = summary or session.final_message
    return summary

  margin = getattr(worker, "finish_margin", 0)
  worker.finish_margin = margin + ROLLBACK_RESERVE_SEC  # the fix round stops this much earlier
  try:
    fixed = await worker.resume(FIX_REQUEST.format(gaps=verdict))
  except BaseException as exc:  # the files may be half changed: go back, then let a cancellation pass
    await roll_back(f"the fix round ended with {type(exc).__name__}")
    if isinstance(exc, (taskbridge.Cancelled, asyncio.CancelledError)) or not isinstance(exc, Exception):
      raise
    return summary
  finally:
    worker.finish_margin = margin
  after = await checks.preflight(session, paths)
  worse = checks.regressions(before, after)
  if worse:
    return await roll_back(f"file checks: {worse} was fine before and is not now")

  left = session.time_left()
  if not VERIFY_FIX or budget.left() <= 0 or (left is not None and left < VERIFY_MIN_SEC):
    await session.log("fix: KEPT, NOT RE-REVIEWED (switched off, or too little time or budget); file checks found no regression")
    return fixed or summary
  try:
    diff = await checks.changed(session, snap) or {}
    touched = diff.get("modified", []) + diff.get("created", []) + diff.get("deleted", [])
    old = await checks.export_before(session, snap, diff.get("modified", []))
    lines = [
        f"- {p}" + (f" (the version before the fix: {old[p]})" if p in old else "")
        + (" (new)" if p in diff.get("created", []) else "") + (" (deleted)" if p in diff.get("deleted", []) else "")
        for p in touched[:60]
    ]
    second = await checks.snapshot(session, watch, backups=watch is paths)  # the fixed state, so the second reviewer cannot alter it either
    answer, verifier, intact = await guarded_review(
        session,
        second,
        instruction=VERIFY_REQUEST.format(
            task=session.instruction,
            gaps=verdict,
            summary=fixed or "(no summary)",
            changed="\n".join(lines) or "(none under the paths named in the task)",
            checks=checks.report(after) or "(none ran)",
        ),
        token_cap=0.5 * REVIEW_SHARE * budget.limit,
        time_cap=900 if left is None else min(900, 0.5 * left),
        wrap_up=VERIFY_WRAP_UP,
    )
  except (taskbridge.Cancelled, asyncio.CancelledError):
    raise
  except Exception as exc:  # pylint: disable=broad-exception-caught
    await session.log(f"fix: KEPT, RE-REVIEW FAILED ({type(exc).__name__}: {str(exc)[:120]}); file checks found no regression")
    return fixed or summary
  await session.log(f"re-review: {answer[-300:]}")
  if not intact:
    return await roll_back("the second reviewer changed deliverables and they could not be put back")
  if last_word(answer) == "REVERT" and verifier.successful_reads:
    return await roll_back("the second reviewer found the result worse than before")
  await session.log(
      "fix: KEPT (second reviewer: KEEP)" if last_word(answer) == "KEEP" and verifier.successful_reads
      else "fix: KEPT, NO USABLE SECOND VERDICT; file checks found no regression"
  )
  session.final_message = fixed or summary
  return fixed or summary


if __name__ == "__main__":
  taskbridge.run(solve)
