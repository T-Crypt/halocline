"""The Mistral 5 dialect: the mistral-common v15 Jinja template, `[THINK]`/`[/THINK]` thinking and
`[TOOL_CALLS]name[ARGS]json` calls."""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

# generated from the model's tekken.json model_settings_builder (reasoning_effort: low/high/max, default high,
# accepts_none true) by mistral-common 2.0.0rc1 convert_tokenizer_to_chat_template(use_special_token_variables=False)
V15_TEMPLATE = r'''{#- Default system message if no system prompt is passed. #}
{%- set default_system_message = '' %}

{#- Begin of sequence token. #}
{{- '<s>' }}


{#- Reject an empty conversation. #}
{%- if messages | length == 0 %}
    {{- raise_exception('Conversation must have at least one message') }}
{%- endif %}

{#- A single message must be a user or system message. #}
{%- if messages | length == 1 and messages[0]['role'] not in ['user', 'system', 'developer'] %}
    {{- raise_exception('Conversation must start with a user message or system message') }}
{%- endif %}

{#- Handle system prompt if it exists. #}
{%- set loop_messages = messages %}
{%- if messages[0]['role'] not in ['system', 'developer'] and default_system_message != '' %}
    {{- '[SYSTEM_PROMPT]' ~ default_system_message ~ '[/SYSTEM_PROMPT]' }}
{%- endif %}


{#- Tools and model settings definition #}
{%- set available_tools = '' %}
{%- set has_tools = false %}
{%- if tools is defined and tools is not none and tools|length > 0 %}
    {%- set has_tools = true %}
    {%- set ns_t = namespace(tools=[]) %}
    {%- for tool in tools %}
        {%- set tool_function = tool['function'] %}
        {%- set description = tool_function['description'] if 'description' in tool_function else none %}
        {%- set parameters = tool_function['parameters'] if 'parameters' in tool_function else none %}
        {%- set ns_t.tools = ns_t.tools + [{'type': tool['type'] if 'type' in tool else 'function', 'function': {'name': tool_function['name'], 'description': description if description is not none else '', 'parameters': parameters if parameters is not none else {}}}] %}
    {%- endfor %}
    {%- set available_tools = '[AVAILABLE_TOOLS]' ~ (ns_t.tools| tojson) ~ '[/AVAILABLE_TOOLS]' %}
{%- endif %}
{%- set json_schema = none %}
{%- if response_format is defined and response_format is not none %}
    {%- set response_format_type = response_format['type'] if 'type' in response_format else 'text' %}
    {%- set response_json_schema = response_format['json_schema'] if 'json_schema' in response_format else none %}
    {%- if response_format_type not in ['text', 'json_object', 'json_schema'] %}
        {{- raise_exception('Response format type must be one of text, json_object or json_schema, got ' ~ response_format_type ~ '.') }}
    {%- elif response_format_type == 'json_schema' %}
        {%- if response_json_schema is none or ('schema' not in response_json_schema or response_json_schema['schema'] is none) %}
            {{- raise_exception('Response format `json_schema` must define the schema') }}
        {%- else %}
            {%- set json_schema = response_json_schema['schema'] %}
        {%- endif %}
    {%- elif response_format_type == 'json_object' %}
        {%- set json_schema = {'anyOf': [{'type': 'object'}, {'type': 'array'}]} %}
    {%- endif %}
{%- endif %}
{%- if reasoning_effort is not defined or reasoning_effort is none %}
    {%- set reasoning_effort = 'high' %}
{%- endif %}
{%- if reasoning_effort not in ['low', 'high', 'max'] %}
    {{- raise_exception('reasoning_effort must be one of "low", "high", "max"') }}
{%- endif %}
{%- set model_settings_parts = [] %}
{%- if json_schema is not none %}
    {%- set model_settings_parts = model_settings_parts + ['"json_schema": ' ~ (json_schema|tojson)] %}
{%- endif %}
{%- set model_settings_parts = model_settings_parts + ['"reasoning_effort": "' ~ reasoning_effort ~ '"'] %}
{%- set model_settings = '' %}
{%- if model_settings_parts %}
    {%- set model_settings = '[MODEL_SETTINGS]{' ~ model_settings_parts|join(', ') ~ '}[/MODEL_SETTINGS]' %}
{%- endif %}

{#- Macros #}
{%- macro render_content(content, context_name, supported_types_desc, support_thinking, support_images) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content -%}
        {%- set _ns_img = namespace(blocks=content, img=none, texts=[], valid=true) -%}
        {%- if support_images -%}
            {#- When content has one trailing image preceded only by text blocks, put image first. #}
            {%- for block in content -%}
                {%- if block['type'] == 'text' -%}
                    {%- if block['text'] -%}
                        {%- if _ns_img.img is not none -%}
                            {%- set _ns_img.valid = false -%}
                        {%- else -%}
                            {%- set _ns_img.texts = _ns_img.texts + [block] -%}
                        {%- endif -%}
                    {%- endif -%}
                {%- elif block['type'] in ['image', 'image_url'] and _ns_img.img is none -%}
                    {%- set _ns_img.img = block -%}
                {%- else -%}
                    {%- set _ns_img.valid = false -%}
                {%- endif -%}
            {%- endfor -%}
            {%- if _ns_img.valid and _ns_img.img is not none and _ns_img.texts | length > 0 -%}
                {%- set _ns_img.blocks = [_ns_img.img] + _ns_img.texts -%}
            {%- endif -%}
        {%- endif -%}
        {%- for block in _ns_img.blocks -%}
            {%- if block['type'] == 'text' -%}
                {{- block['text'] -}}
            {%- elif support_thinking and block['type'] == 'thinking' -%}
                {{- '[THINK]' ~ block['thinking'] -}}
                {%- if (block['closed'] if 'closed' in block else true) -%}{{- '[/THINK]' -}}{%- endif -%}
            {%- elif support_images and block['type'] in ['image', 'image_url'] -%}
                {{- '[IMG]' -}}
            {%- else -%}
                {{- raise_exception('Only ' ~ supported_types_desc ~ ' chunks are supported in ' ~ context_name ~ '.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {{- raise_exception(context_name ~ ' must have non-empty content.') -}}
    {%- endif -%}
{%- endmacro -%}

{#- Aggregate consecutive user and assistant messages and validate message ordering. #}
{#- A sentinel message is appended so the last group gets flushed inside the loop. #}
{%- set allowed_next = {'system': ['user', 'assistant', 'system'], 'user': ['assistant', 'system', 'user'], 'assistant': ['assistant', 'user', 'tool'], 'tool': ['assistant', 'tool', 'user']} %}
{%- set ns_agg = namespace(messages=[], current_group=[], current_role=none, pending_calls=[]) %}
{%- for message in loop_messages + [{'role': '__sentinel__'}] %}
    {#- Read the developer role as system. #}
    {%- set message = {'role': 'system', 'content': message['content']} if message['role'] == 'developer' else message %}
    {%- if message['role'] != ns_agg.current_role or message['role'] == 'system' %}
        {%- if ns_agg.current_role == 'tool' %}
            {#- Check the tool results against the preceding assistant's tool calls and sort them by the call order. #}
            {%- set ns_t = namespace(results_tagged=[], matched=[], cur_id=none, cur_call_idx=none, cur_seen=false) %}
            {%- for msg in ns_agg.current_group %}
                {%- if msg['tool_call_id'] is defined and msg['tool_call_id'] %}
                    {%- set tool_id = msg['tool_call_id'] %}
                {%- elif msg['call_id'] is defined and msg['call_id'] %}
                    {%- set tool_id = msg['call_id'] %}
                {%- else %}
                    {{- raise_exception('Tool message must have a call_id or tool_call_id.') }}
                {%- endif %}
                {%- set ns_t.results_tagged = ns_t.results_tagged + [{'id': tool_id, 'kind': 1, 'msg': msg}] %}
            {%- endfor %}
            {%- for item in (ns_agg.pending_calls + ns_t.results_tagged) | sort(attribute='id', case_sensitive=true) %}
                {%- if item['id'] != ns_t.cur_id %}
                    {%- set ns_t.cur_id = item['id'] %}
                    {%- set ns_t.cur_call_idx = none %}
                    {%- set ns_t.cur_seen = false %}
                {%- endif %}
                {%- if item['kind'] == 0 %}
                    {%- if ns_t.cur_call_idx is none %}
                        {%- set ns_t.cur_call_idx = item['idx'] %}
                    {%- endif %}
                {%- else %}
                    {%- if ns_t.cur_seen %}
                        {{- raise_exception('Duplicate tool call id in tool results') }}
                    {%- elif ns_t.cur_call_idx is none %}
                        {{- raise_exception('Unexpected tool call id in tool results') }}
                    {%- endif %}
                    {%- set ns_t.cur_seen = true %}
                    {%- set ns_t.matched = ns_t.matched + [{'idx': ns_t.cur_call_idx, 'msg': item['msg']}] %}
                {%- endif %}
            {%- endfor %}
            {%- set ns_agg.messages = ns_agg.messages + (ns_t.matched | sort(attribute='idx') | map(attribute='msg') | list) %}
            {%- set ns_agg.pending_calls = [] %}
        {%- elif ns_agg.current_role is not none %}
            {%- set ns_c = namespace(text_parts=[], chunks=[], has_non_text=false, tool_calls=[]) %}
            {%- for msg in ns_agg.current_group %}
                {#- Convert reasoning / reasoning_content to a leading thinking chunk. #}
                {%- set reasoning = msg['reasoning_content'] if 'reasoning_content' in msg and msg['reasoning_content'] is not none else (msg['reasoning'] if 'reasoning' in msg else none) %}
                {%- if reasoning is not none and reasoning != '' %}
                    {%- if msg['content'] is not none and msg['content'] is not string %}
                        {%- for block in msg['content'] %}
                            {%- if block['type'] == 'thinking' %}
                                {{- raise_exception('Message cannot have both thinking chunks in content and a top-level `reasoning` or `reasoning_content` field.') }}
                            {%- endif %}
                        {%- endfor %}
                    {%- endif %}
                    {%- set think_chunk = {'type': 'thinking', 'thinking': reasoning} %}
                    {%- if msg['content'] is string and msg['content'] != '' %}
                        {%- set new_content = [think_chunk, {'type': 'text', 'text': msg['content']}] %}
                    {%- elif msg['content'] is not none and msg['content'] is not string and msg['content'] | length > 0 %}
                        {%- set new_content = [think_chunk] + msg['content'] | list %}
                    {%- else %}
                        {%- set new_content = [think_chunk] %}
                    {%- endif %}
                    {%- if msg['tool_calls'] is defined and msg['tool_calls'] is not none %}
                        {%- set msg = {'role': msg['role'], 'content': new_content, 'tool_calls': msg['tool_calls']} %}
                    {%- else %}
                        {%- set msg = {'role': msg['role'], 'content': new_content} %}
                    {%- endif %}
                {%- endif %}
                {%- if msg['content'] is string %}
                    {%- set ns_c.text_parts = ns_c.text_parts + ([msg['content']] if msg['content'] else []) %}
                {%- elif msg['content'] is not none %}
                    {%- set ns_msg = namespace(msg_text_parts=[]) %}
                    {%- for block in msg['content'] %}
                        {%- if block['type'] == 'text' %}
                            {%- set ns_msg.msg_text_parts = ns_msg.msg_text_parts + ([block['text']] if block['text'] else []) %}
                        {%- else %}
                            {%- if ns_msg.msg_text_parts | length > 0 %}
                                {%- set ns_c.text_parts = ns_c.text_parts + [ns_msg.msg_text_parts | join('')] %}
                                {%- set ns_msg.msg_text_parts = [] %}
                            {%- endif %}
                            {%- if ns_c.text_parts | length > 0 %}
                                {%- set ns_c.chunks = ns_c.chunks + [{'type': 'text', 'text': ns_c.text_parts | join('\n\n')}] %}
                                {%- set ns_c.text_parts = [] %}
                            {%- endif %}
                            {%- set ns_c.chunks = ns_c.chunks + [block] %}
                            {%- set ns_c.has_non_text = true %}
                        {%- endif %}
                    {%- endfor %}
                    {%- if ns_msg.msg_text_parts | length > 0 %}
                        {%- set ns_c.text_parts = ns_c.text_parts + [ns_msg.msg_text_parts | join('')] %}
                    {%- endif %}
                {%- endif %}
                {%- if msg['tool_calls'] is defined and msg['tool_calls'] is not none %}
                    {%- set ns_c.tool_calls = ns_c.tool_calls + msg['tool_calls'] | list %}
                {%- endif %}
            {%- endfor %}
            {%- if ns_c.has_non_text %}
                {%- if ns_c.text_parts | length > 0 %}
                    {%- set ns_c.chunks = ns_c.chunks + [{'type': 'text', 'text': ns_c.text_parts | join('\n\n')}] %}
                {%- endif %}
                {%- set merged_content = ns_c.chunks %}
            {%- else %}
                {%- set merged_content = ns_c.text_parts | join('\n\n') %}
            {%- endif %}
            {%- if ns_c.tool_calls | length > 0 %}
                {%- set ns_agg.messages = ns_agg.messages + [{'role': ns_agg.current_role, 'content': merged_content, 'tool_calls': ns_c.tool_calls}] %}
            {%- else %}
                {%- set ns_agg.messages = ns_agg.messages + [{'role': ns_agg.current_role, 'content': merged_content}] %}
            {%- endif %}
            {%- if ns_agg.current_role == 'assistant' and message['role'] == 'tool' %}
                {%- set ns_agg.pending_calls = [] %}
                {%- for tool_call in ns_c.tool_calls %}
                    {%- if tool_call['id'] is defined and tool_call['id'] %}
                        {%- set ns_agg.pending_calls = ns_agg.pending_calls + [{'id': tool_call['id'], 'kind': 0, 'idx': loop.index0}] %}
                    {%- endif %}
                {%- endfor %}
            {%- endif %}
        {%- endif %}
        {%- if message['role'] != '__sentinel__' %}
            {%- if ns_agg.current_role is none %}
                {%- if message['role'] not in ['user', 'system', 'assistant'] %}
                    {{- raise_exception('Conversation must start with a user, system or assistant message, got ' ~ message['role'] ~ '.') }}
                {%- endif %}
            {%- elif message['role'] not in allowed_next[ns_agg.current_role] %}
                {{- raise_exception('Unexpected role \'' ~ message['role'] ~ '\' after role \'' ~ ns_agg.current_role ~ '\'') }}
            {%- endif %}
            {%- set ns_agg.current_group = [message] %}
            {%- set ns_agg.current_role = message['role'] %}
        {%- endif %}
    {%- else %}
        {%- set ns_agg.current_group = ns_agg.current_group + [message] %}
    {%- endif %}
{%- endfor %}
{%- set loop_messages = ns_agg.messages %}

{#- Handle conversation messages. #}
{%- set ns = namespace(available_tools_and_settings_emitted=false) %}
{%- for message in loop_messages %}
    {#- User messages supports text, image and image_url content. #}
    {%- if message['role'] == 'user' %}
        {%- if not ns.available_tools_and_settings_emitted %}
            {{- available_tools }}
            {{- model_settings }}
            {%- set ns.available_tools_and_settings_emitted = true %}
        {%- endif %}
        {{- '[INST]' -}}
        {{- render_content(content=message['content'], context_name='user message content', supported_types_desc='text, image and image_url', support_thinking=false, support_images=true) -}}
        {{- '[/INST]' }}

    {#- Assistant messages supports text and thinking content. #}
    {%- elif message['role'] == 'assistant' %}
        {%- generation -%}
        {%- if (message['content'] is none or message['content'] == '' or message['content']|length == 0) and (message['tool_calls'] is not defined or message['tool_calls'] is none or message['tool_calls']|length == 0) %}
            {{- raise_exception('Assistant message must have a string or a list of chunks in content or a list of tool calls.') }}
        {%- endif %}

        {%- if message['content'] %}
            {{- render_content(content=message['content'], context_name='assistant message contents', supported_types_desc='text and thinking', support_thinking=true, support_images=false) -}}
        {%- endif %}

        {%- if message['tool_calls'] is defined and message['tool_calls'] is not none and message['tool_calls']|length > 0 %}
            {%- for tool in message['tool_calls'] %}
                {{- '[TOOL_CALLS]' }}
                {%- set name = tool['function']['name'] %}
                {%- set arguments = tool['function']['arguments'] %}
                {%- if arguments is not string %}
                    {%- set arguments = arguments|tojson|safe %}
                {%- elif arguments == '' %}
                    {%- set arguments = '{}' %}
                {%- endif %}
                {{- name ~ '[ARGS]' ~ arguments }}
            {%- endfor %}
        {%- endif %}

        {{- '</s>' }}
        {%- endgeneration -%}

    {#- Tool messages (multimodal). #}
    {%- elif message['role'] == 'tool' %}
        {{- '[TOOL_RESULTS]' -}}
        {{- render_content(content=message['content'], context_name='tool message contents', supported_types_desc='text and image', support_thinking=false, support_images=true) -}}
        {{- '[/TOOL_RESULTS]' }}

    {#- System messages. #}
    {%- elif message['role'] == 'system' %}
        {{- '[SYSTEM_PROMPT]' -}}
        {{- render_content(content=message['content'], context_name='system message contents', supported_types_desc='text', support_thinking=false, support_images=false) -}}
        {{- '[/SYSTEM_PROMPT]' -}}

    {#- Raise exception for unsupported roles. #}
    {%- else %}
        {{- raise_exception('Only user, assistant, system and tool roles are supported, got ' ~ message['role'] ~ '.') }}
    {%- endif %}
{%- endfor %}
'''

THINK_START = "[THINK]"
THINK_END = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"

# The template takes low/high/max and None (which renders its default, high). The frontend's medium is the
# template's default effort; frontend none (thinking off) has no template switch, so it takes the lowest effort
# and the prompt ends with an empty [THINK][/THINK] block.
EFFORT = {"low": "low", "medium": "high", "high": "high", "max": "max", "none": "low"}

MISTRAL_LITERAL_TAGS = (
    "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[IMG]", "[IMG_BREAK]", "[IMG_END]",
    "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[CALL_ID]",
)


def effort_value(level):
    """A frontend reasoning level as the v15 template's reasoning_effort; an integer stays a ValueError."""
    if isinstance(level, int):
        raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
    return EFFORT.get(level, level)


class Mistral5Template:
    """The model's v15 prompt renderer: `.source` is the generated template text, `.render` applies the
    frontend's reasoning levels and prefixed-final turn to it."""

    def __init__(self, source=None):
        self.source = V15_TEMPLATE
        self._template = frontend.ChatTemplate(self.source)

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        kwargs = dict(kwargs)
        preserve = kwargs.pop("preserve_thinking", True)
        if "preserve_reasoning" in kwargs:
            preserve = kwargs.pop("preserve_reasoning")
        if preserve is False:
            messages = _without_earlier_thinking(messages)
        off = kwargs.pop("enable_thinking", None) is False
        if off and not kwargs.get("reasoning_effort"):
            kwargs["reasoning_effort"] = "low"
        effort = kwargs.get("reasoning_effort")
        if isinstance(effort, str) and effort:
            kwargs["reasoning_effort"] = effort_value(effort)
        kwargs.setdefault("bos_token", "<s>")
        kwargs.setdefault("eos_token", "</s>")
        messages = _with_tool_ids(messages)
        if off:
            messages = _with_empty_thinking(messages)
        tools = _template_tools(tools)
        prefix_final = bool(messages) and messages[-1].get("role") == "assistant" and messages[-1].get("prefix")
        prompt = self._template.render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        # the tokenizer omits the end token after a prefixed (continued) assistant turn
        if prefix_final and prompt.endswith("</s>"):
            prompt = prompt[:-len("</s>")]
        if off and add_generation_prompt and not prefix_final:
            prompt += THINK_START + THINK_END
        return prompt


def _template_tools(tools):
    """The v15 template reads OpenAI's wrapped tool objects; Halocline's normalized tools are bare function maps."""
    if not tools:
        return tools
    out = []
    for tool in tools:
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
            out.append(tool)
        elif isinstance(tool, dict):
            out.append({"type": "function", "function": tool})
        else:
            out.append(tool)
    return out


def _with_tool_ids(messages):
    """The v15 template pairs each tool result with its assistant call by id. Halocline's normalized messages drop
    those ids; synthetic ids in order restore the pairing (and leave client-supplied ids as they are)."""
    out, pending, n = [], [], 0
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        m = dict(m)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls, pending = [], []
            for call in m["tool_calls"]:
                call = dict(call) if isinstance(call, dict) else call
                if isinstance(call, dict):
                    cid = call.get("id") or call.get("_call_id")
                    if not cid:
                        cid = f"call_{n:09d}"
                        n += 1
                    call["id"] = cid
                    pending.append(cid)
                calls.append(call)
            m["tool_calls"] = calls
        elif m.get("role") == "tool":
            cid = m.get("tool_call_id") or m.get("call_id")
            if not cid and pending:
                cid = pending.pop(0)
            elif cid in pending:
                pending.remove(cid)
            if cid:
                m["tool_call_id"] = cid
        out.append(m)
    return out


def _has_assistant_thinking(message):
    if message.get("reasoning_content") or message.get("reasoning"):
        return True
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == "thinking" for block in content)


def _with_empty_thinking(messages):
    """Assistant turns without thinking get the empty [THINK][/THINK] block when thinking is off, so history
    matches the earlier prompt's empty block and the generation prompt ends closed."""
    out = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant" or _has_assistant_thinking(message):
            out.append(message)
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else (
            [{"type": "text", "text": content}] if isinstance(content, str) and content else [])
        if not blocks and not message.get("tool_calls"):
            out.append(message)
            continue
        message = dict(message)
        message["content"] = [{"type": "thinking", "thinking": ""}] + blocks
        out.append(message)
    return out


def _without_earlier_thinking(messages):
    """Assistant thinking from before the last user message, dropped when preserve_thinking is false."""
    out = list(messages)
    last_user = max((i for i, m in enumerate(out) if isinstance(m, dict) and m.get("role") == "user"), default=-1)
    for i in range(last_user + 1):
        m = out[i]
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        m = dict(m)
        m.pop("reasoning_content", None)
        m.pop("reasoning", None)
        content = m.get("content")
        if isinstance(content, list):
            m["content"] = [b for b in content if not (isinstance(b, dict) and b.get("type") == "thinking")]
        out[i] = m
    return out


_LITERALS = {"t": "true", "f": "false", "n": "null"}
_NUMBER_END = ("zero", "int", "frac", "exp")


class _JsonEndScanner:
    """Incremental scanner for the first JSON value in tool-call arguments; keeps its state between chunks."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.pos = 0
        self.state = "start"
        self.stack = []
        self.in_str = False
        self.esc = False
        self.literal = ""
        self.matched = 0
        self.invalid = False

    def feed(self, chunk: str, final: bool = False):
        if self.invalid:
            return ("invalid", None)
        state, pos = self.state, self.pos
        stack, in_str, esc = self.stack, self.in_str, self.esc
        literal, matched = self.literal, self.matched
        i, n = 0, len(chunk)
        while i < n:
            ch = chunk[i]
            if state == "start":
                if ch in " \t\r\n":
                    pos += 1
                    i += 1
                    continue
                pos += 1
                i += 1
                if ch in "{[":
                    stack = [ch]
                    state, in_str, esc = "container", False, False
                elif ch == '"':
                    state, esc = "string", False
                elif ch in _LITERALS:
                    state, literal, matched = "literal", _LITERALS[ch], 1
                elif ch == "-":
                    state = "minus"
                elif ch == "0":
                    state = "zero"
                elif ch in "123456789":
                    state = "int"
                else:
                    self.invalid, self.pos, self.state = True, pos, state
                    return ("invalid", None)
                continue
            if state == "container":
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    pos += 1
                    i += 1
                    continue
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    stack.append(ch)
                elif ch in "}]":
                    opener = stack.pop()
                    if (opener == "{" and ch != "}") or (opener == "[" and ch != "]"):
                        self.invalid, self.pos, self.state = True, pos, state
                        return ("invalid", None)
                    pos += 1
                    i += 1
                    if not stack:
                        self.pos = pos
                        return ("complete", pos)
                    continue
                pos += 1
                i += 1
                continue
            if state == "string":
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    pos += 1
                    i += 1
                    self.pos = pos
                    return ("complete", pos)
                pos += 1
                i += 1
                continue
            if state == "literal":
                if ch != literal[matched]:
                    self.invalid, self.pos, self.state = True, pos, state
                    return ("invalid", None)
                matched += 1
                pos += 1
                i += 1
                if matched == len(literal):
                    self.pos = pos
                    return ("complete", pos)
                continue
            if state == "minus":
                if ch == "0":
                    state = "zero"
                elif ch in "123456789":
                    state = "int"
                else:
                    self.invalid, self.pos, self.state = True, pos, state
                    return ("invalid", None)
                pos += 1
                i += 1
                continue
            if state == "zero":
                if ch == ".":
                    state, pos, i = "frac_start", pos + 1, i + 1
                elif ch in "eE":
                    state, pos, i = "exp_start", pos + 1, i + 1
                else:
                    self.pos = pos
                    return ("complete", pos)
                continue
            if state == "int":
                if ch.isdigit():
                    pos += 1
                    i += 1
                    continue
                if ch == ".":
                    state = "frac_start"
                elif ch in "eE":
                    state = "exp_start"
                else:
                    self.pos = pos
                    return ("complete", pos)
                pos += 1
                i += 1
                continue
            if state == "frac_start":
                if not ch.isdigit():
                    self.invalid, self.pos, self.state = True, pos, state
                    return ("invalid", None)
                state, pos, i = "frac", pos + 1, i + 1
                continue
            if state == "frac":
                if ch.isdigit():
                    pos += 1
                    i += 1
                elif ch in "eE":
                    state, pos, i = "exp_start", pos + 1, i + 1
                else:
                    self.pos = pos
                    return ("complete", pos)
                continue
            if state == "exp_start":
                if ch in "+-":
                    state = "exp_sign"
                elif ch.isdigit():
                    state = "exp"
                else:
                    self.invalid, self.pos, self.state = True, pos, state
                    return ("invalid", None)
                pos += 1
                i += 1
                continue
            if state == "exp_sign":
                if not ch.isdigit():
                    self.invalid, self.pos, self.state = True, pos, state
                    return ("invalid", None)
                state, pos, i = "exp", pos + 1, i + 1
                continue
            if ch.isdigit():
                pos += 1
                i += 1
                continue
            self.pos = pos
            return ("complete", pos)
        self.pos, self.state = pos, state
        self.stack, self.in_str, self.esc = stack, in_str, esc
        self.literal, self.matched = literal, matched
        if state == "start":
            return ("invalid", None) if final else ("incomplete", None)
        if final and state in _NUMBER_END:
            return ("complete", pos)
        return ("incomplete", None)


class Mistral5Parser:
    """Incremental parser of Mistral 5 replies: `[THINK]` thinking, `[TOOL_CALLS]name[ARGS]json` calls with content
    before or after them, and no-thinking outputs.  `feed` and `finish` return `frontend.Event` objects."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False):
        self.thinking = thinking
        self.state = "content"
        self.buf = ""
        self.lead = False
        self.stream_tools = stream_tools
        self.schemas = {t.get("name"): t for t in tools or []}
        self._call = None
        self._started_call = None
        self._phase = None
        self._name = ""
        self._argpieces: list[str] = []
        self._arg_len = 0
        self._arg_sent = 0
        self._raw = ""
        self._json = _JsonEndScanner()
        self._tool_tokens = self._calls = self._repeats = self._separator = 0
        self._last_call = None
        self._arg_tokens: list[int] = []

    @property
    def tool_name(self):
        return self._name if self._name in self.schemas else None

    @property
    def argument_chars(self):
        return self._arg_len

    def tool_limit_hit(self, token, piece, was_call, events) -> bool:
        """Count generated tokens, never parser chunks, forced openings or reasoning."""
        if was_call or self.state == "call":
            self._tool_tokens += 1
            if self._tool_tokens > 32768:
                return True
        if self._phase == "args":
            block = self._arg_tokens
            block.append(int(token))
            if len(block) == 1024:
                for period in range(1, 65):
                    if block[period] == block[0] and block[period:] == block[:-period]:
                        return True
                del block[:512]
        if self._calls and self.state == "content" and not events and piece.isspace():
            self._separator += 1
            if self._separator >= 256:
                return True
        else:
            self._separator = 0
        for event in events:
            if event.kind != "tool_call":
                continue
            self._calls += 1
            if self._calls > 128:
                return True
            call = event.call.name, event.call.arguments
            self._repeats = self._repeats + 1 if call == self._last_call else 1
            self._last_call = call
            if self._repeats >= 8:
                return True
        return False

    # ---- helpers
    @staticmethod
    def _hold(text: str, tags: tuple[str, ...]) -> int:
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def _reset_call(self):
        self._call = self._started_call = self._phase = None
        self._name = ""
        self._argpieces = []
        self._arg_len = 0
        self._arg_sent = 0
        self._raw = ""
        self._json.reset()
        self._arg_tokens.clear()

    def _enter_call(self):
        self.state = "call"
        self._reset_call()
        self._phase = "name"
        self._raw = TOOL_CALLS

    def _abort_call(self, raw: str, out: list[Event]):
        if not self.stream_tools or self._started_call is None:
            if raw:
                out.append(Event("content", raw))
        self._reset_call()
        self.state = "content"
        self.lead = False

    def _begin_args(self, out: list[Event]):
        self._phase = "args"
        if self.stream_tools:
            self._started_call = self._call = ToolCall(name=self._name, arguments={})
            out.append(Event("tool_start", call=self._started_call))

    # ---- steps, each returns True when it changed state/buffer and the loop should go on
    def _step_content(self, final: bool, out: list[Event]) -> bool:
        if self.lead:
            stripped = self.buf.lstrip("\n")
            if not stripped:
                self.buf = ""
                return False
            self.buf, self.lead = stripped, False
        tags = (TOOL_CALLS, THINK_START, THINK_END) if self.thinking else (TOOL_CALLS,)
        hits = [(self.buf.find(t), t) for t in tags]
        hits = [(i, t) for i, t in hits if i >= 0]
        if hits:
            i, tag = min(hits)
            before = self.buf[:i]
            if tag == TOOL_CALLS:
                text = before.rstrip()
                if text:
                    out.append(Event("content", text))
            elif before:
                out.append(Event("content", before))
            self.buf = self.buf[i + len(tag):]
            if tag == TOOL_CALLS:
                self._enter_call()
            elif tag == THINK_START:
                self.state = "reasoning"
            return True
        if final:
            j = len(self.buf)
        else:
            j = len(self.buf)
            while j > 0 and self.buf[j - 1].isspace():
                j -= 1
            keep = self._hold(self.buf[:j], tags)
            j -= keep
            if keep:
                while j > 0 and self.buf[j - 1].isspace():
                    j -= 1
        if j > 0:
            out.append(Event("content", self.buf[:j]))
            self.buf = self.buf[j:]
        return False

    def _step_reasoning(self, final: bool, out: list[Event]) -> bool:
        tags = (THINK_END, TOOL_CALLS, THINK_START)
        hits = [(self.buf.find(t), t) for t in tags]
        hits = [(i, t) for i, t in hits if i >= 0]
        if hits:
            i, tag = min(hits)
            if i:
                out.append(Event("reasoning", self.buf[:i]))
            self.buf = self.buf[i + len(tag):]
            if tag == THINK_END:
                self.state, self.lead = "content", True
            elif tag == TOOL_CALLS:
                self._enter_call()
            return True
        keep = 0 if final else self._hold(self.buf, tags)
        j = len(self.buf) - keep
        if j > 0:
            out.append(Event("reasoning", self.buf[:j]))
            self.buf = self.buf[j:]
        return False

    def _step_call(self, final: bool, out: list[Event]) -> bool:
        while True:
            if self._phase == "name":
                args_at = self.buf.find(ARGS)
                brace_at = self.buf.find("{")
                if args_at >= 0 and (brace_at < 0 or args_at < brace_at):
                    self._name = self.buf[:args_at]
                    self._raw = TOOL_CALLS + self._name + ARGS
                    self.buf = self.buf[args_at + len(ARGS):]
                    self._begin_args(out)
                    continue
                if brace_at >= 0:                       # malformed call missing [ARGS]: name{json}
                    self._name = self.buf[:brace_at]
                    self._raw = TOOL_CALLS + self._name
                    self.buf = self.buf[brace_at:]
                    self._begin_args(out)
                    continue
                if final:
                    raw = self._raw + self.buf
                    self.buf = ""
                    self._abort_call(raw, out)
                    return False
                return False
            # args phase
            new = self.buf
            if new:
                self._argpieces.append(new)
                self._arg_len += len(new)
                self.buf = ""
            status, end = self._json.feed(new, final=final)
            if status == "incomplete":
                if self.stream_tools and new:
                    self._arg_sent = self._arg_len
                    out.append(Event("tool_args", new, call=self._call))
                return False
            if status == "invalid":
                if final or not self._arg_len:
                    raw = self._raw + "".join(self._argpieces)
                    self._abort_call(raw, out)
                    return False
                return False
            # complete JSON value
            full = "".join(self._argpieces)
            text, leftover = full[:end], full[end:]
            if self.stream_tools and end > self._arg_sent:
                piece = full[self._arg_sent:end]
                self._arg_sent = end
                out.append(Event("tool_args", piece, call=self._call))
            try:
                arguments = json.loads(text)
            except ValueError:
                raw = self._raw + text
                self._reset_call()
                self.state, self.lead = "content", False
                self.buf = leftover + self.buf
                if not self.stream_tools:
                    out.append(Event("content", raw))
                return True
            if self._started_call is not None:
                call = ToolCall(name=self._name, arguments=arguments, id=self._started_call.id)
            else:
                call = ToolCall(name=self._name, arguments=arguments)
            out.append(Event("tool_call", call=call))
            self._reset_call()
            self.state, self.lead = "content", True
            self.buf = leftover + self.buf
            return True

    # ---- public API
    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                progressed = self._step_reasoning(final, out)
            elif self.state == "content":
                progressed = self._step_content(final, out)
            else:
                progressed = self._step_call(final, out)
            if not progressed:
                return out

    def finish(self, capped: bool = False) -> list[Event]:
        if capped and self.state == "call":
            self._reset_call()
            self.state, self.lead = "content", False
            self.buf = ""
            return []
        out = self.feed("", final=True)
        if self.state == "reasoning":
            if self.buf:
                out.append(Event("reasoning", self.buf))
                self.buf = ""
        elif self.state == "content":
            if self.buf:
                out.append(Event("content", self.buf))
                self.buf = ""
        else:
            if self._phase == "args":
                raw = self._raw + "".join(self._argpieces)
            else:
                raw = self._raw + self.buf
            self._abort_call(raw, out)
        return out


class Mistral5(Dialect):
    name = "mistral5"
    stop_texts = ("</s>",)
    reasoning_close = THINK_END
    image_pad = "[IMG]"
    image_start = ""
    image_break = "[IMG_BREAK]"
    image_end = "[IMG_END]"
    video_pad = ""
    video_marker = ""
    in_engine_vision = True
    effort_turn = ""
    nothink_lead = ""
    forced_call_ends_reply = False
    stream_tool_args = False
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True,
            "supports_reasoning_effort": True, "supports_system_role": True,
            "supports_preserve_reasoning": True}

    def template(self, source=None):
        return Mistral5Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def effort_level(self, level):
        return effort_value(level)

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if "preserve_reasoning" in out:
            out["preserve_thinking"] = out.pop("preserve_reasoning")
        if out.get("enable_thinking") is False and not out.get("reasoning_effort"):
            out["reasoning_effort"] = "low"
        return out

    def literal_tags(self, controls):
        tags = dict(frontend.literal_tags(controls))
        mark = 0xF0F20
        for tag in MISTRAL_LITERAL_TAGS:
            if tag not in tags:
                tags[tag] = chr(mark)
                mark += 1
        return dict(sorted(tags.items(), key=lambda t: -len(t[0])))

    def video_text(self, times, rows):
        return ""

    def forced_opening(self, name):
        return TOOL_CALLS + (f"{name}{ARGS}" if name else "")


Mistral5OutputParser = Mistral5Parser
OutputParser = Mistral5Parser
