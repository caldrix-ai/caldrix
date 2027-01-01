# HTTP API

`caldrix serve` speaks the OpenAI Chat Completions and Completions APIs on `http://localhost:8425`, with
no API key, and serves one model; on an image pipeline it serves the Images API's generations endpoint
instead ([`POST /v1/images/generations`](#post-v1imagesgenerations)), and on a Whistle file the Audio API's transcriptions
endpoint ([`POST /v1/audio/transcriptions`](#post-v1audiotranscriptions)). Generation is greedy unless a request, or the server's flags, asks for
[sampling](#sampling); a feature field the server does not implement is refused with a `400` that names
it, never ignored.

## Base URL

`http://localhost:8425/v1`; `--port` and `--host` change it ([serve.md](serve.md)). Any OpenAI client works
with its base URL set to it. There is no API key.

## `POST /v1/chat/completions`

Request and response shapes follow the OpenAI Chat Completions API.

```sh
curl http://localhost:8425/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 16}'
```

```text
{"choices":[{"finish_reason":"length","index":0,"message":{"content":"","reasoning_content":"Okay, the user is asking for the capital of France. I know","role":"assistant"}}],"created":1798703550,"id":"chatcmpl-1","model":"Qwen/Qwen3-0.6B","object":"chat.completion","usage":{"completion_tokens":16,"prompt_tokens":15,"total_tokens":31}}
```

This model reasons before it answers, and 16 tokens ran out inside its reasoning, so `content`, the answer, is empty
([Reasoning](#reasoning)).

- `model` must be the name the server answers to: for `caldrix serve qwen3-0.6b` that is the repo id,
  `Qwen/Qwen3-0.6B`; for a directory, its name; `--served-name` sets it. Any other name is a `400`.
- `messages` holds 1 to 256 messages and is rendered through the model's chat template. A model without a
  chat template (a base model such as SmolLM2-135M) refuses `messages`; use `/v1/completions`. When the
  model's chat template refuses a system message, the server puts the system text at the top of the first
  user message instead and says so once in its log; the response is unchanged.
- A message's `content` is a string or an array of parts in the OpenAI shape, `{"type": "text", "text": …}`
  and `{"type": "image_url", "image_url": {"url": …, "detail": …}}`; text parts are joined with a newline
  before the template. A part of another type or a malformed one is a `400` naming it
  (`messages[i].content[j]`). Image parts are taken only by a model with a vision tower (`smolvlm-256m`, on
  the `cpu`, `hip` (not on an RX 7900 XTX) and `metal` lanes, and in the browser on both tiers from caldrix.js 0.16.0, [serve.md](serve.md#a-vision-model); and a Qwen3.5 checkpoint served with `--vision` on the `cpu` lane, [serve.md](serve.md#qwen35-with---vision)); on a text model an image part is a `400` at `messages[i].content[j]`, "this model takes
  text only". Typing `<image>` into a text part is a `400` naming `image placeholder count`.
- An image URL must be `data:image/png;base64,…` or `data:image/jpeg;base64,…` (`image/jpg` is a spelling
  of it). The bytes must carry the signature of the type named. `image/gif` and remote URLs are refused;
  the server never fetches a URL. A WebP is refused by name, as a `data:image/webp` URL or as a WebP's
  bytes under another label: `WebP images are not accepted in this build; send a PNG or a JPEG`.
- `detail` is absent, `auto` or `high` (the image is split into tiles) or `low` (one tile). Any other value
  is a `400`.
- Image limits, each a `400` naming its number: 8 images a request (`param` `messages`); 4096 pixels on a
  decoded side, read from the header before the image is decoded; 8 MiB for an encoded image; and, on a
  Qwen3.5 server started with `--vision`, 1,024 patches an image after its resize unless the server was started
  with another `--vision-max-patches` (`param` the part's `image_url.url`; [serve.md](serve.md#qwen35-with---vision)).
  `prompt_tokens` counts every image token.
- A server whose model has a vision tower accepts a 32 MiB request body, on every route it serves, not only
  chat completions. Every other server keeps the 4 MiB limit and its `413`. A prompt too long for the
  context is refused before any image is decoded. At most 2 requests decode images at once, server-wide,
  and one request's images are processed one at a time; at most `--queue-depth` more wait, and one past
  that is a `429` (`the image decode queue is full`). An image request never reuses a held or prefix
  prompt row and is never captured by the replay ring.
- `max_tokens` (or `max_completion_tokens`) caps the reply, its [reasoning](#reasoning) included, at least `1`;
  without it, generation runs until the end-of-sequence token or until the context is full.
- `stop` takes one string or up to four, each 1 to 256 bytes, matched on the model's raw text, its reasoning included.
- `prompt` is refused here; send `messages`.

An image request on a vision server (SmolVLM-256M, `inferno-serve`, CPU lane; the base64 is cut here, and the
response is as the server sent it):

```text
{"max_tokens":16,"messages":[{"content":[{"image_url":{"detail":"low","url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABEwAAAK8CAIAAAB6…"},"type":"image_url"},{"text":"Describe this image in one sentence.","type":"text"}],"role":"user"}],"model":"smolvlm","return_token_ids":true}
```

```text
{"choices":[{"finish_reason":"stop","index":0,"message":{"content":" In this image we can see a few shapes and a square.","role":"assistant"},"token_ids":[533,451,2443,392,416,963,253,1443,6146,284,253,5222,30]}],"created":1794140541,"id":"chatcmpl-1","model":"smolvlm","object":"chat.completion","usage":{"completion_tokens":13,"prompt_tokens":82,"total_tokens":95}}
```

## Streaming

`"stream": true` sends server-sent events, a chunk as text is decoded, then `data: [DONE]`.
`"stream_options": {"include_usage": true}` adds a final usage chunk.

```sh
curl -N http://localhost:8425/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 512, "stream": true}'
```

```text
data: {"choices":[{"delta":{"reasoning_content":"Okay"},"finish_reason":null,"index":0}],"created":1798703574,"id":"chatcmpl-4","model":"Qwen/Qwen3-0.6B","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"reasoning_content":","},"finish_reason":null,"index":0}],"created":1798703574,"id":"chatcmpl-4","model":"Qwen/Qwen3-0.6B","object":"chat.completion.chunk"}

…

data: {"choices":[{"delta":{"reasoning_content":".\n"},"finish_reason":null,"index":0}],"created":1798703574,"id":"chatcmpl-4","model":"Qwen/Qwen3-0.6B","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{"content":"The"},"finish_reason":null,"index":0}],"created":1798703574,"id":"chatcmpl-4","model":"Qwen/Qwen3-0.6B","object":"chat.completion.chunk"}

…

data: {"choices":[{"delta":{"content":"."},"finish_reason":null,"index":0}],"created":1798703574,"id":"chatcmpl-4","model":"Qwen/Qwen3-0.6B","object":"chat.completion.chunk"}

data: {"choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":1798703574,"id":"chatcmpl-4","model":"Qwen/Qwen3-0.6B","object":"chat.completion.chunk"}

data: [DONE]
```

The stream is cut here at each `…`; the events shown are as the server sent them. A delta carries
[`reasoning_content`](#reasoning) or `content`, never both, and the reasoning comes first. With `"return_token_ids": true`
a token's id is on the chunk that carries its text, and the ids of tokens that gave no text (the reasoning's marks, for
example) are on the next chunk written, which with tools may be a call's, or on the final one. Without tools, an answer
token with empty text still gets a chunk of its own, with `"content": ""`.

## Reasoning

In a chat on a model that writes its reasoning between `<think>` and `</think>`, the reply's reasoning is split from its
answer: `content` holds the answer alone, and `reasoning_content`, beside it, what the model wrote as reasoning first.
The two marks and the white space directly after each are in neither. A reply the server does not split (the cases are
below) keeps its text whole in `content`. The request above with `"max_tokens": 512`, room for the answer to finish:

```text
{"choices":[{"finish_reason":"stop","index":0,"message":{"content":"The capital of France is **Paris**.","reasoning_content":"Okay, the user is asking for the capital of France. I know that France's capital is Paris. But I should make sure I'm not mixing up any other cities. Let me think... Yes, Paris is the capital. I don't recall any other major cities having that status. Maybe the user is a student or someone who's learning about geography, so providing the correct answer is important. I should also mention that Paris is known for its history and culture to add context. No need to add extra information unless necessary. Just confirm the capital once and state it clearly.\n","role":"assistant"}}],"created":1798703553,"id":"chatcmpl-2","model":"Qwen/Qwen3-0.6B","object":"chat.completion","usage":{"completion_tokens":129,"prompt_tokens":15,"total_tokens":144}}
```

- **When a reply is split.** Its reasoning is what stands before the first `</think>`, when the model's chat template
  ends the prompt with `<think>`, or when `<think>` is the first thing the model writes, white space aside. Any other
  reply is all `content`, and has no `reasoning_content` field. A model that marks its reasoning another way is not split,
  nor is Needle 3, nor a chat the tool constraint holds to a call from its first token (below).
- **A reply cut inside its reasoning**, by `max_tokens` as in the first example on this page, has `"content": ""`: all it
  wrote is in `reasoning_content`. Reasoning counts toward `max_tokens`, and `usage` and `token_ids` count and list every
  generated token, the reasoning and its marks included.
- **`stop`** is matched on the model's raw text, before the split, so a stop string can end a reply inside its reasoning.
- **With tools**, a call written inside the reasoning is not a call: it stays in `reasoning_content`. The
  [tool constraint](#tools), where it is on, holds the reasoning too: a call opening written there on a model that writes
  its calls as JSON between tags is completed as a well-formed call, and is still not a call. A call whose opening
  shares one token with `</think>` is not read either: the constraint does not let the model write one, and without the
  constraint the block stays in `content` and `tool_call_errors` names it.
- **The next turn.** Send back `content` alone. A message's `reasoning_content` or `reasoning` is accepted and dropped.
- `/v1/completions` renders no template, and its text is never split.

**Switching it off.** `"reasoning_effort": "none"` asks the model's chat template for an answer without reasoning. The
same request with it:

```sh
curl http://localhost:8425/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 512, "reasoning_effort": "none"}'
```

```text
{"choices":[{"finish_reason":"stop","index":0,"message":{"content":"The capital of France is **Paris**.","role":"assistant"}}],"created":1798703573,"id":"chatcmpl-3","model":"Qwen/Qwen3-0.6B","object":"chat.completion","usage":{"completion_tokens":9,"prompt_tokens":19,"total_tokens":28}}
```

- `reasoning_effort` absent or `null` leaves the template's default. Any other value is a `400`: `reasoning_effort must be
  absent, null or "none": this server has no reasoning levels`. On `/v1/completions` even `"none"` is a `400`
  (`reasoning_effort: only a chat takes it`).
- `"chat_template_kwargs": {"enable_thinking": …}` sets the same switch: `false` is off, `true` asks for reasoning, and
  `null` or absent leaves the default. Another type is a `400`
  (`chat_template_kwargs.enable_thinking must be a boolean`), and so is `true` beside `"reasoning_effort": "none"`. The
  other keys of `chat_template_kwargs` are ignored, and so is the whole field on `/v1/completions`.
- **Where the switch has no effect** the request succeeds and is answered as with the switch unset: a chat template that
  does not read it, a model that takes images, Gemma 4, Raon-1-mini and Needle 3 ([models.md](models.md)). A reply that
  still holds reasoning is split by the rule above, except Needle 3's, which is never split.
- A chat whose answer the tool constraint holds from its first token has no room to reason: one with `tool_choice`
  `"required"` or a named function, or, on a model that writes its calls as bare JSON, any chat with tools unless
  `tool_choice` is `"none"`. It is rendered with thinking off whatever the request says (where the switch has no effect,
  as above, the prompt does not change), and its reply is all `content` and calls either way.

## Tools

A chat request may carry OpenAI's `tools`: the model's own chat template writes them into the prompt, and
the answer is read for calls in the form that template writes them.

```sh
curl http://localhost:8425/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "messages": [{"role": "user", "content": "What is the weather in Paris?"}], "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city'"'"'s name"}}, "required": ["city"]}}}]}'
```

One run of `caldrix serve Qwen/Qwen2.5-0.5B-Instruct --backend cpu` answered (as the server sent it):

```text
{"choices":[{"finish_reason":"tool_calls","index":0,"message":{"content":null,"role":"assistant","tool_calls":[{"function":{"arguments":"{\"city\": \"Paris\"}","name":"get_weather"},"id":"call_0","type":"function"}]}}],"created":1797577907,"id":"chatcmpl-1","model":"Qwen/Qwen2.5-0.5B-Instruct","object":"chat.completion","usage":{"completion_tokens":19,"prompt_tokens":180,"total_tokens":199}}
```

- `tools` is an array of up to 64 functions, `{"type": "function", "function": {"name", "description",
  "parameters"}}`; each tool's keys reach the template in the order they were sent. `strict` may be absent,
  `null`, `false` or `true`: it asks for what `tool_constraint` does by default on a model that writes its calls
  as JSON (see below), and is refused on one that writes function blocks. `strict: true` with
  `"tool_constraint": false` is a `400` (`tools[0].function.strict: true cannot be used with
  "tool_constraint": false`). A bad list is a `400` at `tools` naming the place, for example
  `tools[1].name: "a" is declared twice`.
- A model whose chat template takes no tools refuses them with a `400` at `tools`:
  `tools: this model's chat template has no tool support`, or `tools: this model's tool call format is not
  supported yet: …` when the template writes a call in a form the server cannot read. A request without
  tools is served as before.
- `tool_choice`: absent, `null` or `"auto"` reads the answer for calls; `"none"` writes the tools into the
  prompt, reads nothing and holds the answer to nothing. `"required"` makes the answer start inside a call
  to one of the tools; `{"type": "function", "function": {"name": "get_weather"}}` makes it start inside a
  call to that tool, and the rest of the answer may call only it (a name that is not a declared tool is a
  `400`: `tool_choice names "N", which is not a declared tool`). Any `tool_choice` but `"none"` without
  tools is a `400` (`tool_choice needs tools`).
- `tool_constraint`: `true` holds the answer to the tools (the tool constraint, below), and so does leaving it
  absent or `null` on a model that writes its calls as JSON; a model that writes them as function blocks is not
  held then, and refuses `true`. `false` reads the answer for calls without holding it to anything, and then
  `"required"` and a named function are a `400` (`tool_choice "required" needs the tool constraint`, `tool_choice naming a tool needs
  the tool constraint`). It must be a boolean, and needs tools (`tool_constraint needs tools`).
- `parallel_tool_calls` may be absent, `null` or `true`; an answer may hold several calls.
- A conversation's later turns send the earlier calls back: an assistant message with `tool_calls` (each
  `{"id", "type": "function", "function": {"name", "arguments"}}`, `arguments` the JSON text of an object)
  and `content` `null` or absent, then a `{"role": "tool", "tool_call_id", "content"}` message with the
  result.
- Refused with tools, for now: `stop` while calls are read (a `400` at `stop`: `stop cannot be used with
  tools yet`; with `tool_choice` `"none"` it is accepted); tools on `/v1/completions` (`tools is a
  /v1/chat/completions field`); and tools on a server whose model takes images (`tools are not supported
  on a model that takes images yet`).

The answer's `message` carries the text outside the calls as `content` (`null` when the answer is only
calls), any [reasoning](#reasoning) as `reasoning_content`, and the calls as `tool_calls`, each
`{"id": "call_0", "type": "function", "function": {"name",
"arguments"}}`, `arguments` the call's object as JSON text, its keys in the model's order. `finish_reason`
is `tool_calls` when at least one call was read and the answer did not end by `max_tokens` (then it stays
`length`). A block that looked like a call and was not one (a tool that was not declared, arguments that
are not an object, a block left open) stays in `content`, and the choice's `tool_call_errors` names it,
for example `tool call 1 was left as text: "rm_rf" is not a declared tool`; the field is present only
when it names something. 

**The tool constraint.** With tools and `tool_choice` `"auto"`, `"required"` or a named function, each
generated token on a model that writes its calls as JSON is picked only among those that keep the answer
readable: a call, once its opening is written, is a JSON object naming a declared tool with arguments that match that tool's `parameters`,
followed by the closing; the text around calls is free. The constraint reads a subset of JSON Schema; a
tool whose `parameters` falls outside it is a `400` at `tools`, for example `tools: tool "r" cannot be held
to its parameters: unsupported schema keyword "$ref"; "tool_constraint": false runs it unconstrained`.
`parameters` absent or `{}` is read as an object with any keys. It does not hold what `max_tokens` cuts (a
call cut by the limit stays in `content` and the finish is `length`), nor a call past 64 KiB, which is left
as text. The constraint runs on the single-stream engine: a server started with batching refuses it with a
`400` at `tools` (`tools: the tool constraint runs on the single-stream engine and this server is batched;
send "tool_constraint": false, or serve with --max-batch 1`). The first constrained request after a model
loads also reads its vocabulary once, which adds to that request's time.

**Function blocks.** Some models write a call as
`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`. The server reads it, each
value by the type the tool's `parameters` declare (a value that is not of that type leaves the block in
`content`, named in `tool_call_errors`), and answers the same `tool_calls`. The constraint does not read this
form, so such a model always runs unheld: check a call's arguments before acting on it. A request that needs the
constraint is a `400`: for `"tool_constraint": true`, `tools: this model writes its calls as function blocks, which
the tool constraint does not read; leave "tool_constraint" unset or false to run it unconstrained`; for
`"required"` or a named function, `tools: this model writes its calls as function blocks, which the tool
constraint does not read; a call cannot be forced on it, so use "tool_choice": "auto"`; for `strict: true`,
`tools[0].function.strict: this model writes its calls as function blocks, which the tool constraint does not
read; drop strict`. One request each to `caldrix serve` on the `cpu` lane, over a Qwen3.5 0.8B Q6_K file and an
NVIDIA-Nemotron-3-Nano-4B Q4_K_M file with one tool, came back with the call in `tool_calls` (both
ran before the server split [reasoning](#reasoning): the Nemotron answer's `content` held its reasoning and a bare
`</think>` before the call); that is not a rate of
correct calls, and no other model's function block has been read from a real answer.

Streaming, text arrives in content deltas as without tools; each call arrives whole in one chunk,
`{"delta": {"tool_calls": [{"index": 0, "id", "type": "function", "function": {"name", "arguments"}}]}}`,
`index` counting calls from 0; the final chunk carries `finish_reason` and `tool_call_errors`. With
`"return_token_ids": true` a call's chunk carries its tokens' ids, so the stream's ids are every generated
token's; a non-streaming answer's `token_ids` lists them all in order.

## `POST /v1/completions`

The OpenAI Completions API. `prompt` is a string or an array of token ids; `messages` is refused here.

```sh
curl http://localhost:8425/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "prompt": "The capital of France is", "max_tokens": 8}'
```

```text
{"choices":[{"finish_reason":"length","index":0,"text":" Paris. The capital of Italy is Rome"}],"created":1792079069,"id":"cmpl-3","model":"Qwen/Qwen3-0.6B","object":"text_completion","usage":{"completion_tokens":8,"prompt_tokens":5,"total_tokens":13}}
```

`"ignore_eos": true` treats the end-of-sequence token as an ordinary token, so generation runs on to
`max_tokens` unless a `stop` sequence ends it. `model`, `max_tokens`, `stop` and streaming are as for chat.

## Fields on both endpoints

- `"return_token_ids": true` adds each generated token's id to the response (`token_ids` on a choice, or on
  each streamed chunk). It defaults to `false`.
- `seed` and `user` are accepted, and so is any field this page does not name.

### Speculative decoding

A server started with `--speculate draft|ngram|auto` decodes single-stream with a proposer and verifies its
guesses against the loaded model; greedy output is the same tokens plain decoding gives. The flags:

- `--speculate off|draft|ngram|auto` (default `off`); `--draft <dir>` names the draft model;
  `--draft-tokens <1..=8>` fixes the draft length (absent: tuned live); `--ngram <min>:<max>` sets the
  lookup's suffix lengths (default `2:4`); `--speculation-memory <path>` keeps the tuner's state between runs.
- An explicit mode is refused at start by name when the server is batched (`restart with --max-batch 1`), on a
  backend that cannot verify a draft (`cpu`, `hip`, `metal` and `nvidia` can), or with `--weight-budget`; `auto` turns itself off with a note.
- With `hip` on an RX 7900 XTX the explicit modes are accepted only for a dense Llama-family or Qwen3 model: any other,
  one whose weights stay quantized among them, is refused before it loads. This is built and has not yet run on a card,
  and `auto` always turns itself off there.
- Under `auto`, a draft that fails to load gives way to n-gram lookup with a note, and `--speculation-memory`
  is then neither read nor written, since it holds the draft's state.
- A sampled request carrying a seed (its own `seed`, or the server's `--seed`) and a request decoded under a
  constraint mask run without speculation.

When a request speculated, its `usage` gains `"speculative": {"proposed": <n>, "accepted": <n>}`, the draft
tokens proposed and accepted. No speed is claimed here.

## `POST /v1/images/generations`

A server started on an image pipeline (`caldrix serve` on a directory holding `model_index.json`;
[serve.md](serve.md#an-image-pipeline)), or on dflow_2b ([below](#dflow_2b)), serves this
endpoint, `GET /v1/models` and `/healthz` instead of the text endpoints, which answer `400` naming it.
It makes one PNG from a prompt with FLUX.2 klein 4B on the CPU lane or, on a Mac, the Metal lane. On the
Metal lane this endpoint has answered one request at 256×256, once, on one Apple M1 Max, and its image was
byte for byte the one `caldrix run` wrote there ([run.md](run.md#generating-an-image)); more than one
request, requests at once, another Apple chip and a Mac with less memory have not been run. The request follows the OpenAI
Images API's generations shape:

```sh
curl http://localhost:8425/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "FLUX.2-klein-4B", "prompt": "A watercolor of a lighthouse at dawn", "size": "256x256", "seed": 0}'
```

The answer carries the PNG inline, base64-encoded:

```text
{"created": <unix seconds>, "data": [{"b64_json": "<the PNG, base64>"}]}
```

| Field | Accepted |
| --- | --- |
| `model` | required: the name the server answers to |
| `prompt` | required: a non-empty string, at most 512 tokens after the pipeline's chat rendering (refused, never truncated) |
| `n` | absent, `null` or `1` |
| `size` | `"<W>x<H>"`, each side a multiple of 16 and at most 4096, and `(W/16)·(H/16)` at most 4096 (`"1024x1024"` is the largest square); default `"1024x1024"`; refused, never rounded |
| `response_format` | absent, `null` or `"b64_json"`; `"url"` is refused: the image is returned inline, never hosted |
| `seed` | an integer from `0` to `18446744073709551615`; the same seed, prompt and size give the same PNG on this machine and build (tested on a reduced pipeline, and on the full pipeline at 256×256 once on one Apple M1 Max, this endpoint against `caldrix run`); drawn fresh when absent |

Any other field is refused by name, and every refusal is a `400` naming the field as `param`, before the
request is queued. One request is generated at a time; the queue in front of it holds `--queue-depth`
requests and answers `429` past it, and a stopped worker answers `503`; a queued request whose client
has gone is skipped, not generated. The server logs each request's size, seed and prompt token count,
and a failure's reason, never the prompt.

What has run, at the desk on the CPU lane (x86-64-v3): a 256×256 image in bf16 compared step by step
with the PyTorch reference (each step nearer the reference's same step, and the image nearer it than
each of five deliberately broken runs), and a 512×512 image made with no reference; on the CPU lane the
default 1024×1024 has not been run end to end. On the Metal lane the same comparison held at 256×256 on one
Apple M1 Max, outside this endpoint, and on that Mac `caldrix run` made a 512×512 and a default 1024×1024
image, each once, with no reference at those sizes, so neither was compared with anything. No image quality or
speed is claimed on either lane. The prompt is padded
to 512 tokens and its padding is encoded differently from the reference's, so an image from a prompt
differs from the reference's more than one from the reference's own prompt encoding does.

### dflow_2b

A server started on dflow_2b (`caldrix serve dflow-2b` or a dflow_2b directory;
[serve.md](serve.md#dflow_2b)) serves the same endpoint on the `cpu` lane, with two more fields and its own limits:

```sh
curl http://localhost:8425/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "dflow-2b", "prompt": "a red bicycle leaning against a white wall", "size": "256x256", "steps": 4, "seed": 11}'
```

| Field | Accepted |
| --- | --- |
| `model`, `n`, `response_format` | as above |
| `prompt` | required: a non-empty string, at most 6,144 tokens (refused, never truncated) |
| `size` | `"<W>x<H>"`, each side a multiple of 16 and at most 4096, and `(W/16)·(H/16)` at most 4096 (`"1024x1024"` is the largest square); absent or `null`, the lane's default, `"512x512"`; refused, never rounded |
| `steps` | an integer from 1 to 1000; absent, 50 |
| `guidance` | a number from 0 to 30; absent, 2.5 |
| `seed` | as above: the same seed, prompt, size, steps and guidance give the same PNG on this machine and build (tested on a tiny generated model: this endpoint's PNG and `caldrix run`'s are each the library driver's for the same request); drawn fresh when absent |

Any other field is refused by name, each refusal a `400` naming the field as `param`, before the request is
queued; `steps` and `guidance` are refused by name on a FLUX.2 klein server, whose preset fixes them. The answer
carries, beside klein's two keys, what the request ran:

```text
{"created": <unix seconds>, "data": [{"b64_json": "<the PNG, base64>"}], "size": "<W>x<H>", "default_size": <true when the body named no size>, "steps": <N>, "guidance": <G>, "weights": "<bf16 or int8>", "seed": <N>}
```

`weights` is the server's own choice (`--weights bf16|int8`, `bf16` when absent; `int8` reads the denoiser's 8-bit
weights, [run.md](run.md#generating-an-image-with-dflow_2b)), not a request field: a body
naming it is refused as any other unknown field. The log line adds each request's steps and guidance to klein's facts, never the prompt. Each request loads and
releases every stage. A request whose client goes while it is being generated is stopped after the step it is on
(a step itself is not cut short) and the server takes the next request. Two requests have been sent to this endpoint on the real weights, at 256×256 and four steps, and none at the defaults ([run.md](run.md#generating-an-image-with-dflow_2b)
says what has run); no image quality or speed is claimed.

## `POST /v1/audio/transcriptions`

A server started on a Whistle file, by its Hub reference (`caldrix serve Cactus-Compute/whistle`) or its path
(`caldrix serve ./whistle.cact`; [serve.md](serve.md#transcription)), serves this endpoint, `GET /v1/models` and `/healthz`. A `POST` to `/v1/chat/completions`,
`/v1/completions`, `/v1/images/generations`, `/v1/audio/speech` or `/v1/audio/translations` answers `400` naming this
endpoint, which turns one clip into text on the CPU lane. The request is OpenAI's multipart form:

```sh
curl http://127.0.0.1:8425/v1/audio/transcriptions \
  -F model=Cactus-Compute/whistle \
  -F response_format=verbose_json \
  -F file=@clip.wav
```

```text
{"duration":<seconds>,"language":"<two-letter tag>","task":"transcribe","text":"<the transcript>"}
```

| Field | Accepted |
| --- | --- |
| `file` | required: a mono 16 kHz WAV file, 16-bit PCM or 32-bit float, of 400 samples to 30 seconds, at most 2,968,576 bytes; its file name and content type are not read |
| `model` | required: the name the server answers to: the repo id for a bare Hub reference, the reference itself for one that names the file, the file's name for a path, or `--served-name` |
| `response_format` | `json` (the default), `text` or `verbose_json` |
| `temperature` | `0`: the model is greedy |

`json` answers `{"text": ...}` and `text` the transcript alone, as `text/plain; charset=utf-8`. Every `200` has the header
`x-inferno-finish`: `stop`, or `length` when the model's context filled before the text ended; and
`x-content-type-options: nosniff`. The transcript is sent as the model
wrote it, so strip control characters before printing it to a terminal.

Every other field is refused by name with a `400`, never ignored. A field other than `file` holds at most 256 bytes, none may be
given twice, and the whole body is at most 4 MiB. Keep each part's headers, and anything before
the first part, well under 16,384 bytes: a form that passes that can be refused.

The differences from OpenAI's endpoint:

- `language` is refused: the model picks the language itself. `prompt`, `timestamp_granularities[]`, `stream`, `include[]` and
  `chunking_strategy` are refused too: there are no timestamps and no streaming.
- WAV alone is read, in the one form above.
- `srt`, `vtt` and every other `response_format` are refused.
- `verbose_json`'s `language` is a two-letter tag (`en`), not a language's English name, and there is no `segments` or
  `words`.
- `/v1/audio/translations` answers `400`.

| Status | When |
| --- | --- |
| `400` | a body that is not a multipart form, a field that is missing, unknown, refused, over its limit or given twice, another model's name, or a clip the server does not read |
| `408` | no byte of the upload arrived for 30 seconds, or the upload had not ended 300 seconds after the server began to read it; the connection is closed |
| `413` | the body is over 4 MiB |
| `429` | the request queue is full |
| `500` | the engine failed on this clip; the reason is in the server's log alone, and the model is loaded again before the next clip |
| `503` | the model did not load again after a failure |

What has run is in [serve.md](serve.md#transcription).

## `GET /v1/models`

The one model this server serves:

```sh
curl http://localhost:8425/v1/models
```

```text
{"data":[{"id":"Qwen/Qwen3-0.6B","object":"model","owned_by":"inferno"}],"object":"list"}
```

## `GET /healthz`, `GET /metrics`, `GET /debug/requests`

`/healthz` answers `ok` (so does `/health`). `/metrics` is Prometheus text. `/debug/requests` is the
telemetry of the most recent requests, as JSON; it carries token counts, never text. A request is
in it by the time its response ends: its record is written before the last chunk of the reply.

## Sampling

Six fields are honoured on both endpoints. Each overrides the server's default for that request when it
is present; absent or `null` inherits the default, which is greedy unless `caldrix serve` was started
with the matching flag ([serve.md](serve.md#flags)). The knobs compose: a request's `temperature: 0`
against a server started with `--repetition-penalty 1.2` keeps the penalty.

| Field | Accepted | Default |
| --- | --- | --- |
| `temperature` | a finite number `>= 0`; `0` is greedy | `0` |
| `top_k` | an integer `>= 0`; `0`, `-1` or `null` keeps every token | `0` |
| `top_p` | `0 < top_p <= 1`; `1` keeps every token | `1` |
| `min_p` | `0 <= min_p <= 1`; `0` is off | `0` |
| `repetition_penalty` | a finite number `> 0`; `1` is off | `1` |
| `seed` | a non-negative integer; `-1` or `null` draws a fresh seed | fresh entropy per request |

A value of the wrong type or out of range is a `400` naming the field:

```sh
curl http://localhost:8425/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "hi"}], "top_p": 2}'
```

```text
{"error":{"code":null,"message":"must be 0 < p <= 1, got 2","param":"top_p","type":"invalid_request_error"}}
```

The knobs apply in the order [run.md](run.md#sampling) gives: the penalty, then top-k, top-p and min-p,
then the temperature and one random draw. Where the token is picked depends on the lane. On the AMD lane
with batching on (`--max-batch 8`, its default there, for `caldrix run` as for `caldrix serve`), the GPU
picks each sampled token. It keeps every token tied with (or within rounding of) the last one a top-k
or top-p cut keeps, walks the candidates in vocabulary order for the draw, and adds in 32-bit floats,
so the same seed can give a different reply than a pick on the CPU. `--sampler host` moves that pick
back to the CPU ([serve.md](serve.md#flags)). Every other lane, and `--max-batch 1`, always picks on
the CPU, most likely token first, exactly as described in [run.md](run.md#sampling).

The record of a sampled request in `/debug/requests` carries its settings and the seed it used, so a
reply can be reproduced on the same machine and build, with the same `--sampler`.

## `POST /v1/systemone`

Typed decisions about a `state`, in the System One format: each question is a `choice`, a `score` or a
`noul` (yes or no), and each answer comes with a probability for every allowed answer. No text is
generated. Each question becomes one prompt through the model's chat template, with thinking turned
off, and its answer is read from the model's next-token logits over one label per option: `A` to `Z` for
`choice` and `score`, `Yes` and `No` for `noul`. The probabilities are a softmax over those labels alone.

```sh
curl http://localhost:8425/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "state": "Customer message: I was charged twice for my order last week and I want one of the payments back.", "questions": {"team": {"type": "choice", "instructions": "Which team should handle this message?", "criteria": {"billing": "payments, refunds and invoices", "shipping": "deliveries, tracking and lost parcels", "technical": "bugs, crashes and login problems"}}, "angry": {"type": "noul", "instructions": "Is the customer angry?"}, "urgency": {"type": "score", "instructions": "How urgent is the message?", "criteria": ["not urgent", "somewhat urgent", "very urgent"]}}}'
```

```text
{"model":"Qwen/Qwen3-0.6B","answers":{"team":{"type":"choice","choice":"billing","probabilities":{"billing":0.9976708292961121,"shipping":0.0021615091245621443,"technical":0.00016766643966548145},"confidence":0.9965062439441681},"angry":{"type":"noul","noul":0.981803297996521},"urgency":{"type":"score","score":0.10968978330492973,"legend":{"0":"not urgent","1":"somewhat urgent","2":"very urgent"},"probabilities":{"0":0.9140376448631287,"1":0.06223498284816742,"2":0.023727400228381157},"confidence":0.8354653250426054}},"usage":{"input_tokens":204,"output_tokens":0}}
```

Answers are read zero-shot from the loaded chat model and are only as good as that model. The answers
above are this small model's own. A trained decision model answers in its own format instead
([the decider reading](#the-decider-reading)).

The request:

- `model` is the served name, as for chat. `state` is a string, an object or an array.
- `questions` maps 1 to 64 names to questions; answers come back under the same names, in the same
  order.
- `choice`: `criteria` maps 1 to 26 option names to a description (a string, an object, an array or
  `null`); the option order sets the labels `A`, `B`, ….
- `score`: `criteria` is an array of 1 to 26 levels (each a string, an object or an array).
- `noul`: `criteria` is optional, `{"true": …, "false": …}`, each a string, an object, an array or `null`.
- `instructions` is optional on every question: a string, an object, an array or `null`.
- An object or array in `state`, `instructions`, a description or a level is written into the prompt as
  compact JSON: keys in the order received, no space after `,` or `:`. A server that writes it with
  spaces sends the model a different prompt, so its probabilities can differ from these. Numbers are
  written in one canonical form, not as the request spelled them: an integer exactly, at any size; any number
  with a `.`, `e` or `E` as the shortest decimal that reads back to the same 64-bit float, positional for
  exponents from -4 to 15 and otherwise with a signed exponent of at least two digits (`0.00001` is written
  `1e-05`, `1e16` is written `1e+16`); a whole number written this way keeps its fractional part (`2.0`,
  never `2`).

The response:

- `choice`: the chosen option, its `probabilities` by option name and a `confidence`,
  `max(0, (p_best - 1/n) / (1 - 1/n))` (`1` with one option).
- `score`: the expected level `score` (the sum of `i * p_i`), the `legend`, the `probabilities` by level
  index and a `confidence` from the spread around the most likely level (`1` with one level). The `legend`
  echoes each level as the request gave it, and a number inside a level keeps the request's digits:
  `1.50` is echoed `1.50` and `1e-05` is echoed `1e-05`, not `1.5` and `1e-5` as a 64-bit float would
  write them, and an integer is exact at any size.
- `noul`: the probability of yes.
- An exact tie takes the first option. `usage.input_tokens` is the sum of every question's prompt tokens;
  `output_tokens` is `0`.

Refusals are `400`s, each naming the field in `param`: an unknown field at any level, a duplicate key, more
questions, options or levels than the limits above, `assets`, `images`, `chat_template_kwargs`, a question
of `"type": "box"` and a question whose prompt does not fit the context. Three refusals are about the
server or model, not a field, and carry `"param": null`: a model whose tokenizer does not give every label
one token of its own inside the model's vocabulary (the message names the label), a model with no chat
template (`the model has no chat template; /v1/systemone needs one`), and a server started with
`--max-batch` above `1` (`/v1/systemone needs --max-batch 1`), since the route needs the single-stream
engine; `--max-batch 1` is the default everywhere except the AMD lane. Every question is checked before
any is run.

```sh
curl http://localhost:8425/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "state": "s", "questions": {"q": {"type": "box", "criteria": {}}}}'
```

```text
{"error":{"code":null,"message":"box questions are not supported by this server","param":"questions.q.type","type":"invalid_request_error"}}
```

The questions then run one at a time, in order, each through the server's request queue, so other
requests can run between them. A full queue answers `429` (`the request queue is full`) for the whole
request, even when earlier questions of it have already run; their work is discarded and no answer is
returned. `503` (`the engine is unavailable`) means the engine has stopped, and `500` means the engine
failed on a question or gave no usable reading for it.

### The decider reading

A model directory that holds a `decider_config.json` beside its weights is a decider, a model trained to
answer these questions, and `/v1/systemone` reads it in its own trained format instead of the zero-shot one.
`caldrix` fetches the file with the model when the repository has one, as `decider-0.8b`'s does
([models.md](models.md)). The file is read once, when the model loads, and checked strictly: an unknown key,
a missing `temperature` or `neutralize_none`, or a form this release does not build (`neutralize_none:
true`, `schema_first: true`, a chat layout, images) stops the load with a message naming the key; a file
over 64 KiB stops it with a message naming the file and the limit. The request and the response keep the
shape described above; what changes is how each answer is read.

- **The prompt.** No chat template is used. Each prompt is `Context:` and the state, then one question with
  its options and labels, then `Answer: (`, assembled from token ids exactly as decider's own package
  builds them. A state, instructions, description or level that is an object or an array is written as JSON with a space
  after `,` and `:`, and inside the state a list of 8 or more elements carries each element's position as
  `_index`.
- **The labels.** Options are labelled `A` to `Z`, then the two-letter labels `AA`, `AB`, … that are one
  token each in the model's vocabulary, 255 labels in all. A `noul` question reads two options, `no` and `yes`.
- **The temperature.** The probabilities are a softmax of the label logits divided by the config's
  `temperature`.
- **Levels asked one at a time.** When the config sets `isolated_levels`, each level of a `score` question is
  asked as its own yes-or-no question about that level (a leading level number such as `2: ` is left out of
  it), and level `i`'s probability is its yes probability over the sum of all the levels' yes probabilities.
  Otherwise all levels are options of one question.
- **The answer.** `choice`, `score`, `noul` and `confidence` are computed as above. The values are not
  rounded (decider's own package rounds them), and `model` is the served name.

The limits differ from the zero-shot reading. The refusals of these four start with
`this model is a decider: `:

- `questions`: 1 to 64.
- `choice`: 2 options up to the config's `max_options` (at most 255).
- `score`: 2 to 10 levels.
- `instructions` is required on `choice` and `score` questions and may not be `null` or `""`; a `noul` question
  without instructions needs `criteria` describing at least one of `true` and `false`.

These size limits refuse with their own messages, which name the counts and carry no such prefix:

- **The state cap.** A state longer than the config's `max_state_tokens` (32768 when the config does not
  set it) is a `400` naming both counts. A state whose text is too long to fit the cap even at the
  vocabulary's longest token per token is refused before it is tokenized, and its count is then a lower
  bound (`the state is at least … tokens`) for text the tokenizer's normalization does not shrink. decider's own package cuts such a state short without saying
  so; this server refuses it instead, so an answer is never read from part of the state.
- Every prompt must leave room for the one read step under the compiled context, and the prompts of one
  request together must not exceed 64 times the compiled context.

The state is read once per request. The first prompt also keeps the model's state at the end of the state's
tokens, and every later prompt of the request starts from that point, so only its question is read again.
`usage.input_tokens` counts the tokens actually read: the state once plus each prompt's question. A request
with one prompt, or one whose kept state could not be taken, reads every prompt whole and counts every
prompt whole. The kept state belongs to the request and is dropped with the response.

The prompts run one at a time, in order, each through the server's request queue, as the questions do
above: other requests can run between them, and a full queue answers `429` for the whole request. A `500`
also means the reading gave a probability that is not a finite number.

`decider-0.8b` is a Qwen3.5 model, which this server runs on the CPU lane, on the HIP lane (one MI300X, single-stream), on the Metal lane (one Apple M1 Max) and on `--backend host` (its off-hardware test stand-in, which makes no hardware claim); it also runs one on the NVIDIA lane, where the engine's token gates ran on one GeForce GTX 1080 and `caldrix serve` answered one request from Qwen3.5-0.8B-Base (`inferno serve`'s own binary has served none there) ([models.md](models.md)),
with `--max-batch 1` as above.

## Not implemented

Any other sampling or feature field is refused with a `400` that names it. Each field below is accepted
only when it is absent, `null` or at the neutral value shown:

- `n`: `1`
- `presence_penalty`, `frequency_penalty`, `top_logprobs`: `0`
- `best_of`: `1`
- `logprobs`: `false` or `0`
- `logit_bias`: `{}`
- `parallel_tool_calls`: `true`
- `response_format`: `{"type": "text"}`
- `reasoning_effort`: absent or `null` only, but for `"none"` on a chat ([Reasoning](#reasoning))

## Errors

Error bodies follow the OpenAI shape, `{"error": {"message", "type", "param", "code"}}`, with `param`
naming the field at fault.

| Status | When |
| --- | --- |
| `400` | a malformed request, an unknown model, a prompt too long for the context, a field the server does not implement (named in the body), or an image request's field or size the server refuses |
| `408` | on a transcription server, the upload stalled or took too long ([above](#post-v1audiotranscriptions)) |
| `413` | the request body is over 4 MiB, or over 32 MiB on a server whose model has a vision tower |
| `429` | the request queue is full (`--queue-depth`), or, on a server whose model has a vision tower, the image decode queue is full (also `--queue-depth`) |
| `500` | the engine failed during the request; on a streamed request the `200` has already been sent, so the failure arrives instead as a server-sent event carrying the same error object |
| `503` | the engine has stopped |

Every exchange on this page was captured from `caldrix serve qwen3-0.6b --backend cpu` on a Linux x86-64
machine.

Not implemented: an Anthropic-compatible endpoint.
