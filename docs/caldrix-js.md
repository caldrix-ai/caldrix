# caldrix.js

caldrix.js runs a language model in the browser, in a worker, on WebGPU or WebAssembly. It is one npm
package, `@caldrix-ai/caldrix`: the engine's compiled browser host (WebAssembly), the worker that drives
it, and the typed API around them. The `caldrix` binary the rest of these docs describe is not involved.

To run an agent with tools on the engine, see [aerix.js](aerix-js.md).

This page states only what the browser-gate record (kept in the private Caldrix repository) holds, what
the package's own tests run in CI, what the source does, and one CPU run of the `caldrix` command, for tool
calls only.

## Install and quick start

```sh
npm install @caldrix-ai/caldrix
```

```ts
import { Caldrix } from "@caldrix-ai/caldrix";

const engine = await Caldrix.load("smollm2-instruct", {
  onProgress: ({ file, loaded, total }) => console.log(file, loaded, total),
});

for await (const delta of engine.chat([{ role: "user", content: "Say hello." }], { maxTokens: 32 })) {
  if (!delta.done) document.body.append(delta.text);
}

console.log(engine.doctor());
engine.dispose();
```

`Caldrix.load` fetches the model's files from the Hugging Face Hub, starts the engine's worker and
resolves once the model is loaded. Inference runs only in that worker; the page's main thread never
runs the model.

## The API

The package exports `Caldrix`, `Engine`, `probe` and `CaldrixError`, the speech API (`SpeechEngine`,
`toWav` and `createSpeechPlayer`; see [Speech](#speech)), `ImageEngine` (see
[Making an image](#making-an-image)), and the types the signatures below name. As the
package's declarations have them:

```ts
class Caldrix {
  static load(model: string, opts?: LoadOptions): Promise<Engine>;
  static prepare(opts?: PrepareOptions): Promise<PreparedEngine>;
  static check(model: string, opts?: CheckOptions): Promise<CheckResult>;
  static fit(facts: QuantFacts, opts?: FitOptions): Promise<FitResult>;
  static fit(facts: RepoFacts, opts?: RepoFitOptions): Promise<FitResult>;
  static loadSpeech(model: string, opts?: SpeechLoadOptions): Promise<SpeechEngine>;
  static checkSpeech(model: string, opts?: SpeechCheckOptions): Promise<SpeechCheckResult>;
  static loadImage(model: string, opts?: ImageLoadOptions): Promise<ImageEngine>;
  static checkImage(model: string, opts?: ImageCheckOptions): Promise<ImageCheckResult>;
}
class Engine {
  chat(messages: ChatMessage[], opts?: GenerateOptions): AsyncIterable<Delta>;
  complete(input: string | { ids: number[] }, opts?: GenerateOptions): AsyncIterable<Delta>;
  toolSupport(): Promise<ToolSupport>;
  thinkingSwitch(): Promise<boolean>;
  doctor(): DoctorReport;
  dispose(): void;
}
function probe(): Promise<Capabilities>;
```

`model` is an alias this build ships (`doctor().aliases`) or a Hugging Face repo id, `owner/name` or `owner/name@<revision>`. A repo id is resolved once through the Hub's model API to its canonical id and commit sha, and every file is fetched and cached at that sha; `doctor().model` and `doctor().revision` are the canonical id and the sha, and the doctor line says `(resolved from <id>)` when the canonical id differs from the one asked (a rename, or a different letter case). The browser build sends no token: a gated repo is refused by name, a private one reads as not found (the Hub answers it as it answers a missing repo), and the caldrix CLI, which reads `HF_TOKEN`, loads both. A repo id loads a dense Llama-family checkpoint, a bitsandbytes nf4 checkpoint (dequantized to the plan dtype at import: it runs at its dense size, not its download size; `doctor().note` says both), a gptq, awq or compressed-tensors int checkpoint (dequantized at import the same way, as no browser tier has kernels for its blocks; the host's tests cover a tiny GPTQ checkpoint, and no browser run of these formats is recorded; an FP8 checkpoint is refused by name pending its verification), an mlx checkpoint (the safetensors headers of its weights, never `adapters.safetensors`, read by range before any weight byte; the load is routed and sized by them and expanded to the plan dtype at import, and `doctor().provenance` says `(mlx, dequantized to <dtype> at import)`; one listing neither `model.safetensors` nor its index (its weights are never found by a glob), one with experts whose expansion would be f32, one with an nvfp4 global scale (declared by its config or stored beside a module), and `dtype: "bf16"` with one whose values bf16 does not hold are refused by name before any weight byte; the host's tests cover a tiny 4-bit checkpoint, whose expanded values equal the reference decode, and the browser tests load it on the wasm tier; no browser run of a Hub mlx repo is recorded), a Jlama `Q4` checkpoint (its config names no quantization: the safetensors headers of its weights, read by range before any weight byte, say so; it is sized and expanded to the plan dtype at import, on the WebGPU tier from whole files, and `doctor().provenance` says `(jlama, dequantized to <dtype> at import)`; a `Q4` tensor the format does not define is refused by name before any weight byte; the browser tests load a tiny one on both tiers; no browser run of a Hub Jlama repo is recorded), a PEFT LoRA adapter repo (its base, named by `adapter_config.json`, resolved once through the Hub's model API, and the adapter folded into it tensor by tensor at import), or a LoRA adapter over an nf4 base. `doctor().provenance` is the caldrix CLI's `model:` line, naming both repos and shas; progress events name the repo each file comes from. Folded weights are never cached: a repeat load fetches nothing new and folds again. A gated base, an adapter over an adapter, a pickle-only adapter and a repo carrying both a model and an adapter are refused by name before any weight byte.

A repo id of a model converted to multi-head latent attention (an `mha2mla` block in its `config.json`) loads on
both tiers in two forms: a Qwen3 under the `uniform` selection from start point 0, and a Qwen2-family model under
the `2-norm` selection when its weights are one of the two conversions this build carries a frequency selection
for (recognised by a fingerprint of the weights, never by name; one of the two selections is inferred, not
confirmed by the conversion's authors). The block alone admits it at the precheck; any other block is refused
there by name before a weight is fetched, a Qwen2 or Qwen3 checkpoint without the block is refused as an unsupported
architecture (a plain one runs from a quantized GGUF file, below), and weights of a carried shape
whose fingerprint is not a carried conversion's are refused as not
loadable once the weight file is in, before anything runs. Such a model is read whole on the wasm tier and
streamed into the device's buffers on the WebGPU tier, each row the converted attention assembles built as its
source arrives and the fingerprint taken from the stream, checked at its end. In headless Chromium a tiny
random-weight `uniform` model gave its reference's tokens on the wasm tier and on the WebGPU tier on a software
adapter, a CPU, and the three published conversions gave the CPU lane's tokens on the wasm tier and, at f32
storage, on the WebGPU tier on that software adapter, the two `2-norm` ones admitted by their fingerprint. On one GPU, an Apple
M1 Max's own adapter in Playwright's full Chromium, the three gave their reference's and the CPU lane's 16 tokens at f16
storage, once (the browser-gate record, entry 101); no other GPU has run one.

A plain Qwen2 or Qwen3 loads on both tiers from a quantized GGUF file, one whose weight matrices are all quantized,
by its repo id and `file`. A file with an unquantized weight matrix is refused (`architecture`) naming the first one, a file
that states a sliding window is refused too (`validate`), and so is a checkpoint (a repo whose `config.json` names a plain Qwen2 or
Qwen3), whose refusal says that such a model runs from a quantized GGUF file; each before any weight byte. In
headless Chromium two real `Q8_0` files, one of a Qwen2.5 Coder Instruct model and one of a Qwen3 model, each gave its reference's
16 tokens and one chat turn on the wasm tier, once each. On the WebGPU tier the same two files each gave those 16 tokens and the chat
turn on one GPU, an Apple M1 Max's, once each; no other GPU has run a plain Qwen2 or Qwen3 file there.

A generation stops on the model's end-of-sequence ids: the tokenizer's, `config.json`'s `eos_token_id`, and, for a Hub repo whose listing has a `generation_config.json`, that file's `eos_token_id` too (a number or a list), on both tiers. The file is fetched once, with the tokenizer files; one that is not a JSON object adds nothing, and a repo without it loads as before. An alias and a GGUF file read none: a GGUF file's stop ids are its metadata's.

- **`chat`** formats the messages with the model's chat template; **`complete`** continues a plain-text
  prompt, or a prompt given as token ids. Both yield deltas until one has `done: true`. When a model's
  chat template refuses a system message, `chat` puts the system text at the top of the first user
  message instead, and the last delta has `systemFolded: true`.
- **`doctor()`** reports the load: the tier that runs (`backend`), `device`, `dtype`, `storage`,
  `adapter`, `maxContext` and `contextClamp`, `memoryPlan` (for a GGUF file on the wasm tier, where its
  weights live and why: see [the default context](#the-default-context); `null` otherwise), where each model file came from and whether
  its digest was checked (`source`), where the package's own files came from (`assets`: `bundle`, `cdn`
  or `page`, with the URL), `aliases` (every alias this build loads, each with its `name` and its
  `format`, `safetensors` or `gguf`), `provenance` (a densified load's `model:` line, `null` for a model read as it lies), `note` (an nf4 repo's 4-bit note, `null` otherwise), `images` (whether the tier takes image parts; see [Images](#images)), and `why` the tier was chosen.
- **`dispose()`** releases the worker and everything in it. Every later call throws `request`.
- **`probe()`** reports what this page can run, without loading anything: the WebAssembly features, the
  WebGPU adapter if there is one, the browser's memory facts (`memory.deviceMemoryGiB` and `memory.mobile`,
  each `null` when the browser does not report it), which tiers are available, the tier `"auto"` would choose
  (`chosen`) and `why`.

```ts
type ChatMessage =
  | { role: "system" | "user"; content: string | ContentPart[] }
  | { role: "assistant"; content: string | ContentPart[]; toolCalls?: ToolCall[] }
  | { role: "tool"; content: string; toolCallId: string; name?: string };

type Tool = { name: string; description?: string; parameters?: Record<string, unknown> };

type ToolCall = { id: string; name: string; arguments: Record<string, unknown> };

type ToolSupport = { supported: boolean; format?: "tagged-json" | "bare-json" | "tagged-function"; constrained?: boolean; reason?: string };

interface Delta {
  text: string;
  reasoning: string;
  token?: number;
  done: boolean;
  finishReason?: "stop" | "length" | "abort" | "tool_calls";
  usage?: { promptTokens: number; completionTokens: number; cachedTokens: number; onDemand?: OnDemandUsage };
  logprobs?: { token: number; logprob: number }[];
  systemFolded?: true;
  toolCalls?: ToolCall[];
  toolCallErrors?: string[];
}

interface GenerationOptions {
  tools?: Tool[];
  toolChoice?: "auto" | "none" | "required" | { name: string };
  toolConstraint?: boolean;
  constraint?: { json: Record<string, unknown> } | { oneOf: string[] };
  thinking?: boolean;
  logprobs?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  minP?: number;
  repetitionPenalty?: number;
  seed?: number;
  maxTokens?: number;
}

type GenerateOptions = GenerationOptions & {
  signal?: AbortSignal;
  onImageProgress?: (p: { tilesDone: number; tilesTotal: number }) => void;
};
```

Generation is greedy unless a sampling option is set. Aborting the `signal` ends the generation with
`finishReason: "abort"`. On the wasm tier a text prompt is read in steps of at most 65 prompt tokens, and an abort during
the reading ends the call when the current step ends, with one `done` delta that has no `token` and
`usage.completionTokens` 0; nothing read before the abort is reused, nor the context the call before it
left, so the next call reads its whole prompt. Two kinds of prompt are not read in steps: a chat on a model that
takes images, even one with no image in it, and any prompt on a model whose experts are read on demand. The steps are from caldrix.js 0.46.0 on.
An older caldrix.js reads the whole prompt before it sees the abort. `constraint` limits what the model may write, on both tiers: `json` takes a
JSON Schema subset and `oneOf` a list of strings, and a schema outside the subset is refused with
`kind: "request"`; the package README's "Constrained decoding" section states the subset and what has
run under it.

A generation starts from the context the previous one on the same engine left, when the new prompt
begins with the same tokens; `usage.cachedTokens` on the last delta says how many prompt tokens that
reused. `logprobs: n` (at most 20, otherwise refused with `kind: "request"`) adds up to `n` candidates (fewer under a constraint)
as `{ token, logprob }` to each token's delta as its `logprobs`.

`tools` gives a chat the tools the model may call (at most 64). The model's own chat template writes them into
the prompt, and the calls the model makes are taken out of the answer and reported on the last delta as
`toolCalls`, each with an `id` counted from `call_0`, with `finishReason: "tool_calls"` when the answer ended by
itself.
Nothing in the package runs a tool. To continue, send the assistant message with its `toolCalls` and a `tool`
message per call with its `toolCallId` and the result as `content`. A block that looked like a call and was not
one stays in the text and is named in `toolCallErrors`. A call written inside the model's
[reasoning](#reasoning) is not a call: it stays in `reasoning`. A call whose opening mark shares a token with the end
of the reasoning's closing mark is not read: it stays in `text` and is named in `toolCallErrors`. `engine.toolSupport()` says whether the loaded model's
template takes tools and in which of the three call formats the package reads, or why not: `tagged-json` (a
JSON object between the template's marks), `bare-json` (the object alone) or `tagged-function` (a block
`<function=NAME><parameter=KEY>VALUE</parameter></function>` between the marks, each value read by the type the
tool's `parameters` declare). `constrained` says whether a chat that leaves `toolConstraint` unset is held to
the format; a chat with tools on a model it does not support is refused with that reason. `toolChoice: "none"`
writes the tools into the prompt and takes no call out of the answer. `tools` together with `constraint` is
refused.

On a model that writes its calls as JSON the answer is held to the tools by default (the tool constraint):
once the model opens a call, each token is picked only among those that keep it a call to a tool in `tools`, with
arguments that match that tool's `parameters`; the text around calls is free, and a call cut by `maxTokens` or
longer than 64 KiB is not held.
`toolChoice: "required"` makes the answer start inside a call to one of the tools, and `{ name }` inside a call
to that tool, which is then the only one it may call. The constraint reads a subset of JSON Schema: a tool whose
`parameters` it cannot read is refused (`tools: tool "r" cannot be held to its parameters: unsupported schema
keyword "$ref"; toolConstraint: false runs it unconstrained`); `parameters` absent or `{}` is any object.
`toolConstraint: false` reads the calls without holding the answer to anything (check a call's `arguments`
before acting on it then), and refuses `"required"` and `{ name }` (`toolChoice "required" needs the tool
constraint`). The first constrained chat after a model loads reads its vocabulary once, which adds to that
chat's time.

An older caldrix.js, one without `tagged-function` and `constrained`, refuses tools by name on a model that writes
function blocks.

The constraint does not read `tagged-function`. On such a model `constrained` is `false`, and a chat that leaves
`toolConstraint` unset runs unheld, as with `false`. `toolConstraint: true` is refused (`tools: this model writes
its calls as function blocks, which the tool constraint does not read; leave toolConstraint unset or false to run
it unconstrained`), and so are `"required"` and `{ name }` (`tools: this model writes its calls as function
blocks, which the tool constraint does not read; a call cannot be forced on it, so use toolChoice: "auto"`).
A real model's function-block call has run in a browser once, on the WebAssembly tier in headless Chromium (the
browser-gate record, entry 188): one prompt and one tool, on a Qwen3.5 0.8B Q6_K file. No other model's has, and none
on the WebGPU tier. The `caldrix` command has read one on the `cpu` lane
([caldrix run](run.md#tools)).

### Reasoning

A chat's reasoning is split from its answer. Each delta has `text`, the answer, and `reasoning`, what the
model wrote as reasoning before it; either may be empty, and the marks (`<think>` and `</think>`) and the white
space directly after them are in neither, nor is white space before an opening mark the model writes.

- **When a reply is split.** Its reasoning is what stands before the first `</think>`, when the model's chat
  template ends the prompt with `<think>`, or when `<think>` is the first thing the model writes, white space aside. Any other reply is
  all `text`, a `</think>` in it included. A model that marks its reasoning another way is not split. A prompt that
  itself ends with `<think>`, as a user message can make it on a template that writes no assistant header, starts the
  reply inside a block.
- **A reply cut inside its reasoning**, by `maxTokens` say, has an empty `text`: all it wrote is in `reasoning`.
  Reasoning counts toward `maxTokens`.
- **The next turn.** Send back `text` alone as the assistant's `content`; a message has no field for reasoning.
- **Completions are not split.** `complete` renders no template, so its deltas carry every character in `text`
  and an empty `reasoning`, and `thinking` on it is refused (`thinking: only a chat takes it`).
- **`thinking`** is the chat template's own switch: `false` asks the model to answer without reasoning first,
  `true` asks it to reason, and unset keeps the template's default. A template may ignore it, and a model under one
  that does still reasons with `thinking: false`; its reasoning is still split. `await engine.thinkingSwitch()` is
  `true` when the switch changes the loaded model's prompt.
- **Chats that never reason.** A chat whose answer is held from its first token has no room to reason: one with
  a `constraint`, one with a forced call (`toolChoice: "required"` or `{ name }`), and one with `tools` on a
  `"bare-json"` model under the tool constraint, unless `toolChoice` is `"none"`. Such a chat is rendered with
  thinking off whatever `thinking` says, and its reply is all `text`. On a model that takes images it is all `text`
  too, but the prompt is rendered without the switch.
- **A model that takes images** ignores the switch, in a chat with or without an image: `thinking` is accepted
  and changes nothing, and `thinkingSwitch()` is `false`. Its replies are split as any other's.
- What has run: the package's own tests, on a tiny random-weight test model on the wasm tier in headless Chromium,
  under a template that opens a reasoning block: they check the split and the switch, not a model's reasoning.
  One real model's reasoning has run in a browser under this version, once (the browser-gate record, entry 199):
  Nemotron-3-Nano-4B's Q4_K_M file, on the wasm tier in headless Chromium. With `thinking` unset its reasoning and its
  answer arrived apart; with `thinking: false` there was no reasoning.

A delta's `reasoning`, `thinking` and `thinkingSwitch()` are from caldrix.js 0.44.0 on.
An older caldrix.js leaves a model's reasoning in `text`.

### Errors

The package's errors are `CaldrixError`s, whose `kind` says which stage refused:

```ts
type Kind = "probe" | "fit" | "architecture" | "fetch" | "digest" | "validate" | "lowering" | "backend" | "request";
```

## Images

A quantized Qwen3.5 GGUF file loads by its Hub repo id and file name on the WebAssembly tier only
(`Caldrix.load("unsloth/Qwen3.5-0.8B-GGUF", { file: "Qwen3.5-0.8B-Q6_K.gguf" })`; there is no alias for it).
The WebGPU tier has none of this model's kernels: `backend: "auto"` uses the WebAssembly tier and
`backend: "webgpu"` is refused by name, as is a safetensors Qwen3.5 checkpoint on both tiers. Checked once, in
headless Chromium on a CPU, on that one Q6_K file: its reference's eight tokens, at a 64-row context and at the
default context, which is lowered to fit the browser's memory (the browser-gate record, entry 68); with split
weight memories by default, that context was 14,592 (entry 143). No device, no other file and no speed has been
measured.

A NemotronH GGUF file (`general.architecture` `nemotron_h` or `nemotron_h_moe`) loads on the wasm tier by its
repo id and `file`, at the f32 plan: its matmuls in their stored kind where the tier reads it, its expert stacks
decoded to f32 as they fill. The precheck judges it from the header range before any weight byte, refusing by name a
kind the tier does not read and a file past its memory. NemotronH GGUF files load on the WebGPU tier when every
tensor is `F32` or in a kind a real adapter has run (`Q8_0`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`; expert stacks `Q8_0`);
any other is refused by name, and `backend: "auto"` then loads it on the wasm tier where that tier reads it. An
all-F32 file is refused by both tiers. A safetensors or MLX NemotronH checkpoint is refused on each tier by name with the f32 bytes it would expand to, naming
the GGUF route. Checked once, in headless Chromium on a CPU, on two files: the Lightning model with experts
converted to `Q8_0` at the desk, and Nano-4B's published `Q4_K_M` file, each giving its reference's 16 tokens at a
64-row context and at the default context, and a later request over the prompt extended by two ids equal to a fresh
load's (the browser-gate record, entry 106; the reuse of the prompt's rows, read from `usage.cachedTokens`, was observed
on the Lightning file and a tiny one, not on Nano-4B's). With split weight memories by default, Nano-4B's default
context was 5,888, its reference's 16 tokens again (entry 143); the Lightning file's has not run under that rule. On the WebGPU tier the same two files gave their reference's
16 tokens at both contexts, a later request equal to a fresh load's, on one real adapter: an Apple M1 Max's GPU in
headless Chromium. No other device, no other file and no speed has been measured.

A Phi-3 GGUF file (`general.architecture` `phi3`) with quantized layer weights, no long rope factors and every column
rotated loads on the wasm tier by its repo id and `file`, at the f32 plan, in the kinds that tier reads; its fused
`attn_qkv` and `ffn_up` rows fill as they stream. Microsoft's `Phi-3-mini-4k-instruct-q4.gguf`
(`microsoft/Phi-3-mini-4k-instruct-gguf`) states no attention window: the window, 2,047, comes from the engine's
table by the SHA-256 the file is streamed under, before any weight byte, and nothing runs until the body matches
that hash (a mismatch is `digest`, with nothing cached). The WebGPU tier loads such a file in the real Q4 file's
kinds, which a real GPU has run: every quantized tensor `Q4_K`, `Q5_K` or `Q6_K` and every other tensor a 1-D F32
(the file's norm gains), at a context the attention kernel's grid caps (2,048 for the Q4 file, by the engine's plan).
A file with any other tensor is refused there as a `request`, `Q8_0` among them until a real file in it runs on a
GPU in a browser, and so is every Phi-3 GGUF file on an adapter the browser reports as a software one
(`isFallbackAdapter`), where Phi-3 has not run (below); either way `backend: "auto"` loads it on the wasm tier and
says why. The list is not per
role: in the Q4 file `Q5_K` was the fused `attn_qkv` matrices' kind and `Q6_K` the head's and half the `ffn_down`
matrices', so no kind ran in every role. Where an adapter the browser does not report as a software one is offered,
`backend: "auto"` now loads an admitted file on the WebGPU tier rather than the wasm tier, at the default context of
2,048, which has been prechecked, not run. An unquantized Phi-3 checkpoint directory is judged by the memory check on both
tiers, one with long rope factors or a partial rotation too; with long rope factors its context is capped at the config's
`original_max_position_embeddings`. No real one has loaded in a browser, and only tiny generated ones have run, at the
desk outside a browser (the browser-gate record, entries 168 and 169; arithmetic, not a model). A
Phi-3 GGUF file with unquantized layer weights (Microsoft's fp16 file among them, by its header) and one with long rope factors or
a partial rotation are refused by name (`architecture`) on both tiers before any weight byte. Checked once, in
headless Chromium on a CPU, on the Q4 file: its reference's 16 tokens at a 64-row context and at the default
context, which the wasm tier clamped to 1,024 on one memory (the browser-gate record, entry 141) and, with split
weight memories by default, to 2,560, the same 16 tokens (entry 143); a `maxContext` of the model's full 4,096 is refused (`fit`) either
way, the cache and the working memory staying in the one main memory; on a software WebGPU adapter,
through a test-only route, three runs each lost the device before its 16 tokens were done (entry 142). On one real GPU,
an Apple M1 Max's in Playwright's full Chromium, the same route gave the Q4 file's reference 16 tokens at a 64-row
context (entry 144), the run the WebGPU tier was opened on, before it was; the public load of the real file
(`Caldrix.load` with its repo id and `file`) then gave the same 16 tokens on that GPU, once, at a 64-row context and at
f32 (entry 146). No longer context, no other GPU or browser, no other file and no speed has been measured.

`smolvlm-256m` (SmolVLM-256M-Instruct, a vision-language model) runs in the browser on both tiers:
`chat` takes images as well as text, and `backend: "auto"` no longer falls back to the wasm tier for it.
On the wasm tier it has run in Playwright's headless Chromium on Linux (the browser-gate record, entries 59
and 60); on the WebGPU tier on the operator's Apple M1 Max in Playwright's Chromium, on the Mac's own
adapter, vendor `apple`, architecture `metal-3` (entry 63). Both runs were on a test build of the browser
host that admitted the model on that tier ahead of the version that ships it; see
[What has run, and where](#what-has-run-and-where).

A message's `content` is a string or an array of parts:

```ts
type ContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string | Uint8Array; detail?: "low" | "high" | "auto" } };
```

An image is a PNG or a JPEG: a `data:` URL string (`data:image/png;base64,`, `data:image/jpeg;base64,`
or `data:image/jpg;base64,`) or the image file's own bytes as a `Uint8Array`; the engine never fetches a
URL. A WebP is refused by name in this build, as a URL or as bytes. `doctor().images` says whether the tier takes image parts, in the caldrix
CLI's words: `"yes (SmolVLM, 64 tokens per 512-px tile)"` on both tiers. On a
text-only model an image part is a `request` refusal.

`onImageProgress` is called on the page after each image tile is encoded, before the prefill; a throw
from it aborts the call as `signal` would, then, once the call has ended, the call rejects with the
callback's own error (not a `CaldrixError`) and the engine stays usable. A call aborted while its images are being encoded ends with
one `done` delta, `finishReason: "abort"`, `usage.completionTokens` 0 and no `token`; the engine stays
usable.

A malformed image request is a `CaldrixError` of kind `request`, in the caldrix server's words (`i` the
message, `j` the part), and leaves the engine usable:

| Input | Message |
|---|---|
| a remote URL | `messages[i].content[j].image_url.url: remote URLs are not fetched; send a data: URL` |
| a WebP (a `data:image/webp` URL, or a WebP's bytes under any label or as a `Uint8Array`) | `messages[i].content[j].image_url.url: WebP images are not accepted in this build; send a PNG or a JPEG` |
| another media type | `messages[i].content[j].image_url.url: unsupported media type; send data:image/png;base64, data:image/jpeg;base64 or data:image/jpg;base64` |
| a `detail` outside the three | `messages[i].content[j].image_url.detail: must be "auto", "high" or "low"` |
| more than 8 images | `messages: a request may carry at most 8 images; this one has {n}` |
| bytes over the limit (8 MiB) | `messages[i].content[j].image_url.url: the image is {n} bytes, over the limit of {limit} bytes` |
| bytes that are not a PNG or JPEG | `messages[i].content[j].image_url.url: unsupported media type: the bytes are not a PNG or JPEG` |
| a `Blob` or any other object as `url` | `messages[i].content[j].image_url.url: must be a string or a Uint8Array` |

## Speech

A speech model (a Gepard checkpoint: its listing has `gepard_config.json`) loads by its Hugging Face repo id
with `Caldrix.loadSpeech`, on the wasm tier (its codec, and its backbone, on WebGPU when the page asks), in a worker of its own;
`SpeechEngine.speak` streams the audio a text makes, piece by piece, as the frames are made. `toWav` writes the
pieces as a WAV file and `createSpeechPlayer` plays them back to back on a Web Audio context.

`Caldrix.loadSpeech` and `Caldrix.checkSpeech` are listed under [The API](#the-api); the rest:

```ts
class SpeechEngine {
  speak(text: string, opts?: SpeakOptions): AsyncIterable<AudioChunk>;
  doctor(): Promise<SpeechDoctorReport>;
  dispose(): Promise<void>;
}
function toWav(chunks: Iterable<AudioChunk> | AudioChunk[]): Uint8Array;
function createSpeechPlayer(ctx: AudioContext): SpeechPlayer;

interface SpeechLoadOptions {
  backend?: "auto" | "wasm";
  codecBackend?: "auto" | "wasm" | "webgpu";
  backboneBackend?: "auto" | "wasm" | "webgpu";
  offline?: boolean;
  hubBaseUrl?: string;
  maxContext?: number;
  threads?: number;
  codecWorkers?: number;
  signal?: AbortSignal;
  assets?: LoadOptions["assets"];
  onProgress?: LoadOptions["onProgress"];
}

interface SpeechThreads {
  used: number;
  asked: number | null;
  reason: string | null;
}

interface SpeechCodecWorkers {
  used: number;
  asked: number | null;
  reason: string | null;
}

interface SpeechBackboneReport {
  backend: "wasm" | "webgpu";
  asked: "auto" | "wasm" | "webgpu";
  reason: string | null;
  adapter?: string;
}

interface SpeakOptions {
  seed?: number;
  temperature?: number;
  topK?: number;
  repetitionPenalty?: number;
  maxFrames?: number;
  signal?: AbortSignal;
  onFrames?: (framesSoFar: number) => void;
}

interface AudioChunk {
  samples: Float32Array;
  sampleRate: 22050;
  index: number;
  seed: number;
  framesSoFar: number;
  done: boolean;
  finishReason?: "stop" | "max_frames";
}
```

- **`loadSpeech`** takes `backend` `"auto"` (the default) or `"wasm"`; any other value is refused (`request`)
  naming `backend`. A text model given to `loadSpeech` is refused (`architecture`) naming `Caldrix.load`, and a
  speech model given to `Caldrix.load` is refused naming `Caldrix.loadSpeech`. It fetches the model's listing,
  `config.json`, `gepard_config.json`, the weights and the tokenizer at the listing's commit, and the codec file
  the speech module pins, from that file's own repo, at its pinned commit, held to its pinned size and sha256
  before it is read: other bytes are refused (`digest`) and not kept. `maxContext` is the context the model is
  lowered at; without it the default is clamped to fit the memory the load runs in (one wasm32 memory, or on
  threads each of two), and `doctor().contextClamp` says so.
  `assets.hostWasm` names the speech module's `.wasm` (`host/caldrix_speech_bg.wasm` by default).
- **`threads`** is how many threads a speech runs on: absent, the core count the browser reports, at most 8 and
  at least 1; given, a whole number in 1..=64 (anything else is refused, `request`, naming `threads`). Threads run
  only on a cross-origin isolated page: the page that loads caldrix.js is served with
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` (or
  `require-corp`), and the browser has `SharedArrayBuffer` and WebAssembly threads. Without one of them the load
  runs on one thread exactly as it does with no threads asked, and is not an error. On threads the model loads
  over two memories, the speech module's own and one shared by every thread, so the default context can be
  larger than on one thread; set `maxContext` for the same context on both. The extra threads are workers the
  page starts from the same `dist/worker.js` as the engine's own; a thread worker that fails ends the engine
  (the speech under way and every later call fail with `backend`, naming the thread worker), and `dispose()`
  ends every one. If a thread worker stops taking part without reporting an error (the browser ended it quietly), the
  page notices within bounded limits: a thread worker that has not taken up a call within 10 s, or no thread making
  progress for 120 s while a call is in flight, ends the engine with the same `backend` error (`load the model again`),
  and cancelling returns within the same limits (an abort during a hung call is read only after the watchdog has ended the call, not at once). The page checks about once a second, and later in a background tab, whose timers the browser slows. What stays unnoticed is the speech worker itself ending between calls.
- **`codecWorkers`** is how many extra workers turn a speech's frames into samples while the engine's worker makes
  the next frames, on a load that runs on one memory: a whole number in 0..=8 (anything else is refused, `request`,
  naming `codecWorkers`); `0` runs everything in the engine's worker. Absent, it is automatic: none when the load runs
  on the shared-memory path (a cross-origin isolated page that can run threads, `threads: 1` included), none when the
  browser reports under 8 GiB of device memory, else the reported core count less one, at most 2 (none when the browser reports no core count; a browser that reports no device memory gets this
  core-count rule, not the memory one). So a load with no `codecWorkers` on a page without shared memory may start
  two codec workers, each needing `codecMemory` beside the engine's worker's memory (for the real Gepard checkpoint
  `checkSpeech` answered 894,875,520 B, 853 MiB, at the desk: a reading);
  pass `codecWorkers: 0` to keep to one worker. A count of 1 or
  more beside a load that would run on more than one thread is refused (`request`) naming both options; `threads: 1`
  with codec workers runs on one memory. Each codec worker is the package's `dist/worker.js` again, holding the codec
  alone in a memory of its own (`checkSpeech`'s `codecMemory` each), runs the speech module's `.wasm` from the URL the
  engine's worker loaded it from (the bundle's, the page's `assets.hostWasm` or the CDN's after a warned fallback;
  a codec worker never falls back on its own, and one that cannot fetch it fails to start), and reads the model's configs and the codec file
  from the browser's cache the load has just filled (no second download), checking them as the engine's worker does.
  The audio is the same, byte for byte, at 0, 1, 2 and 3 codec workers by test (each piece is the same decode at
  any count), and the pieces arrive in order. The first piece is not sooner by
  design (it needs the backbone's first frames and one codec window whatever the count); later pieces can be. A codec worker that
  fails to start or load, or has not loaded within 120 s, only lowers the count (down to none: the engine's worker
  then loads everything), and `doctor().codecWorkers` says why; one that ends after it loaded and before the load
  returns lowers it too, and when none is left the load runs once more without codec workers (its progress is
  reported again). So does a load whose model does not fit beside the codec workers (the speech module refuses the
  fit, or its memory cannot grow, while the engine's worker loads its part): the codec workers and that worker are
  ended and the load runs once more without codec workers, `doctor().codecWorkers.reason` saying so. A load runs
  again at most once for the codec workers (a load that asked for `backboneBackend: "webgpu"` and whose weights did not
  reach the device may first run once more on the wasm backbone, so at most three runs). During a speech, a codec worker that fails, returns no samples for a piece within 120 s, or answers
  with a piece it was not given, ends the speech and the engine with `backend`, naming it (no piece is retried; load the model again). Cancelling returns
  at once; a codec worker in the middle of a window finishes it, and its samples are dropped. While the codec workers
  load, the engine's worker holds the downloaded weights, so the page's memory then is the engine worker's and
  theirs together. `dispose()` ends every codec worker.
- **`codecBackend`** is where a speech's frames are turned into samples: `"auto"` (the default) and `"wasm"` are the
  paths above (`"auto"` is `"wasm"`); `"webgpu"`, an opt-in, runs the codec in one more worker (the package's
  `dist/worker.js` again) on the browser's WebGPU device, while the engine's worker runs the backbone, on one memory
  (`threads` absent then means one thread, on a cross-origin isolated page too, and so does an explicit `threads: 1`)
  or, with an explicit `threads` above 1, on wasm threads over a shared memory (a cross-origin isolated page that can
  run threads; on a page that cannot, the load runs on one memory with the GPU codec and `doctor().threads` says why).
  Any other value is refused (`request`), and so is `codecWorkers` 1 or more beside `"webgpu"`, with or without `threads`,
  naming both options. Threads beside the GPU codec produce the one-thread frames (asserted on the small test model's cases in
  a browser on a software adapter). The
  GPU's audio is not byte-equal to the wasm path's: the frames and pieces are the same, and every sample is held
  within a bound on the f32 wave that was measured at the desk and fixed with headroom (observed, not derived). When
  the browser has no WebGPU, or the GPU codec worker fails, refuses its device or has not loaded within 120 s, the
  same load falls back: codec workers on the CPU at the automatic count of a load on one thread (none with an
  explicit `codecWorkers: 0`), else the engine's worker decodes (on a threaded load, the speech worker decodes and no
  CPU codec workers start; a load that has to run again after a started GPU codec died is the same plain threaded
  load); a load never fails because the GPU codec was asked for, and `doctor().codec` says where the codec runs and why. During a speech the GPU codec worker is under the codec
  workers' rules (a failure, or no samples for a piece within 120 s, ends the speech and the engine with `backend`);
  a device lost during a speech ends it the same way ("the GPU device was lost"), and one lost between speeches is
  reopened once, at the next speech's first piece and inside that piece's 120 s. With threads, software adapters at the desk (SwiftShader in headless Chromium) have run the small test model's browser cases and one speech of the real model, and one real GPU has run one speech of the real model: on an Apple M1 Max, in Chromium on the Mac's own adapter, with 8 threads, once, every frame equal to the one-thread frames and every sample within the bound; no real GPU has run the small test model's cases with threads. The GPU codec alone, without threads, has run on one real GPU: on an Apple M1 Max, in Chromium on the Mac's own adapter, the small test model's cases and one speech of the real model passed, once each, every sample within the bound.
  On SwiftShader one window of the published codec took longer than that 120 s limit, and a speech of the real model under
  the package's limits ended with `backend` after its first piece.
- **`backboneBackend`** is where the speech's backbone runs: `"auto"` (the default) is `"wasm"`, the paths above;
  `"webgpu"`, an opt-in that nothing makes the automatic choice, runs it on the engine worker's own WebGPU device. It
  needs the codec outside the engine's worker: with `codecBackend: "webgpu"` the GPU codec is that, and otherwise a
  load starts at least one codec worker on the CPU (an absent `codecWorkers` is the automatic count of a load on one
  thread, raised to 1 where it would be none). `codecWorkers: 0` without the GPU codec is refused (`request`) with
  `backboneBackend "webgpu" with codecWorkers 0 needs codecBackend "webgpu"`, and a `threads` above 1 with
  `backboneBackend "webgpu" with threads above 1`; an absent `threads` is one thread, on a cross-origin isolated page
  too (`doctor().threads.reason` says so), and an explicit `threads: 1` is allowed. Sampled speech may differ from the
  wasm backbone's for the same seed. Greedy frames (`temperature: 0`) were the wasm backbone's on every speech tested
  (the small test model's, and one sentence of the real model), which is not a claim for every text. Each backbone
  call's logits are held to two bounds against the wasm backbone's: one derived from the arithmetic, and one observed
  on software adapters at the desk and fixed with headroom (on the real model the observed one is the tighter, and
  the check that means something there). A load never fails
  because the GPU backbone was asked for: when the browser has no adapter, the adapter's limits are under what the
  backbone needs, the device does not start within 120 s, the checkpoint has more than one weight file (the GPU
  backbone takes one), or the codec ends up inside the engine's worker, the same load runs the wasm backbone; when the weights do not reach the device the
  load runs once more as the same load without `backboneBackend` would (its codec plan and threads, the wasm
  backbone), and when that run's codec workers all end or the model does not fit beside them it runs once more
  without codec workers, as such a load would. A load with the GPU backbone that runs again for its codec runs the
  wasm backbone on one thread, and `doctor().threads.reason` keeps the GPU backbone's one-thread sentence.
  `doctor().backbone` (`SpeechBackboneReport`) is `backend` (`"wasm"` or `"webgpu"`), `asked` (the option as given,
  `"auto"` when absent), `reason` (why not on the GPU when it was asked, else `null`) and on the GPU the `adapter`.
  A device lost during a speech, or a step that returns nothing in 120 s, ends the speech and the engine with
  `backend`; one lost between speeches is reopened once at the next speech. It has run on one real GPU, a Mac's in
  Chromium, where a speech of the real model with the GPU backbone, beside the GPU codec and beside two CPU codec
  workers, finished with every frame equal to the wasm backbone's; and on software adapters (SwiftShader in headless
  Chromium, and a software Vulkan adapter outside the browser). On a
  software adapter (SwiftShader) a speech of the real model with the GPU backbone beside the GPU codec ended with the
  browser's GPU process crashing (`backend`, the device lost): the software adapter's shader work in flight
  used up the address space the GPU process allocates from. So on an adapter the browser reports as a fallback
  adapter (`isFallbackAdapter`, which `probe()` carries), a load asking for both runs the codec on CPU codec
  workers, and `doctor().codec` says why; the GPU backbone with codec workers on the CPU finished there. An
  adapter the browser does not report as one is left as asked. No speed is
  claimed.
- **`checkSpeech`** answers before any weight byte: the download a load makes (the weights and the codec file,
  `bytes`), the memory it needs (`memory`; on threads the two memories' sum), the context and the clamp, the
  threads it would run on (`threads`), the speech module's own memory (`heapMemory`) and the shared one
  (`sharedMemory`, `null` on one thread's path), the codec workers a load would start (`codecWorkers`) and one codec
  worker's memory (`codecMemory`; each codec worker has its own, beside `memory`, not counted in it), where the codec
  would run (`codecBackend`, `"webgpu"` when it was asked and the page has a usable WebGPU adapter), why not on the GPU
  when it was asked (`codecBackendReason`) and the bytes the GPU codec creates on the device (`codecDeviceMemory`, 0
  when it would not run there; 507,798,740 B for the published codec, its weights and both window programs' buffers),
  where the backbone would run (`backboneBackend`, `"webgpu"` when it was asked, the page has a usable WebGPU adapter,
  the codec would be outside the engine's worker and the module has a program for the backbone), why not on the GPU
  when it was asked (`backboneBackendReason`) and the bytes the GPU backbone creates on the device
  (`backboneDeviceMemory`, `null` when it would not run there; the check opens no device), or the refusal by kind.
- **`speak`** yields `AudioChunk`s in `index` order from 0, each mono samples at the codec's `sampleRate`; the
  last is `done` with `finishReason` `stop` (the model's stop) or `max_frames`. The pieces concatenated are one
  whole decode of the frames. The knobs are the caldrix CLI's, with its defaults and ranges; `seed` is reported
  on every piece (a greedy speech, `temperature: 0`, reports 0). One speech at a time per engine: a second while
  one runs is refused (`request`). Leaving the loop early or aborting `signal` stops it, and the next `speak`
  starts at piece 0. `onFrames` is called with the frames made so far after each frame; a throw from it stops the
  speech, which then rejects with that error. The text goes to the engine's worker and nowhere else: it is never
  logged and never in an error.
- **`doctor()`** reports the model and commit, the context the load ran at, the codec file and its pin, the
  download and the memory, where each file and the package's own files came from, and `why` the tier.
  `threads` (`SpeechThreads`) is `used`, the threads the speech runs on (the engine's worker counts as one; the
  load may settle fewer than asked so that each memory fits), `asked`, the `threads` option as given (`null` when
  absent), and `reason`, why it runs on one thread where threads were asked or automatic and could not run: `"this
  page is not cross-origin isolated"`, `"this browser has no SharedArrayBuffer"`, `"this browser does not run
  WebAssembly threads"` or `"the shared memory could not be created"`, else `null` (`threads: 1` on a page that
  can run threads runs the threaded path on one thread, with no reason).
  `codecWorkers` (`SpeechCodecWorkers`) is `used`, the codec workers the speech runs with, `asked`, the
  `codecWorkers` option as given (`null` when absent), and `reason`, why `used` is not simply the count asked: `"this
  page runs wasm threads"`, `"this device reports under 8 GiB of memory"`, `"the shared memory could not be created
  after the count was chosen"`, `"a codec worker could not be started: …"` with the first failure's text, or `"the
  model did not fit beside the codec workers"` (the load ran again without them), else `null`; beside the GPU codec
  `used` is 0 with `"the GPU codec decodes the speech in their place"`. `codec` names the codec file and its pin,
  where the pieces are decoded (`backend`, `"wasm"` or `"webgpu"`), the `codecBackend` asked (`asked`), why the
  codec is not on the GPU when `"webgpu"` was asked (`reason`: `"this browser has no WebGPU"` or `"the GPU codec
  could not be started: …"`, else `null`) and on the GPU the `adapter` (`webgpu (<adapter>)`). `backbone` is
  `SpeechBackboneReport` (see `backboneBackend`).
- **`toWav`** writes the pieces as a 16-bit PCM mono WAV file at their sample rate, converting each sample as the
  caldrix CLI's writer does, byte for byte; no samples, a sample that is not finite, or pieces of two sample rates
  are refused (`request`).
- **`createSpeechPlayer`** schedules each piece on the page's `AudioContext` where the previous one ends, or now
  if that has passed; `stop()` stops what plays and ignores later pieces, and `onState` reports the seconds queued
  and whether one is playing. The page resumes the context after a user gesture; the player never closes it.

A published speech model has run in a browser at one desk: `nineninesix/gepard-1.0` at its pinned commit, with its
pinned codec file, in headless Chromium on a CPU, on one memory, on threads and with codec workers
(the browser-gate record). Its files were a local copy held to the Hub's
listing and served at the real repo ids by a test server, not downloaded from huggingface.co; no other browser or
device has run it, and no one has judged the sound. The package's browser tests run a tiny random-weight test model
and a tiny test codec in headless Chromium: their frames equal the reference's, and the pieces equal one whole
decode.

## Making an image

`Caldrix.loadImage("dflow-2b")` loads dflow_2b, an image model, into a worker of its own, and `ImageEngine.generate`
makes an image of a prompt, on the wasm tier unless a load asks for WebGPU by name (`backend`) and with the model's int8 denoiser.

**The real model has run on the wasm tier in headless Chromium at the desk, and once on both tiers in Chromium on one Mac, each from a local hub** (the browser-gate record,
entries 189 and 206). At the desk, its 256×256 image of four steps equals, byte for byte, the one the same modules make at the desk outside a browser; at 512×512 it
ran once, with nothing to compare the pixels with. On the Mac the WebGPU tier made a 256×256 and a 512×512 image and no 832×1216 one. The whole path also runs on tiny random-weight test files (arithmetic,
not a model; entry 185). See [What has run, and where](#what-has-run-and-where).

`backend` on `loadImage` and `checkImage`, and `ImageEngine`'s, `ImageResult`'s and `ImageCheck`'s, are from caldrix.js 0.45.0 on.

```ts
class ImageEngine {
  readonly backend: "wasm" | "webgpu";
  generate(prompt: string, opts?: ImageGenerateOptions): Promise<ImageResult>;
  dispose(): Promise<void>;
}

interface ImageLoadOptions {
  offline?: boolean;
  hubBaseUrl?: string;
  backend?: "auto" | "wasm" | "webgpu";
  threads?: number;
  signal?: AbortSignal;
  assets?: LoadOptions["assets"];
  onProgress?: LoadOptions["onProgress"];
}

interface ImageCheckOptions {
  size?: `${number}x${number}`;
  promptIds?: number;
  backend?: "auto" | "wasm" | "webgpu";
  threads?: number;
  hubBaseUrl?: string;
  signal?: AbortSignal;
  assets?: LoadOptions["assets"];
}

interface ImageGenerateOptions {
  size?: `${number}x${number}`;
  steps?: number;
  guidance?: number;
  seed?: number;
  signal?: AbortSignal;
  onProgress?: (p: { step: number; steps: number }) => void;
}

interface ImageResult {
  rgba: Uint8ClampedArray<ArrayBuffer>;
  png: Uint8Array<ArrayBuffer>;
  width: number;
  height: number;
  defaulted: boolean;
  steps: number;
  guidance: number;
  seed: number;
  weights: "int8";
  threads: number;
  backend: "wasm" | "webgpu";
  adapter?: string;
}

interface ImageCheck {
  ok: true;
  model: string;
  revision: string;
  weights: "int8";
  size: { width: number; height: number };
  defaulted: boolean;
  promptIds: number;
  backend: "wasm" | "webgpu";
  threads: number;
  stages: { stage: string; bytes: number }[];
  download: { files: number; bytes: number; kept: number };
  licences: { part: string; licence: string; url: string }[];
}

type ImageCheckResult = ImageCheck | { ok: false; kind: Kind; message: string };
```

- **`loadImage`** takes `dflow-2b` or `data-archetype/dflow_2b`, at the one revision this build pins. It keeps the
  model's pinned files in the origin's private file system and opens them there, so it needs a browser that has one, with
  synchronous file access in a worker (`createSyncAccessHandle`); one without is refused (`backend`), and so is a second
  engine on the same model while the first holds its files. A file already kept is not fetched again.
- **`checkImage`** says, from the pinned config files alone, each stage's memory (`stages`), what a load keeps
  (`download`) and the licences of the model's parts. It keeps those config files too, so it needs the private file
  system as a load does. `download.bytes` is every byte a load keeps in this browser and
  `download.kept` how many of them it has kept already, the config files the check itself fetched included, so a load
  has the difference left to fetch. It takes `threads` as `loadImage` does and fits the image as a load with the same
  `threads` would run it on this page (`threads` in the answer); it starts no thread worker. It never
  rejects: a refusal is `{ ok: false, kind, message }`.
- **`licences`**, in `checkImage`'s answer, has the part, its licence's name and a link to its text for each of the
  model's three parts: the denoiser (Apache-2.0), the text encoder (Gemma Terms of Use) and the decoder's weights (DINOv3
  License). `loadImage` asks for no acknowledgement: showing them is the page's decision.
- **Refusals** carry a `kind`: `request` for an option out of range or a call the engine cannot take now, `fit` for an
  image that does not fit: one 32-bit memory per stage on the wasm tier, this adapter's limits on the WebGPU one; `digest` for a file that is not the pinned one, `validate` for one
  that is malformed, `fetch` for a download that failed, was aborted or did not fit the site's storage, and `backend` for
  what the browser lacks (a usable WebGPU adapter for `backend: "webgpu"` among it) or a worker that failed.
- Checks on one page run one after another, and a check waits for a load until the load is done with the config files,
  not for its weights. Two loads of the same model at once take turns on the config files alone: the later may then be
  refused (`backend`), as a second engine is. Neither is another tab, whose check or load may be refused the same way.
- **`generate`** resolves with the pixels (`rgba`), the same image as a PNG file (`png`), the size used and the
  options the run took. The default size is 512×512 on the wasm tier (`defaulted` says it was taken), `steps` defaults to 50 and
  `guidance` to 2.5; without a `seed` one is drawn, and the result says which. One image at a time per engine: a second while one runs is refused (`request`). Aborting
  `signal` stops it after the step under way and rejects with `request`; the engine then takes the next.
  `ImageResult.threads` says how many threads it ran on.
- **`backend`**, an option of `loadImage` and `checkImage`, is where the model runs: `"wasm"`; `"auto"` (the default),
  which is the wasm tier in this version whatever the browser has; or `"webgpu"`, asked for by name, which runs it on the
  engine worker's own WebGPU device. A `"webgpu"` load that cannot be had is refused and never run on the wasm tier
  instead: `backend` on a page with no usable adapter, on an adapter the browser reports as a software one and when the
  device does not open, `fit` when a 256×256 image is past the adapter's limits. Each image is then fitted at its
  own size before a weight is read (`fit`), and `generate` with no `size` asks for that tier's default, 832×1216. **So a
  load can succeed, the whole model downloaded, and an image then be refused (`fit`)**: under WebGPU's default limits
  832×1216 and 512×512 both are. Before `loadImage`, call `checkImage` with `backend: "webgpu"` and the size you want; it
  fetches the config files alone. A check reads the page's adapter and does not open the worker's device, so a browser
  whose workers have no WebGPU can pass the check and be refused at the load (`backend`), before anything is fetched. 1024×1024 is refused on this tier too. An image runs on one thread there whatever
  `threads` was asked, and its bytes may differ from the wasm tier's. A device that fails or is lost during an image
  rejects that image (`backend`), and the next `generate` opens a new device; when none opens, the engine ends and the
  error says to load the model again. A device that takes over two minutes to open, or to answer one call an image makes of it (a sampler step makes several), counts as failed. `ImageEngine.backend` says which tier the engine runs on, `ImageCheck.backend` and `ImageResult.backend` which it was, and
  `ImageResult.adapter`, on `"webgpu"` alone, names the adapter. The real model has run on it on one GPU, once:
  on an Apple M1 Max it made a 256×256 and a 512×512 image, and the 832×1216 one ended with no answer from the device for 120 s (see what has run, below).
- **`threads`**, an option of `loadImage`: on a cross-origin isolated page an image runs on as many threads as the
  browser reports cores, at most 8, unless `threads` gives a count (1 to 64); `threads: 1` turns threads off. On any
  other page it runs on one, whatever was asked. Threads need a shared memory: where the browser refuses it, an image
  runs on one thread when `threads` was not given, and a load that gave a count above 1 is refused (`backend`) before
  any file is asked for. A load whose thread workers do not start is refused (`backend`) too. Each stage of an image
  starts thread workers of its own, so one that does not start, or fails, can also reject a `generate` (`backend`);
  that ends the engine: dispose it and load the model again.
- **`dispose()`** releases the model and its worker, and rejects an image under way.

## Options

```ts
interface LoadOptions {
  backend?: "auto" | "webgpu" | "wasm" | "webgl";
  offline?: boolean;
  onProgress?: (p: Progress) => void;
  onStep?: (step: "engine" | "model") => void;
  hubBaseUrl?: string;
  file?: string;
  dtype?: "f32" | "bf16";
  maxContext?: number;
  memory?: "single" | "split";
  weightMemoryBytes?: number;
  expertCacheBytes?: number;
  storage?: "auto" | "f32";
  signal?: AbortSignal;
  assets?: { worker?: string | URL; hostWasm?: string | URL; fallback?: boolean; cdn?: string | URL };
}
```

- **`backend`**: `"auto"` (the default) probes the browser and picks WebGPU when an adapter is present
  and `requestDevice` succeeds, wasm otherwise; a bf16 plan goes to wasm on the page, before the worker
  starts. `"webgpu"` and `"wasm"` force a tier. `"webgl"` is declared and refused: the backend is not
  built. Under `"auto"`, a load WebGPU then refuses (a larger explicit context, a limit, a device that
  fails to open) is served by the wasm tier, and `doctor().why` says so. A quantized GGUF alias under
  `"auto"` is placed as any alias: WebGPU is probed first, and a refusal of the same kinds falls back to
  wasm.
- **Quantized aliases**: `smollm2-instruct:q4_K_M` and `smollm2-instruct:q8_0` are one GGUF file each. A
  load reads the file's header with a range request first (and `rope_freqs.weight`'s small extent as a second
  range when it lies past the header), then verifies the whole file against the
  alias's pinned sha256 before parsing it. Both tiers have their kernels; on the WebGPU tier the weights
  stay in their blocks and `doctor().storage` is `"blocks"`. What has run with them is under "What has run, and where" below.
- **`onProgress`**: called with each model file's progress, downloaded or read from this browser's cache: the
  file, the bytes loaded and the total (`null` when the size is not known), `repo` and `revision` (the repo and
  commit it is fetched from: for an adapter, its own or its base's), once the tier that serves is settled,
  `provenance` (the `model:` line of a densified load), and `source`, where the event's bytes came from:
  `"network"` (the Hub), `"cache"` (a copy in the browser's cache, read and accepted) or `"store"` (a model made
  in this browser). A file comes from one source; a cached copy that fails its check is fetched again, and that
  file's events start over from 0 as `"network"`. From the cache, a file the load reads whole reports once,
  with every byte; a file it streams reports as it is read. `source` is absent only from a worker of an earlier
  version named in `assets.worker`.
- **`onStep`**: the load's steps, each called at most once and in order, never after the load was aborted or
  failed: `"engine"` as the load starts readying its engine (the probe, the worker, the engine's `.wasm`; at
  once, and briefly, when the load takes a prepared engine), then `"model"` when the engine is ready and the
  load starts on the model. A throw from it fails the load with `request`.
- **`dtype`**: the plan's dtype, `"f32"` or `"bf16"`.
- **`storage`**: the WebGPU tier's weight storage. `"auto"` stores the block GEMM weights as f16 when the
  adapter has `shader-f16`; `"f32"` keeps them f32 on any adapter. `storage: "f32"` on a quantized alias
  is satisfied: nothing is narrowed, and the weights stay in their blocks. `doctor().storage` reports it
  (`"blocks"` for a quantized alias, `null` on wasm). `storage: "f32"` with `backend: "wasm"` is refused.
- **`maxContext`**: the context length to load at; see [the default context](#the-default-context).
- **`memory`**: where the wasm tier places a GGUF file's weights. Absent (the default), they go in the one
  memory whenever the model's context fits it, and with no `maxContext` either, a file whose context one memory
  would clamp may take split weight memories by default for a larger context (see [the default context](#the-default-context)); a single GGUF file that does not fit one memory has its weights placed in
  several memories (up to four) when the browser has multi-memory, and is refused before its body is downloaded when it does not (the message
  says the browser lacks multi-memory when the model's total is what does not fit). `"single"` asks for the one memory. `"split"` places the weights in
  several memories beside it, created before the file's body is requested; it needs a browser with
  multi-memory, and a weight memory the browser cannot create is a `fit` error naming it. Only a single
  GGUF file on the wasm tier can be split: any other load given `"split"` is a `request` error naming it;
  under `backend: "auto"` the WebGPU tier's refusal moves the load to the wasm tier, as its other refusals do (this ran
  on a software adapter, not a GPU). A split load's `doctor().line` ends with `, memory: split, ` and the number of weight memories; a one-memory
  load's line is unchanged. Placing weights in several memories has run in headless Chromium on a small test
  file (the browser-gate record, entry 71) and on one real 8B model file past 4 GiB, served by the loopback hub
  under a test repo id and loaded with no `memory` option into 2 weight memories (entry 72). In the browser test
  session that ran it, the file was not kept in the browser's cache and a second load downloaded it again.
  The package keeps a file past 64 MiB in the cache as parts of that size and
  an index (a browser may refuse one entry past a size it does not announce), and in the same session the file was
  kept and a second load read it from the cache (entry 73). The same file was kept and read back the same way in
  that browser over a profile directory and in Firefox 155, one test run each (entry 74), and in both a second
  visit, the browser closed and opened again over the same profile, read it from the cache (entry 76). Not run
  past 4 GiB: any browser but those two, any device, the WebGPU tier, a real Hub download, a
  file needing more than 2 weight memories, a weight memory of the full 4 GiB. The default context past 4 GiB in all has run in that Chromium only, split by default (entry 143).
- **`weightMemoryBytes`**: for diagnosis, the bytes each weight memory of a `memory: "split"` load may hold
  (a multiple of 64 from 128 bytes to 4 GiB; the default is 4 GiB). Refused without `memory: "split"`.
- **`expertCacheBytes`**: the most bytes the expert cache may hold on a load whose experts are read on demand: any
  split `qwen4exp` GGUF set, whatever its size (the published set among them), on the wasm tier in a browser with
  several weight memories and a load that does not ask for `memory: "single"`; the experts a step needs are read by
  range from the set's files, or from the browser's cache of them, into the weight memories' room beside the
  model's other weights. The default is what that room holds, at most every expert. A cache that cannot hold the
  experts of one step is refused at load by name, and the option is read by no load whose experts are not read on
  demand. The last delta's `usage.onDemand` counts that generation's range reads from the network and from the
  cache and its expert-cache hits and misses. The published set has run once, at the desk, in headless Chromium
  alone, from a stand-in Hub on the same machine, token-exact on 16 tokens (tokens only), with `expertCacheBytes`
  named: the default size has not run. The WebGPU tier refuses it. No speed is claimed.
- **`file`**: the GGUF file to load from a repo id, by its name at the repo's top level (`"model-Q4_K_M.gguf"`), or
  the first part of a split GGUF set the repo lists whole (`"model-NNNNN-of-NNNNN.gguf"` whose first number is 1),
  which loads the set (a `qwen4exp` set, on the wasm tier alone). A repo whose listing has no `config.json` with safetensors weights, and a
  GGUF file at its top level, is a GGUF repo, and loading it without `file` is a `request` error that names the
  candidate files (the single files first, then each split set the repo lists whole by its first part, marked as a split set read for
  Qwen4 alone), unless the repo offers one split set and no single file: that set is loaded. `mmproj*` files and a set's later parts are
  never candidates, nor is any part of a set the listing lacks a part of; naming a later part, or the first part of such a set, is refused
  in the set's own words (naming its first part, or the part the listing lacks), whatever else the repo offers. The file, and each part of a set, is fetched at the listing's resolved commit and checked against the listed size and, when the
  listing carries one, its LFS sha256 (else the Hub's `X-Linked-Etag`; a set is offered only when every part has its sha256); the config, tokenizer and chat template come
  from the file's own metadata, and a `config.json` in the repo is ignored. The weights stay in their blocks. A dense
  GGUF (`F32`, `F16`, `BF16`) defaults to an f32 plan. `file` on an alias or a safetensors repo is a `request` error.
- **`hubBaseUrl`**: where the model files and, for a repo id, the Hub listing (`/api/models/…`) are fetched from (default `https://huggingface.co`); a mirror serving only files loads aliases but not repo ids. **`offline`**
  uses only the browser's cache and fails with `fetch` for a file it lacks.
- **`signal`**: cancels the load. Before the model is loaded, an abort terminates the engine's worker
  and the load rejects with `fetch`; after the load resolves the signal is ignored.
- **`assets`**: where the package's own files come from; see [Network](#network).

## Preparing the engine before the model

```ts
type PrepareOptions = Pick<LoadOptions, "backend" | "assets" | "signal">;
interface PreparedEngine { release(): void; }

interface Progress {
  file: string;
  loaded: number;
  total: number | null;
  repo: string;
  revision: string;
  provenance?: string;
  source?: "cache" | "network" | "store";
}
```

`Caldrix.prepare` readies an engine before a model is named: the same option checks, probe and tier choice
as `load`, then the engine's worker started and its engine opened (its `.wasm` fetched and compiled), with no
model and no request but for the package's own files. The next `load` with the same `backend` and `assets`
takes it, its worker and its probe, whether it is ready yet or still starting; a `load` with other options
ends it and starts its own. `check` and `fit` never take it. It is kept until a load takes it, with no
timer; a `prepare` with the same options joins it, one with other options ends it and prepares anew.
`release()`, or an abort of its `signal`, lets go of that call's hold, and the engine is ended once nothing
holds it; once a load took it, both do nothing. It rejects with the error a load would give for the same
refusal, and with `fetch` when it was aborted or ended before it was ready. Speech does not take it.

## Checking a model before loading it

```ts
type CheckOptions = Pick<LoadOptions, "backend" | "dtype" | "maxContext" | "storage" | "hubBaseUrl" | "file" | "signal" | "assets">;
type CheckResult = { ok: true; backend: "webgpu" | "wasm"; memoryPlan?: MemoryPlan } | { ok: false; kind: Kind; message: string };
interface MemoryPlan { strategy: "single" | "split"; weightMemories: number; bytes: number; why: string; }
interface OnDemandUsage { rangesFromNetwork: number; rangesFromCache: number; expertHits: number; expertMisses: number; }

const r = await Caldrix.check("smollm2-instruct");
if (r.ok) console.log(`a load would run on ${r.backend}`);
else if (r.kind !== "fetch") console.log(`a load would be refused: ${r.message}`);
```

`Caldrix.check` says which tier a load of the model would end on in this tab, or why the load would
be refused, without loading it. It takes the same model and the same tier-deciding options as `load`,
and `assets`, so it starts the same worker and `.wasm` the load would, under the same fallback rule;
it runs the same option checks, the same probe and the same tier choice. Its worker then runs the
load only until the tier is settled: for a repo id the Hub listing (for a LoRA adapter repo, its
`adapter_config.json` and its base's Hub listing too), then `config.json` and the safetensors index
(for a GGUF file, an alias's or one named by `file`, the file's header range instead, and
`rope_freqs.weight`'s extent, at most 512 bytes, as a second range when it lies past the header), the same precheck as `load`, and on the WebGPU
tier the device open, after which the device is destroyed. It never fetches a
tokenizer file or a weight, sends no `onProgress` events, and is never `offline`. For a GGUF file on the wasm
tier, `{ ok: true }` also carries `memoryPlan`, the plan a load with the same options would take (one memory or
split weight memories, the bytes the tab would be asked for, and why; see "The default context"), before any
weight is fetched.

A `check` or `fit` that answers `ok` leaves its worker open for five seconds, and the next `check` or
`fit` with the same `assets` takes it: a list of models checked one after another starts one worker
and compiles the `.wasm` once. A refusal, an abort and a `load` each end that worker, as does a second
check answering beside one already left open.

Under `backend: "auto"` the answer is the tier the load would end on: a WebGPU refusal of the kinds
`load` falls back on (a limit, a larger explicit context, a device that fails to open) answers
`{ ok: true, backend: "wasm" }`, and a bf16 request answers wasm as `load` places it. An explicit
`"webgpu"` or `"wasm"` answers that tier or its refusal.

`check` never rejects. Every refusal is `{ ok: false, kind, message }`, with the kind and message
`load` would give: an option it refuses (an unknown backend, a `hubBaseUrl` that is not an absolute
http(s) URL, an empty model, `storage: "f32"` with `backend: "wasm"`) is `request`, a model past this
tab's limits is `fit`, and a worker that cannot start or answers out of protocol is `backend`.
`kind: "fetch"` means the answer is unknown: a file could not be fetched, or the check was aborted
through `signal` (`checking <model> was aborted`), so a load might still succeed. The CDN fallback
for the package's own files applies as on a load (off with `assets.fallback: false`), warned once per check on
the console. The files a check fetches are written to the cache, and a later load reuses them.

## Fitting a GGUF file or a repo from its recorded facts

```ts
type FitOptions = Pick<CheckOptions, "backend" | "maxContext" | "signal" | "assets">;
interface RepoFacts {
  repo: string;
  revision: string;
  config: string;
  listing: object;
  headers?: string[];
}
type RepoFitOptions = Pick<CheckOptions, "backend" | "dtype" | "maxContext" | "storage" | "signal" | "assets">;
type FitResult = { ok: true; backend: "webgpu" | "wasm"; maxContext: number | null; contextClamp: NonNullable<DoctorReport["contextClamp"]> | null; note?: string } | { ok: false; kind: Kind; message: string };

// `facts` is a `QuantFacts`: what the nightly records for one GGUF file of a repo.
const r = await Caldrix.fit(facts);
if (r.ok) console.log(`a load would run on ${r.backend} at context ${r.maxContext}`);
else if (r.kind !== "fetch") console.log(`a load would be refused: ${r.message}`);
```

`Caldrix.fit` says whether a GGUF file would load in this tab, on which tier and at what context,
from the facts recorded for it (`QuantFacts`: the file's name, size and digest, its architecture and
dimensions, the element count per tensor type, the base model (`base_model`), `general.file_type`, and the tensor table, each
tensor's name, type and dims; for a Qwen2 or Qwen3 file also `window`, its header's sliding window or `null` when the
header has none: a record of one without the key is refused as `validate`), and it fetches nothing: no Hub listing, no range and no file. It takes
`check`'s tier and context options and `assets`, runs the same option checks, probe and tier choice,
and in its worker the same precheck a load of the file runs, with the file's header replaced by the
facts; on the WebGPU tier it opens the device and destroys it again, and under `backend: "auto"` a
WebGPU refusal answers wasm as `check`'s does. `{ ok: true }` carries the tier, `maxContext` (the
context a load would plan) and `contextClamp` (the clamp's line when the default context was
clamped, else `null`), as a load's `doctor()` reports them.

A caller holding a larger record (the nightly's `web-quants.json` entry, say) passes only these keys:
an unknown key is refused as `validate`, so a page projects each entry onto them. `fit` answers the
default weight storage for the tier; a GGUF file's `FitOptions` has no `storage`, so a page that loads a
dense file with `storage: "f32"` gets `fit`'s answer for the default storage (quantized files are
unaffected). A repo's `RepoFitOptions` (below) does take `storage` and `dtype`.

`fit` also takes a repo's recorded facts (`RepoFacts`: its `config.json`, its Hub listing and, for an MLX
or Jlama Q4 checkpoint, its weight headers) and answers as `check` would, fetching nothing: no Hub
listing, no range and no file. A plain object with `config` is a `RepoFacts`; any other is a
`QuantFacts`. `config` is the file's text verbatim; `listing` is the Hub's listing at `revision` (`id`,
`sha`, `gated` and each sibling's `rfilename`, `size` and `lfs.sha256`, in its order), read by the same
parser `check` reads the fetched one with, so a gated repo, a speech model or a repo with no tokenizer is
refused as `check` refuses it; `headers`, when given, is each weight file's header JSON (the bytes after
its 8-byte length) in the order `check` reads them. `check`'s precheck then runs on them with the request
`check` sends, `dtype` and `storage` included (`RepoFitOptions`).

A key `RepoFacts` does not declare (a misspelt `headers`, say), a listing that is not `repo`'s at
`revision`, or headers that do not match the weight files or pass the sizes `check` reads, are `validate`. A repo whose weights are named by its index is `request` (these
facts carry no index), as is an adapter's, a GGUF repo's or one listing an adapter beside its model
(whose check reads the adapter's config and its base's listing).

The tensor types `fit` admits are the ones this build runs: a tensor of any other type is
`{ ok: false, kind: "architecture" }`, its name and type in the message. Facts that are not a plain
object, or are past the size a fit takes once serialised, are `request`; facts the host refuses (an
unknown or missing key, a table past the GGUF reader's caps) are `validate`; a file past this tab's
limits is `fit`, and a worker that cannot start or answers out of protocol is `backend`. `fit` never rejects; `kind: "fetch"` (an abort through `signal`, `the fit was
aborted`) leaves the answer unknown.

`fit` judges one memory only: it can refuse a GGUF file that `load` would place in several memories
(see `memory` under "Options"); `check` agrees with a load that names no `memory`. When `fit` clamped the
default context and this browser could split a load's weights by default (see "The default context"), its
answer carries `note`: `a load may take split weight memories by default and a larger context` (a record holds
no header to pack, so `fit` cannot say how much larger).

A facts admit is never a load guarantee. `check` and `load` judge the file's own header at the commit
the listing pins, and the facts cannot show what only the file holds: the values of
`rope_freqs.weight`, a missing `attention.layer_norm_rms_epsilon`, or a tensor whose bytes or element
count disagree with the table. Facts recorded from an older commit of a repo answer for that file.

## What has run, and where

Only these runs are recorded (the browser-gate record: entries 5, 8 and 9 in the browser, and for the
quantized aliases entries 10 and 11 off-browser and entries 12 and 14 in the browser, and for the adapter and
nf4 repos entry 16 off-browser and entry 17 in the browser, and for `Caldrix.check` entry 20 in the browser, and for the Try page entry 21 in the browser, and for a GGUF file in a repo entry 22, and for `Caldrix.fit` entry 24, and for images entries 59, 60 and 63, and for weights in several memories entries 71 and 72, and for images made by an image model entries 185, 189, 200 and 206, and for a chat's reasoning entry 199); nothing else is claimed.

- **Model:** SmolLM2-135M-Instruct, one prompt, 8 greedy tokens; the adapter and nf4 repos below add a
  LoRA adapter over it and SmolLM2-360M-Instruct's nf4 repo, on their fixtures' prompt. No other model or prompt.
- **Browser:** Chromium driven by Playwright, headless only: the headless shell 153.0.8010.12 on Linux
  (entries 5 and 8) and on an Apple M1 Max (entry 9), and on that Mac Playwright's full Chromium (new
  headless mode, userAgent `HeadlessChrome/153.0.0.0`) for the WebGPU tier (entry 9). No other browser.
- **wasm tier** (entry 5 on Linux, entry 9 on the Mac, with the same lines): both plan dtypes, f32 and
  bf16. The tokens equal the references' tokens. The f32 logits stayed inside the 1e-2 bound on every
  row, worst 7.796401e-4. The bf16 result rests on token equality alone; the logits were recorded, not
  gated.
- **WebGPU tier on a real adapter** (entry 9): the Mac's own, vendor `apple`, architecture `metal-3` (its
  own strings; `device` and `description` empty), with `shader-f16`. The f32 plan at f32 weight storage,
  token-exact, logits worst 6.6792103e-4 against the same 1e-2 bound; at f16 weight storage, a
  diagnostic gated by no bound, every row finite, worst 5.0272985e-4, token-exact. The product path's
  tokens equal the test worker's at both storage forms.
- **WebGPU tier on SwiftShader** (entry 8): Dawn on SwiftShader, Google's CPU Vulkan implementation,
  which is a CPU and not a GPU. The f32 plan at f32 weight storage, token-exact, logits worst
  5.874168e-4 against the same bound.
- quantized aliases: off-browser at the desk on both tiers (the browser-gate record, entries 10 and 11); in headless Chromium through `Caldrix.load` on both tiers on the pinned files, WebGPU on Dawn/SwiftShader, a CPU (entry 12); on the operator's Mac through `Caldrix.load` on both tiers, WebGPU on the Mac's own adapter, vendor `apple`, architecture `metal-3`, token-exact (entry 14).
- adapter and nf4 repos by id (a LoRA adapter over SmolLM2-135M-Instruct, and SmolLM2-360M-Instruct's bitsandbytes nf4 repo, each at a pinned sha): off-browser at the desk on both tiers (the browser-gate record, entry 16: wasm both pairs and WebGPU the LoRA pair token-exact, the f32 plan at f32 weight storage; the WebGPU nf4 pair stopped at lavapipe's storage-buffer binding limit); in headless Chromium through `Caldrix.load` by repo id on both tiers, both pairs token-exact, the f32 plan at f32 weight storage, WebGPU on Dawn/SwiftShader, a CPU (entry 17).
- `Caldrix.check`: in headless Chromium against the loopback hub (the browser-gate record, entry 20): on a repo id, check and load agreed on the wasm tier and, with WebGPU enabled in the browser, on the WebGPU tier on Dawn/SwiftShader, a CPU, and the check fetched no tokenizer file and no weight; an index past the wasm ceiling checked as `fit`, an unknown repo id as `fetch`.
- the website's Try page: in Brave on an Apple M1 Max, headed, every model on its list loaded by repo id from the real Hub on the WebGPU tier, answered one chat message and ran the agent's first chip, as the operator reported it (entry 21).
- a GGUF file in a repo by name (`file`): in headless Chromium through `Caldrix.load` against the loopback hub's tiny fixtures, on the wasm tier and on the WebGPU tier on Dawn/SwiftShader, a CPU, token-exact to the test harness's own tokens, with the name selecting the file, a digest mismatch refused as `digest`, and a header context past the wasm32 heap clamped and reported by `doctor`; off-browser, a rope-scaled quantized model token-exact on both tiers and the quantized row kernels past the grid dimension limit on lavapipe, a CPU (entry 22).
- `Caldrix.fit`: in headless Chromium against the loopback hub's tiny fixtures, on the wasm tier and on the WebGPU tier on Dawn/SwiftShader, a CPU: the committed facts of the hub's Q8_0 file and of its long-context copy answered `ok` with the tier, and the `maxContext` and `contextClamp` a load of that file reported in `doctor()`, with no request to the hub; the facts with one tensor's type changed to one this build lacks answered `architecture` naming it; off-browser, the fit from facts equals the fit from the header on every tiny fixture (entry 24).
- images on the WebAssembly tier (the browser-gate record, entries 59 and 60), in headless Chromium on Linux. SmolVLM-256M-Instruct's browser check ran on a test build of the browser host that admitted the model ahead of this version. Its first run stopped where a JPEG's image rows, from the package's own decode of the file, were further from transformers' than the check's bound allows (entry 59). The owner then amended the JPEG check to hold to that bound the rows of the reference's own decode of the file, the real file's tokens still checked, and the second run passed (entry 60): on the test page at f32, four low-detail images, the reference decode and a 13-tile high-detail image gave transformers' tokens, with every checked tile's image rows within the bound, in tile order; at bf16, two low-detail images gave transformers' tokens; through `Caldrix.load` in its worker, the four low-detail images and a `Uint8Array` gave the test page's tokens. On the build the package ships: a tiny test vision model through `Caldrix.load` on the WebAssembly tier, token-exact to transformers' tokens at both details, with tile progress, a `Uint8Array` image, a mirrored image giving other tokens, a second turn, a cancel during the tiles and the request refusals (its tokens do not show the order of the tiles or of the rows within one), and the same model on the WebGPU tier on Dawn/SwiftShader, a CPU, token-exact at both details, `backend: "auto"` serving it there.
- images on the WebGPU tier (the browser-gate record, entry 63), on the operator's Apple M1 Max in Playwright's full Chromium (new headless mode), on the Mac's own adapter, vendor `apple`, architecture `metal-3`. SmolVLM-256M-Instruct's browser check ran on a test build of the browser host that admitted the model on WebGPU ahead of this version; the version that ships it differs from that build in where the admission comes from. At f32 weight storage, checked: in the test worker three low-detail images, the reference's decode of the JPEG and a 13-tile high-detail image gave transformers' tokens, with every checked tile's image rows within the check's bound, and a WebP was refused by name; through `Caldrix.load` the three low-detail images and a `Uint8Array` gave the test worker's tokens, a call aborted at tile 2 of 13 ended with one `abort` delta, and the engine was usable after. At f16 weight storage the `Caldrix.load` cases ran as a diagnostic: their tokens were recorded, not compared.
- images made by an image model (the browser-gate record, entry 185): in headless Chromium on Linux, at the desk, against the loopback hub. On tiny random-weight test files (arithmetic, not a model), `Caldrix.loadImage` and `generate` gave three images equal, pixels and PNG byte for byte, to the ones the desk makes outside a browser, on 1, 2 and 4 threads; a second visit fetched no model file; a cancelled image, a disposed engine and a second engine on the same files behaved as described above; and a hub that served a changed byte, a short file or a whole file for a range was refused by kind, with nothing of the refused file kept. With the real dflow_2b's config files and no weight, `Caldrix.checkImage` gave the desk's memory figures at 256×256 and at the default 512×512, and refused a larger size and an overlong prompt as `fit`. The real model's weights then ran there too (entry 189): a first visit fetched what it keeps of the model's ten files from the loopback hub and a second visit nothing, and one prompt's 256×256 image of four steps equalled, pixels and PNG byte for byte, the one the same modules make at the desk outside a browser, on one thread and twice on four; one 512×512 image of four steps on four threads came back, with no reference for its pixels. On the WebGPU tier, asked for by name (entry 200), the same tiny files made images on that Chromium's software adapter (SwiftShader, a CPU and not a GPU); the package refuses a software adapter for images, so the test hid that it is one. There a lost device failed its image and the next image ran on a new device, and a cancel and a dispose ended a run. With the real model's config files and no weight, `Caldrix.checkImage` answered for 256×256, 512×512 and 832×1216 under three sets of adapter limits the test stated, as the desk computes them. The real model then ran on the WebGPU tier once (entry 206), on the operator's Apple M1 Max in Playwright's full Chromium, on the Mac's own adapter, vendor `apple`, architecture `metal-3`, from the loopback hub. Its 256×256 image of four steps differs from the one the wasm tier made on that Mac in two bytes, each by one level; its 512×512 image at the default 50 steps differs in 639 of 786,432 bytes, each by one level, from the repository's image of the same request, made outside a browser by the reference's arithmetic in f32 over the same int8 file. `Caldrix.checkImage` passed 832×1216, this tier's default size, on that adapter, and the image then failed at its first step (`backend`: the device answered nothing for 120 s); why is not established, and no image of that size has been made. Not run: an image on any other GPU, a download from the real Hub, the default 50 steps on the wasm tier, any other prompt or seed on the real model, any other browser, a page in a second tab, a browser that refuses the shared memory threads need or is out of storage for the site (stand-ins did both), an image under a bundler. No speed and no memory use is claimed.
- **Not run:** images on any other WebGPU adapter, browser or device, or at f16 weight storage as a checked form; `backend: "auto"` on a real vision model; a multi-tile image of a real model through `Caldrix.load`; any other high-detail image or a bf16 high-detail image; any real GGUF repo by id in a browser; Llama 3.2 or any model with a 128k vocabulary in a browser; a 2D-grid dispatch on a real adapter (the WebGPU row kernels past the grid dimension limit ran on lavapipe only); the WebGPU heap clamp in a browser; any other WebGPU adapter or GPU; the WebAssembly tier in a headed browser;
  the scalar (non-SIMD) wasm build in a
  browser; real-Hub digest behaviour (the runs used a loopback Hub stand-in); a real Hub listing for a repo id
  (the loopback hub served the pinned snapshots) beyond the Try page's own loads (entry 21); any browser other than
  Playwright's Chromium and Brave (entry 21); any model beyond SmolLM2-135M-Instruct and the ones in entries 12, 16, 17, 18, 19, 21, 59 and 60;
  `Caldrix.check` against a real adapter's buffer limit (its unit tests only), against the real Hub, or in any other
  browser or on any other device; `Caldrix.fit` on facts the nightly recorded for a real repo, or on a real adapter. No performance figure is recorded or claimed.

## The default context

On both tiers, a default context whose fit does not stay 64 MiB under the wasm32 heap's 4 GiB ceiling is clamped to the largest multiple of 256 whose fit does (a margin for the fit's stated, unmeasured terms; the margin itself is not yet measured; an explicit `maxContext` is held to the ceiling itself), and on WebGPU the smaller of that and the grid bound applies (`doctor()` reports it as above). The heap clamp ran in a browser on the wasm tier only, on a tiny fixture with a very large header context; on the WebGPU tier that run printed only the grid clamp (entry 22).

On the wasm tier a GGUF file loaded with neither `maxContext` nor `memory` may instead take split weight memories
by default, which leaves memory 0 the room its weights took. It does so only when one memory would clamp the model's
own context, the browser reports multi-memory, a `navigator.deviceMemory` of at least 32 and not a phone or tablet
(`navigator.userAgentData.mobile`), the file's weights can be split, and the split gives a larger context than one
memory. The load then takes the model's own context, or the largest multiple of 256 that keeps memory 0 64 MiB under
its 4 GiB and the whole load at most 5,730,690,380 bytes, the largest total a browser on record was asked for and
completed (entries 72 and 76); otherwise it keeps the one-memory clamp. A browser that does not report its memory (Firefox
among them) stays on one memory by default. Nothing you name is changed by this rule: a load naming `maxContext` or
`memory` gets the context and the memories it got before, and `memory: "single"` keeps the one-memory default (Phi-3-mini-4k's Q4
file loads at 1,024 with it, entry 143). If the browser refuses a weight memory, the host traps, or the host's
request to grow memory 0 is refused while the split load is set up, the engine ends that worker and loads the model
again on one memory at the one-memory default, and `doctor().memoryPlan.why` says so: `one memory: this browser could not create weight memory {k} of {bytes} B
({why}), so the model was loaded again on one memory at context {n}`, or `one memory: the split-memory load failed
in this browser ({why}), so the model was loaded again on one memory at context {n}`. The reload starts the load over:
`onProgress` reports its files again from the start, and a refused weight memory comes before the weights are
fetched, but a failure once they were streaming fetches the file again (from the browser's cache when the whole file
had already been checked and kept there, else from the network: a download cut short keeps nothing). That reload has
been tested with stand-ins for the browser only; no browser has refused a weight memory or memory 0's growth, or
failed a split load, in a recorded run.

`doctor().memoryPlan` says what a GGUF load on the wasm tier took (and `Caldrix.check`'s answer says it before any
weight is fetched): `strategy` (`"single"` or `"split"`), `weightMemories` (0 on one memory), `bytes` (what the tab
is asked for, the weight memories and memory 0 together, never what the browser committed) and `why`, one of:

- `split weight memories by default: context {n} (the model's own), {bytes} B in all`
- `split weight memories by default: context {n} (clamped from the model's {m}, at most {threshold} B in all by default; a larger maxContext takes more)`, `{threshold}` being that 5,730,690,380 written without commas
- `one memory: the model's context fits one memory`, `one memory: this browser reports no multi-memory`,
  `one memory: this browser does not report its memory`, `one memory: this browser reports {g} GiB of memory`,
  `one memory: this browser reports a phone or tablet`, `one memory: this file cannot be split`,
  `one memory: this file is held to one memory by default`, `one memory: split memories would not give a larger
  context`
- for a load that names its context or memory: `one memory: the named context fits one memory`, `split weight
  memories: the named context {n} does not fit one memory`, `one memory: this load was asked to use one memory`,
  `split weight memories: asked for by memory split`
- when no context fits one memory: `split weight memories: no context fits one memory`; on a load path that never
  splits: `one memory: this path does not split`
- the two reload sentences above.

A load that names neither `maxContext` nor `memory` also carries the sentence among its precheck's lines when it took
split weight memories or was clamped on one memory; when the model's own context fits one memory, or on a load path
that never splits, its lines say nothing of it, and a load that names either says it in `memoryPlan.why` alone. A split taken by default that clamps says so in `contextClamp`,
naming memory 0 and the threshold (`context {n} (clamped from the model's {m}: context {n + 256} would be past
memory 0's {ceiling} MiB less its 64 MiB margin, or the {threshold} B split memories take in all by default)`,
`{ceiling}` being memory 0's 4 GiB in MiB), and `doctor().line` ends with `, memory: split, ` and the number of weight memories, as any split load's.

Run once each, in headless Chromium on a CPU whose probe reported multi-memory, `deviceMemoryGiB` 32 and `mobile`
false (entry 143): with no `maxContext` and no `memory`, each of four files took split weight memories by default, one weight
memory each, at a larger context than one memory gave: SmolLM2-1.7B-Instruct's Q6_K file 5,632 (1,280 on one
memory in an earlier version, before the fit stopped counting a stored copy of the file; its one-memory default
under today's fit has not been read), Qwen3.5 0.8B's Q6_K file 14,592 (12,032), Nemotron Nano-4B's Q4_K_M file 5,888 (512) and Phi-3-mini-4k's
Q4 file 2,560 (1,024), each asking for at most the threshold and each giving its reference's tokens. The Lightning NemotronH file has not run under this rule. Not shown: any other
browser, Safari, any phone or tablet, a weight memory a real browser refused, what a browser commits for the memory
it grants, a total past the threshold, a weight memory of the full 4 GiB, a tab the system ends after its memory was
granted.

Without `maxContext`, the WebGPU tier clamps the context so the attention kernel's grid stays within
`maxComputeWorkgroupsPerDimension`. At the standard 65535 workgroups per dimension, SmolLM2's 8192
default context loads at 7282 (entries 8 and 9); `doctor()` reports the clamp in `contextClamp` and the
value in `maxContext`. A larger `maxContext` that the adapter's limits cannot hold is refused by WebGPU,
and `"auto"` then serves the load on wasm.

## Network

No telemetry. The network is the Hub, for the model files you asked for (for a speech model, also its pinned
codec file; for an image model, its pinned files and its decoder's, from that file's own repo), and jsdelivr, for the package's own assets when the bundle's copy fails.

- **When the fallback fires:** the worker falls back if it fails before it is ready (its script, a chunk
  or the host glue did not load, or the page refused to construct it); the `.wasm` falls back, inside
  the worker, if its fetch fails. Each asset is tried locally first and falls back independently.
- **What it fetches:** `https://cdn.jsdelivr.net/npm/@caldrix-ai/caldrix@<installed version>/dist/worker.js`
  and `.../host/caldrix_web_bg.wasm` (for a speech model, `.../host/caldrix_speech_bg.wasm`; for an image model, `.../host/caldrix_image_bg.wasm`), at the version you
  installed, so the `.wasm` matches the glue.
- **It is never silent:** it is warned once per load on the console, and `doctor().assets` reports the
  source and URL of each asset.
- **Opt out:** `assets: { fallback: false }`. An explicit `assets.worker` or `assets.hostWasm` is used as
  given, with no fallback for that asset. `assets.cdn` points the fallback at your own mirror.
- **What it trusts:** the fallback runs jsdelivr's copy of that version with your page's origin (the
  worker can fetch your origin with its credentials and read its IndexedDB and caches), and no integrity
  check is possible for a worker's module import, so a page that cannot accept that sets
  `assets.fallback: false`.
- **What has been checked:** jsdelivr serves the published package's worker, glue and WebAssembly files
  byte-identical to the npm tarball, with CORS open to any origin. After the first release was published,
  the browser fallback ran once against jsdelivr itself in headless Chromium, with the default `cdn`: a
  page whose bundle lacked the worker, and one whose bundle lacked the `.wasm`, each chatted to done
  with `doctor()` naming the jsdelivr URLs and one warning on the console. That was a one-off check at
  the desk; the committed tests point `assets.cdn` at a loopback origin and never reach jsdelivr.
- **Content-Security-Policy:** a page that uses the fallback needs `worker-src blob:` (a cross-origin
  worker starts through a same-origin module shim), `script-src` and `connect-src` for the CDN origin,
  and `'wasm-unsafe-eval'` for any WebAssembly.

## Bundlers

What ran: Vite 8.4.5 and Next.js 16.5.3 (Turbopack and webpack) with `output: "export"`, a minimal app
each, on the wasm tier with a tiny Llama fixture served from a loopback Hub, in headless Chromium. The
package's own bundler test installs the packed package into those apps and runs in CI. Those apps needed
no bundler configuration. Nothing else is claimed: other versions, other bundlers and the WebGPU tier
under a bundler have not been run. Production builds only (`vite build`, `next build`); `vite dev` and
`next dev` were not run.

- Each app ships an unused copy of the worker and (Next only) an unused copy of the host glue. The worker
  copy comes from the package's `new URL("./worker.js", import.meta.url)` literal, which it keeps so
  bundlers find the worker; the glue copy comes from wasm-bindgen's own `.wasm` URL literal inside the
  glue, which the package does not control.
- By the package's design, not run: with assets on another origin (Vite `base`, Next `assetPrefix`) the
  bundle try is cross-origin, the shim imports the raw copy of the worker whose `../host/` is not beside
  it, and every load falls back to jsdelivr. Set `assets.worker` and `assets.hostWasm` instead, serving
  the package's `dist/` and `host/` together on that origin.
- Next pages that import the package are client components.

## License

The npm package `@caldrix-ai/caldrix` (caldrix.js) is under Apache-2.0; the package carries `LICENSE`
and `NOTICE`. The compiler itself is not open source; the package ships its compiled browser host under
the package's license. Third-party components compiled into the host remain under their own licenses;
see `THIRD_PARTY_NOTICES.md` in the package.
