# caldrix run

`caldrix run <model>` compiles a model for this machine and answers one prompt with `-p`, or, without
`-p`, chats in the terminal line by line. Generation is greedy unless a sampling flag asks otherwise
([Sampling](#sampling)); the answer goes to stdout and status lines go to stderr.

## Usage

```text
caldrix run <model> [-p PROMPT] [-i IMAGE]... [--system TEXT|@FILE] [--tools @FILE] [--tool-choice auto|none|required|NAME] [--tool-constraint on|off] [--max-tokens N] [--ctx N] [--backend auto|hip|metal|nvidia|cpu] [--plain]
    [--draft-model DIR|ALIAS|REPO] [--temperature T] [--top-k N] [--top-p P] [--min-p M] [--repetition-penalty R] [--seed N]
    [serving flags]
caldrix run <pipeline> -p PROMPT -o OUT.png [--size WxH] [--seed N] [--backend auto|cpu|metal] [serving flags]
caldrix run dflow-2b -p PROMPT -o OUT.png [--size WxH] [--seed N] [--steps N] [--guidance S] [--backend auto|cpu] [serving flags]
caldrix run <speech> -p TEXT -o FILE.wav [--codec FILE] [--frames-out FILE] [--temperature T] [--top-k N]
    [--repetition-penalty R] [--seed N] [--cpu-isa ISA] [--threads N]
caldrix run <file>.cact|<repo> --audio CLIP.wav [--json] [--plain] [--max-tokens N] [--ctx N] [--backend auto|cpu] [--cpu-isa ISA] [--threads N]
```

The model comes first; flags follow it.

## The model argument

`<model>` is one of, checked in this order:

1. **A directory** holding `config.json`, a supported tokenizer ([the models page](models.md#what-is-downloaded) lists them) and
   `*.safetensors`, or an image pipeline directory holding `model_index.json`
   ([Generating an image](#generating-an-image)), or a dflow_2b directory holding `release.json` and `config.json`
   ([Generating an image with dflow_2b](#generating-an-image-with-dflow_2b)), or a speech model directory holding `gepard_config.json`
   ([Speaking text](#speaking-text)). An existing directory
   always wins. An argument starting with `./`, `/` or `~` that is neither a directory nor a
   file is refused as `no such directory`.
2. **A GGUF file's path**, a file on this machine: an argument that starts with `./`, `../` or `/`, or
   ends in `.gguf` with no `:` in it ([models.md](models.md#a-gguf-file-on-this-machine)). A file named like an alias or
   like `owner/name` is taken only with `./` in front.
3. **An alias**: `smollm2`, `smollm2-instruct` (from v0.1.2), `llama-8b`, `qwen3-0.6b`, `qwen3-8b`,
   `qwen3-30b-a3b`, `decider-0.8b`, `smolvlm-256m` or `flux2-klein-4b` (an image pipeline,
   [Generating an image](#generating-an-image)), each a Hugging Face repo pinned to a revision
   ([models.md](models.md)). `dflow-2b` names the dflow_2b image model, two Hugging Face repos each pinned to a
   revision ([Generating an image with dflow_2b](#generating-an-image-with-dflow_2b)).
4. **A Hugging Face repo id**, `owner/name` or `owner/name@revision`. Without `@revision` it is `main`.
5. **One GGUF file of a Hugging Face repo**, `owner/name[@revision]:<quant>` (`unsloth/Qwen3.5-0.8B-GGUF:Q6_K`)
   or `owner/name[@revision]:<file>.gguf` ([models.md](models.md#gguf-files-of-a-hugging-face-repo)).
6. **A Cactus archive of a Hugging Face repo**, `owner/name[@revision]:cq<width>`
   (`Cactus-Compute/gemma-4-E2B-it:cq2.54`, `Cactus-Compute/gemma-4-26B-A4B-it:cq4`) or
   `owner/name[@revision]:<file>.zip`, Gemma 4 E2B or 26B-A4B, on the `cpu` lane
   ([models.md](models.md#a-cactus-directory)).
7. **An Ollama tag**, `ollama:<name>[:<tag>]` ([models.md](models.md#ollama-tags)).
8. **A Needle 3 file**, on the `cpu` lane: by its Hub reference, `Cactus-Compute/needle3` (a repo id, as in 4) or
   `owner/name[@revision]:<file>.cact`, or by its path, one `needle3.cact` file on this machine (a name ending
   `.cact`) ([models.md](models.md#a-needle-3-file)).
9. **A Whistle file**, on the `cpu` lane and, in `caldrix run`, with `--audio` alone: by its Hub reference, `Cactus-Compute/whistle` (a repo
   id, as in 4) or `owner/name[@revision]:<file>.cact`, or by its path, one `whistle.cact` file on this machine (a name
   ending `.cact`) ([Turning a clip into text](#turning-a-clip-into-text)). `caldrix serve` takes the path alone
   ([serve.md](serve.md#transcription)).

An alias, a repo id or a repo's GGUF file is downloaded into the Hugging Face cache the first time and read from there after.
A Cactus archive is checked before its download, verified against the repo's listing and unpacked into the caldrix
cache (its `cactus/` directory), its zip deleted, and read from there after. A Needle 3 or a Whistle file is checked before its
download, verified against the repo's listing and kept in the caldrix cache (its `cact/` directory).
Anything else is refused before any download.

## One prompt

```sh
caldrix run smollm2 --backend cpu -p "The capital of France is" --max-tokens 8
```

On a Linux x86-64 machine this printed, on stdout:

```text
 the capital of the country.
```

SmolLM2-135M is a small base model that continues text. Before the answer, `caldrix` printed status lines
on stderr: that the model was already in the Hugging Face cache (a first run lists the files it downloads
instead), the compile, the lane and its settings, and, for this model, that it has no chat template, so the
prompt is sent as plain text.

With `--backend auto` (the default) one more stderr line names the lane chosen, for example
``caldrix: backend cpu (auto; `caldrix doctor` shows why)``.

## Tools

`--tools @FILE` gives the model a list of tools it may call, for one answer (`-p`):

```sh
caldrix run Qwen/Qwen2.5-0.5B-Instruct --backend cpu -p "What is the weather in Paris?" --tools @weather.json
```

`weather.json` is a JSON array of tools, each an object with a `name`, an optional `description` and optional
`parameters` (a JSON Schema object):

```json
[{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city's name"}},"required":["city"]}}]
```

On a Linux x86-64 machine this printed, on stdout, an empty line (the answer had no text of its own) and then:

```text
{"id":"call_0","name":"get_weather","arguments":{"city": "Paris"}}
```

- The model's own chat template writes the tools into the prompt, and `caldrix` reads the calls out of the
  answer. Each call is one JSON line on stdout after the answer's text, with an `id` counted from `call_0`.
  `caldrix` runs no tool: the caller does, and what it does with the result is its own.
- With `--json`, the line gains `tool_calls` and `tool_call_errors`, and `finish` is `tool_calls` when the
  model stopped by itself after calling a tool.
- On a model that writes its calls as JSON the answer is held to the tools (the tool constraint): once the
  model opens a call, each token is picked only among those that keep it a call to a tool in the
  list, with arguments that match that tool's `parameters`. The text around calls is free, and a call cut by `--max-tokens` or longer than 64 KiB is
  not held. The constraint reads a subset of JSON Schema: a tool whose `parameters` it cannot read is
  refused (`--tools: tool "r" cannot be held to its parameters: unsupported schema keyword "$ref";
  --tool-constraint off runs it unconstrained`); `parameters` absent or `{}` is any object.
- `--tool-constraint off` reads the calls without holding the answer to anything; check the arguments
  before use then. The constraint runs on the single-stream engine: a batched run refuses it
  (`--tools: the tool constraint runs on the single-stream engine and this run is batched; pass
  --tool-constraint off or --max-batch 1`). Its first use reads the model's vocabulary once, which adds
  to that answer's time.
- A call the model wrote that cannot be read (JSON that does not parse, a name the list lacks) stays in the
  answer's text, and stderr says why (`caldrix: tool call 1 was left as text: …`, the calls counted from 1
  there). A call cut off by `--max-tokens` stays in the text too, with no line on stderr.
- A tool in the file is `{"name", "description", "parameters"}` (only the name is required), or that object
  wrapped as `{"type": "function", "function": {…}}`.
- Three forms of call are read: one JSON object with a `name` and its arguments, between the model's call
  tags (Qwen and Hermes templates) or bare, and a function block between the tags
  (`<function=NAME><parameter=KEY>VALUE</parameter></function>`), each value read by the type the tool's
  `parameters` declare. A function block was read from one answer each of a Qwen3.5 0.8B Q6_K file and an
  NVIDIA-Nemotron-3-Nano-4B Q4_K_M file on the `cpu` lane; none has been read from another model's real answer.
  A model whose template takes no tools is refused
  (`this model's chat template has no tool support`), as is one whose calls take another form
  (`this model's tool call format is not supported yet`).
- The constraint does not read function blocks: a model that writes them runs unheld when `--tool-constraint`
  is not given, so check the arguments before use. `--tool-constraint on` is refused (`--tools: this model
  writes its calls as function blocks, which the tool constraint does not read; leave --tool-constraint unset or
  off to run it unconstrained`), and so are `--tool-choice required` and a tool's name (`--tools: this model
  writes its calls as function blocks, which the tool constraint does not read; a call cannot be forced on it, so
  use --tool-choice auto`).
- `--tool-choice none` sends the tools, reads no call and holds the answer to nothing; `auto` is the
  default. `required` makes the answer start inside a call to one of the tools; any other value names a
  tool, and the answer starts inside a call to it and may call only it (`--tool-choice names "N", which is
  not a declared tool` otherwise). Both need the constraint (`--tool-choice required needs the tool
  constraint`).
- At most 64 tools, and a file of at most 256 KiB.
- `--tools` needs `-p` (the chat prompt takes no tools yet) and is refused with `--raw`, with `-i` and for
  a vision model.

## Chat

Without `-p`, `caldrix run` reads one message per line after a `> ` prompt:

```sh
caldrix run qwen3-0.6b
```

- Each answer streams as it is generated, and the conversation is kept: each message is sent with the
  earlier turns through the model's chat template.
- `/reset` clears the conversation.
- When the conversation outgrows the compiled context (`--ctx`), the oldest turns are dropped, and
  stderr says how many. Room is kept for the answer: `--max-tokens` when given, else a quarter of the
  context, at most half of it.
- A single message too long for the context is refused, and the chat continues.
- A model without a chat template (a base model such as SmolLM2-135M) gets each line as plain text,
  without the conversation; stderr says so once. A base model continues text and rarely ends its own
  reply, so from v0.1.2, without `--max-tokens`, each reply stops at 256 tokens. To chat with a SmolLM2, use (from v0.1.2)
  `caldrix run smollm2-instruct` (SmolLM2-135M-Instruct), which has a chat template. It is verified on the
  CPU lane (x86-64-v3), not on Metal or AMD GPUs, and what was verified is its tokens on a plain-text
  prompt: the chat template is not exercised by any gate.
- When the model's chat template refuses a system message (`--system`, `/system`), the system text is
  placed at the top of the first user message instead, and stderr says so once.
- Ctrl-C while an answer is streaming stops that answer. Ctrl-C at the prompt exits, as does end of
  input (Ctrl-D).

## Images

A model that takes images (`smolvlm-256m`, on the `cpu`, `hip` (not on an RX 7900 XTX) and `metal` lanes; `caldrix doctor` prints `images on <lane>:`
for each lane, [doctor.md](doctor.md)) answers about a picture. `-i` attaches an image file to the first
message, and it may be given up to 8 times; in the chat, `/image PATH` attaches one to the next message.
On the `hip` lane its token gate ran through the engine and `inferno serve` on one MI300X; `caldrix run` itself
has not been exercised there. On the `metal` lane its token gate ran through the engine and `inferno serve` on one
Apple M1 Max; `caldrix run` itself has not been exercised there ([models.md](models.md#aliases)).

```sh
caldrix run smolvlm-256m -i photo.png -p "What is in this picture?"
```

On a Linux x86-64 machine on the CPU lane, `caldrix run smolvlm-256m -i wide.png -p "What is in this picture?"
--max-tokens 16 --plain` on a test image (geometric shapes on a colour gradient) printed, on stdout:

```text
 A colorful gradient background with five geometric shapes in various colors: a square, a
```

and, last on stderr, the image line:

```text
image: 512×512 ×13 tiles, 832 rows
```

- A file must be PNG or JPEG, told from its bytes, not its name, and at most 8 MiB. A WebP is refused by
  name (`WebP images are not accepted in this build; send a PNG or a JPEG`). It is read once,
  before the model is downloaded or loaded, so a refused file costs nothing; a pipe such as `-i <(curl …)`
  works.
- Each image is cut into tiles the way the HTTP API's `"detail": "auto"` does ([api.md](api.md)), and stderr
  prints one line for it, `image: 512×512 ×13 tiles, 832 rows`: the tile size, the tiles and the prompt rows
  they take. A side over 4096 pixels is refused when the image is attached.
- In the chat the images stay in the conversation: each later message is sent with them again, and they are
  decoded again for it. Past 8 images, or past `--ctx`, the oldest turns are dropped, and stderr says which
  limit dropped them. `/reset` clears the conversation and any image not yet sent.
- An image on a model that takes text only is refused (`… takes text only; -i and /image need a vision
  model`), as is `-i` with `--raw` (an image needs the chat template).

### Qwen3.5 checkpoints with a vision tower

A Qwen3.5 checkpoint that carries a vision tower (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`) opens it when the run
starts with `-i`, on the `cpu` lane only and in f32 (pass `--backend cpu` where another lane would be chosen):

```sh
caldrix run Qwen/Qwen3.5-0.8B --backend cpu -i photo.png -p "What is in this image?"
```

stderr carries `vision: qwen3.5 tower 12×768, 2×2 patches a token, tower f32, at most 1024 patches an image` and one line per image,
`image: 16×16 patches, 64 rows` (the patch grid after the checkpoint's own resize, and the prompt rows it takes).
Started without `-i` the same checkpoint runs as a text model, on any lane that runs Qwen3.5, and `/image` in
that chat says the model was opened without its vision tower and to start again with `-i`. With the tower open
the run uses no speculation, and tools are refused as for any model that takes images.

At the desk on the CPU lane (x86-64-v3), `caldrix run -i` on the published 0.8B and 2B, each from its directory,
gave the PyTorch reference's prompt ids and 16 greedy tokens with one image and with two (the reference is
transformers with its PIL-backed image processor; its default one gave the same tokens on these prompts). No
other lane. An image of more than 1,024 patches after the resize (about 512×512 pixels) is refused, because a
large image is slow ([serve.md](serve.md#qwen35-with---vision)): a 1920×1080 photo needs
`--vision-max-patches 8160` and a `--ctx` above the default, or a smaller copy.

## Generating an image

An image pipeline — a directory holding `model_index.json` (a diffusers FLUX.2 klein 4B pipeline), the
`flux2-klein-4b` alias, or a Hugging Face repo id whose file list holds `model_index.json` at its top
([models.md](models.md#image-pipelines)) — makes one PNG from one prompt. Its recorded lanes are `cpu`
and `metal`, and `--backend auto` takes `cpu` on Linux and `metal` on a Mac where the Metal lane is
usable ([doctor.md](doctor.md); `caldrix doctor` prints `image generation on <lane>:` for each lane). What has run on each lane is
below the stderr lines.

```text
caldrix run <pipeline> -p PROMPT -o OUT.png [--size WxH] [--seed N] [--backend auto|cpu|metal] [serving flags]
```

```sh
caldrix run flux2-klein-4b -p "A watercolor of a lighthouse at dawn" -o lighthouse.png --size 256x256 --seed 0
caldrix run owner/name -p "A watercolor of a lighthouse at dawn" -o lighthouse.png
```

- `-p` and `-o` are required: there is no chat and no screen. `-o` names the PNG file to write; its
  directory must exist, and the file is written whole or not at all. Its temporary file is created
  before anything is downloaded or loaded, so a directory that cannot take it is refused up front.
  Ctrl-C (or a `SIGTERM`) before the PNG is in place removes the temporary file.
- `--size WxH` (default `1024x1024`): each side a multiple of 16 and at most 4096, and `(W/16)·(H/16)`
  at most 4096; a size outside that is refused naming `--size`, never rounded.
- `--seed N` seeds the starting noise: the same seed, prompt, size and `--dtype` give the same PNG on this
  machine and build, the same bytes as `caldrix serve`'s in-process path (tested on a reduced pipeline,
  with no HTTP between; [api.md](api.md#post-v1imagesgenerations)).
  Without it a seed is drawn, and stderr names it.
- `--backend auto` takes the `cpu` lane on Linux and the `metal` lane on a Mac; `hip` is refused by name.
  `--dtype bf16` (the default) or `f32` sets the text encoder's and the denoiser's type.
- The chat flags (`-i`, `--system`, `--max-tokens`, `--draft-model`, `--raw`, `--json`) and the text
  sampling flags (whatever their value, `--temperature 0` included) are refused by name before anything
  loads.
- One model is held at a time: the text encoder is released before the denoiser loads.
- A pipeline directory, the alias and a repo id are checked for the memory the pipeline needs on the
  chosen lane before any weight loads, and one that cannot fit is refused by name; the memory check is a
  lower bound ("needs at least"), not a promise that the run fits. With `--denoiser-weights` a
  directory's check is skipped and one line says so, because the check counts the `transformer/` files
  that flag replaces.
- For the alias or a repo id, the pipeline's files are downloaded by a fixed list, with the weight files
  the repo's index files name ([models.md](models.md#image-pipelines)), and its five configuration
  files are checked, with the memory and disk it needs, before any weight file is fetched. Once downloaded, the alias
  (pinned to a commit) and a repo id given at a commit run from the cache with no request; a repo id at
  a branch is looked up again, and nothing more is downloaded.
- A Hugging Face repo id given `-o` or `--size` is looked up once: if its file list holds
  `model_index.json` at its top, it is an image pipeline, and the whole run reads the commit that list
  named; any other repo is refused as not an image pipeline, with nothing of it downloaded. Without `-o`
  or `--size` a repo id is a text model and is not looked up. The repo-id path is tested against a local
  stand-in for the Hub only.

stderr ends with two lines: `caldrix: wrote <path> (<W>x<H>, seed <N>)`, then the time of each stage
(encode, the denoising steps, decode), the time to image, the peak resident memory, and the resident
memory after each stage, as `resident after encode/denoise/decode <A>/<B>/<C> GiB`. Each of those three
is the whole process's resident memory at that point (what earlier stages left loaded included), not
the stage's own share; one that could not be read is `unavailable`, and when none could the line ends
`resident after encode/denoise/decode unavailable`. They are this run's own readings, not a benchmark.
stdout stays empty.

What has run, at the desk on the CPU lane (x86-64-v3): a 256×256 image in bf16 compared step by step
with the PyTorch reference, and a 512×512 image made with no reference; on the CPU lane the default
1024×1024 has not been run end to end. On the Metal lane, on one Apple M1 Max: `caldrix run --backend metal` made a 256×256
image in bf16, the same step-by-step comparison with the PyTorch reference held at 256×256, and a 512×512
image was made outside `caldrix run` with no reference. On that Mac `caldrix run --backend metal` has also made a
512×512 image and a default 1024×1024 image, each once; there is no reference at those sizes, so neither image
was compared with anything. The Metal lane has not been run on another Apple chip or on a Mac with less memory than that one.
No image quality or speed is claimed.

## Generating an image with dflow_2b

`dflow-2b` names dflow_2b, an image model in two Hugging Face repos, each pinned to a revision:
`data-archetype/dflow_2b` (its text encoder and its denoiser) and `data-archetype/dinac3_96` (its pixel decoder)
([models.md](models.md#dflow_2b)). The repo id `data-archetype/dflow_2b`, bare or at its pinned revision, names it
too; another revision is refused by name, and so is a `:selector` (the model has no variant to select). A directory
holding `release.json` and `config.json` (and no `model_index.json`) is dflow_2b's own layout, its decoder's
`config.json` and `decoder_v3.safetensors` in `decoder/`. It makes one PNG from one prompt on the `cpu` lane only.

```text
caldrix run dflow-2b -p PROMPT -o OUT.png [--size WxH] [--seed N] [--steps N] [--guidance S] [--weights bf16|int8] [--backend auto|cpu] [serving flags]
```

```sh
caldrix run dflow-2b -p "a red bicycle leaning against a white wall" -o bicycle.png --size 256x256 --steps 4 --seed 11
```

- `-p` and `-o` are required, as for a pipeline above: no chat, no screen, the PNG written whole or not at all, its
  temporary file created before anything is downloaded and removed by Ctrl-C (or a `SIGTERM`). A run without `-p`
  and `-o` is refused pointing at this form.
- `--size WxH`: each side a multiple of 16 and at most 4096, the largest side the PNG is written at, and `(W/16)·(H/16)`
  at most 4096 (`1024x1024` is the largest square); a size outside that is refused naming `--size`, never rounded. Without it the size is the lane's default, `512x512` on the
  `cpu` lane (`832x1216` is the default a GPU lane would take; no GPU lane runs the model).
- `--steps N`: the denoising steps, 1 to 1000; default 50.
- `--guidance S`: the guidance scale, a finite number from 0 to 30; default 2.5.
- `--weights bf16|int8`: which of the denoiser's weight files the run reads; default `bf16`. `int8` reads the
  published 8-bit weights of the denoiser's 120 linear layers from `model_int8.safetensors`, beside
  `model.safetensors` (both files are needed). Each of those layers multiplies its input, rotated in groups, by
  8-bit codes and a scale per row, and the activations stay float; the run's other stages are unchanged. The
  choice is the `cpu` lane's and dflow_2b's alone. `int8` fetches 1,913,546,368 bytes (about 1.9 GB) more than
  `bf16`, and only when asked for: a `bf16` run never fetches, opens or checks that file, so its result is the
  same whether the file is there, missing or damaged. A value other than `bf16` or `int8`, an empty one, the
  flag twice or no value is a usage error naming `--weights` (exit status 2). `--weights` on another model
  (FLUX.2 klein, a speech model or a text model) is refused by name, and `--weights int8` with a `--backend`
  other than `cpu` is refused by name before anything is fetched. `int8` on a directory without
  `model_int8.safetensors` is refused naming the file and the flag, before any weight is read (`<dir>:
  --weights int8 needs model_int8.safetensors in the model directory, and it is not there`); with the Hugging Face
  offline variable set over a snapshot that has the model but not that file, it is refused naming the file and the
  flag (`... --weights int8 needs it: run once online with --weights int8`). Its image is not the `bf16`
  image: see the readings below.
- `--seed N` seeds all of the run's noise: the same seed, prompt, size, steps and guidance give the same PNG on this
  machine and build. Without it a seed is drawn, and the stderr line names it. The same seed gives a different image
  from the reference implementation's: Inferno draws its own noise, and no seed parity with it is claimed.
- A value out of range, `--steps 0` or `--guidance nan` among them, is refused naming the flag as typed before any
  download or model file is opened; a value that is not a number is a usage error (exit status 2).
- `--backend auto` and `--backend cpu` take the `cpu` lane; `metal`, `hip` and `nvidia` are refused by name before
  any download. The model runs at f32: a `--dtype` other than `f32` is refused, and so is `--denoiser-weights`
  (FLUX.2 klein's flag). The chat flags and the text sampling flags are refused by name, as for a pipeline above.
- `--steps` and `--guidance` belong to dflow_2b alone: FLUX.2 klein refuses them by name (its preset fixes them),
  and a text model refuses them naming dflow_2b.
- The memory is checked before any download (for the alias, on its pinned file sizes; for a directory, on its files
  on disk): the largest stage held at f32, the denoiser, plus a fixed overhead, 8.45 GiB for the pinned files. Under
  `--weights int8` the denoiser's stage is twice `model.safetensors` less three times `model_int8.safetensors` (the
  quantized layers' float bytes swapped for their 8-bit ones; the 8-bit file's size stands in for its element
  count, which keeps it a lower bound), and the largest stage is taken again under the choice. The image size is
  not counted, so this is a lower bound ("needs at least"), not a promise that the run fits; a
  machine below it is refused by name. There is no force flag.
- The weights are downloaded from their publishers' two repos into the Hugging Face cache, by a fixed list of files
  whose listed sizes and SHA-256 must equal the pins before any weight is requested (the downloaded bytes are held
  to the pinned sizes, not hashed), and run from the cache after with no request. `model_int8.safetensors` is on that
  list for `--weights int8` alone, under the same checks, and the file's header and scales are checked when it is
  opened, before any weight is used. One stage is
  held at a time: the text encoder is released before the denoiser loads, and the denoiser before the decoder.

The first run that downloads the model prints its three licences on stderr, one line each. Read them before you use
the model:

- the denoiser: Apache-2.0 ([`LICENSE`](https://huggingface.co/data-archetype/dflow_2b/blob/75e625e5e7066c2e7645f9fd7f58c52c95c295d5/LICENSE));
- the text encoder: the Gemma Terms of Use ([`text_encoder/LICENSE-GEMMA.md`](https://huggingface.co/data-archetype/dflow_2b/blob/75e625e5e7066c2e7645f9fd7f58c52c95c295d5/text_encoder/LICENSE-GEMMA.md));
- the decoder's weights: the DINOv3 License ([`LICENSE-DINOV3.md`](https://huggingface.co/data-archetype/dinac3_96/blob/435bcb2ea17b47d59dd8110d1e308dd131932bd6/LICENSE-DINOV3.md)).

stderr then has one line per step, `caldrix: step <i> of <n>`, and ends with two lines: `caldrix: wrote <path>
(<W>x<H>, seed <N>, <S> steps, guidance <G>, weights <bf16 or int8>)`, where `, the CPU lane's default size` follows the size when `--size`
was not given, then the figures line klein's run prints (the time of each stage, the time to image, the peak
resident memory and the resident memory after each stage). They are this run's own readings, not a benchmark. stdout
stays empty.

What has run, at the desk on the CPU lane: on the real weights, 256×256 at four steps, with each
stage compared against the reference's own modules, and `caldrix run dflow-2b` once at 256×256, four steps, seed 11,
which wrote its PNG. The default 512×512 and 50 steps have run once at the desk through `caldrix run` (that run's peak resident
memory reading, 12.73 GiB), beside the reference's modules in f32, given the engine's own noise for that seed: the two images differ in 520 of
786,432 bytes, each by one level, and both show the same subject. `caldrix serve dflow-2b` has answered two requests
at 256×256 and four steps on the real weights. No other size or step count has run on the real weights on the `cpu` lane, nor a request
to `serve` at the defaults. No image quality or speed is claimed.

What has run with `--weights int8`, at the desk on the CPU lane, on one x86-64 machine
under load, once each, at the case above (the prompt "a red fox in the snow", 512×512, 50 steps, seed 11, guidance
2.5): the library call that `caldrix run` makes, from the published snapshots, wrote one image from the 8-bit
weights, and `caldrix run dflow-2b --weights int8` itself ran once, at 256×256 and four steps (below). These are readings, not benchmarks and not gates:

- The image is 690 of 786,432 bytes (each by one level, PSNR 78.70 dB) from the image a reference computation of the
  same weight-only arithmetic in f32 wrote, and 444,572 bytes (largest difference 213, PSNR 28.57 dB) from the
  reference's float image, and 444,535 bytes (largest 213, PSNR 28.57 dB) from the engine's own `bf16` image (that
  `bf16` image is 520 bytes from the reference's float image). The
  8-bit image is nearer the 8-bit reference than the float one by a factor of about 10^5 in summed squared byte
  difference (690 against 71,000,106), and that ordering is all the test asserts: no distance bound is set.
  The reference computation is "the reference's weight-only arithmetic in f32", not the authors' own 8-bit module,
  so it is not the published 8-bit model's output.
- The run's peak resident memory (`VmHWM`) was 6.99 GiB for `int8` and 12.71 GiB for `bf16` (one choice per
  process; the engine's `int8` image is not a committed fixture, its PNG's sha256 was
  `4dcc2fc2313668c2a1d38d59a6a63bbc40eafa0beb1c98e15db1ba8e0fb5f1ef`). These are one-run readings on a loaded desk; the precheck's bound above is a lower
  bound and not either figure.
- A `bf16` run through the same library call reproduced the committed `bf16` image byte for byte.
- `caldrix run dflow-2b --weights int8 -p "a red bicycle leaning against a white wall" --size 256x256 --steps 4
  --seed 11` ran once through the released `caldrix` binary, exit 0, and wrote a 256×256 image whose summary line
  ends `weights int8`; the same command without `--weights` ran once and ended `weights bf16`. Both pinned snapshots
  were already in the Hugging Face cache, so that run fetched nothing. Their summary lines' peak resident memory was
  5.31 GiB for `int8` and 12.25 GiB for `bf16` at that size. One run each on a loaded desk, no oracle image exists
  at that size, and nothing here is a timing, a speed comparison of the two choices or a quality claim.

In a browser, caldrix.js has run these weights on its wasm tier, in one headless Chromium at the desk
([caldrix-js.md](caldrix-js.md#what-has-run-and-where)).

Not run: any ISA row but the desk's, any other lane, the browser's WebGPU tier, a Mac, the authors' 8-bit activation
mode (only the weight-only arithmetic exists), `caldrix run dflow-2b --weights int8` at 512×512 and 50 steps, `caldrix serve` on the
real weights (the server was run on a tiny generated model and a local stand-in for the Hub), any comparison with the
reference at 256×256, a fetch of `model_int8.safetensors` from the
real Hub by `caldrix` (the file was fetched and checked by the desk's oracle download task), and the reference at
real size against the authors' 8-bit module. No int8 image quality or speed is claimed.

## Speaking text

A speech model — a Gepard 1.0 directory (it holds `gepard_config.json` beside its `config.json`), or a Hugging Face
repo id whose file list holds `gepard_config.json` — reads one text aloud into a WAV file: mono, 16-bit, at the
codec's 22,050 Hz. The model writes codec frames, drawn at random from its predictions unless `--temperature 0`
asks for the most likely ones, and NVIDIA's NanoCodec decoder turns them into sound.
It runs on the `cpu` lane only, at `f32`.

```text
caldrix run <speech> -p TEXT -o FILE.wav [--codec FILE] [--frames-out FILE] [--temperature T] [--top-k N]
    [--repetition-penalty R] [--seed N] [--cpu-isa ISA] [--threads N]
```

```sh
caldrix run ./gepard-1.0 -p "The capital of France is Paris." -o paris.wav
caldrix run nineninesix/gepard-1.0 -p "The capital of France is Paris." -o paris.wav
```

- `-p` is required, and so is `-o`, unless `--frames-out` is given for a directory (below). `-o` names the WAV file to write; its directory must exist, and the file is written
  whole or not at all. Its temporary file is created before anything loads, and Ctrl-C (or a `SIGTERM`) before the
  WAV is in place removes it.
- The codec decoder is a GGUF file. For a directory it is `nemo_nano_codec_22khz_1.89kbps_21.5fps.decoder.f16.gguf`
  beside the model, or the file `--codec FILE` names; a directory with neither is refused before the model loads,
  naming the file and the flag. For a repo id the codec its configuration names is downloaded from NVIDIA's repo at
  the commit, size and checksum `caldrix` pins for it, into the Hugging Face cache; a codec `caldrix` has no pin for
  is refused before any weight file is fetched. `--codec FILE` with a repo id uses that file instead.
- The codec is checked against the model's configuration (its sample rate, codebook count and levels) before the
  model loads, and a pair that disagrees is refused naming both values.
- `--frames-out FILE` also writes the codec frames as JSON; for a directory it may be given alone, with no `-o`.
  With both, each file is written whole, the WAV first.
- A repo id needs the Hub to tell it apart from a text model, so it is refused when run offline. The repo-id
  path is tested against a local stand-in for the Hub only.
- Each frame holds one code from each of the model's 32 heads, and each head's code is drawn on its own, with
  the knobs below applied to that head's scores:
  - `--temperature T` divides the scores by `T` before the draw. It is `0`, or a finite value from `0.01` to
    `100`; the default is `0.3`, the model authors' configured temperature. `--temperature 0` draws nothing and
    picks the most likely code.
  - `--top-k N` keeps only the head's `N` most likely codes, and every code tied with the `N`th (`0`, the
    default, keeps all; `N` past the head's code count keeps all). With no penalty, `--top-k 1` picks the most likely
    code at any temperature. With `--temperature 0` (greedy) `--top-k` and `--seed` have no effect.
  - `--repetition-penalty R` divides a positive score, and multiplies a negative one, by `R` for each code that
    head picked in the last 32 frames (finite, `> 0`; `1`, the default, is off). With `--temperature 0` only `1`
    is accepted. A penalty so large or so small that a score overflows is refused when the frame is
    drawn, naming the head.
  - `--seed N` seeds the draws: the same text, knobs and seed write the same WAV on this machine and build.
    Without it the seed is fresh entropy. A run that draws prints its seed, given or not, on the startup line
    on stderr (`decoding temperature 0.3 top-k 0 repetition-penalty 1 over 32 frames seed <N>`; a run at
    `--temperature 0` prints `decoding greedy`), and writes it in the `--frames-out` JSON's `decoding` object.
- A knob out of its range is refused by name before anything loads, and so are `--top-p` and `--min-p`: the
  speech reference samples with `--temperature`, `--top-k` and `--repetition-penalty` only.
- The chat flags and every lane but `cpu` are refused by name before anything loads.

stderr ends with `caldrix: wrote <path> (<N> samples at <rate> Hz, <S> s)`; the length in seconds is the sample
count over the rate, not a measurement. stdout stays empty.

What has run, at the desk on the CPU lane (x86-64-v3): `caldrix run` on a Gepard 1.0 directory wrote a WAV for one
sentence, "The capital of France is Paris.", and nothing else has been run through `caldrix run` this way. For that
sentence the greedy codec frames equal the authors' reference runner's. Its samples are at most one 16-bit level from
NVIDIA's decoder run on the same frames over the same F16 weights (the published decoder file's, widened). NVIDIA's
decoder over its original f32 weights differs from that by up to 6 levels on this sentence, because the published
file rounded those weights to F16. No sound quality or speed is claimed.

## Turning a clip into text

Whistle, Cactus Compute's speech-to-text model, turns one recorded clip into text. It is one `.cact` file, which
`caldrix` fetches by its Hub reference or reads by its path ([models.md](models.md#a-whistle-file)); it runs on the `cpu`
lane only, at `f32`, and `--backend auto` takes that lane.

```sh
caldrix run Cactus-Compute/whistle --audio clip.wav
caldrix run ./whistle.cact --audio clip.wav
caldrix run ./whistle.cact --audio clip.wav --json
```

- **The clip** is a WAV file with one channel, at 16,000 Hz, of 16-bit PCM or 32-bit float samples, from 400 samples
  (a fortieth of a second) to 480,000 (30 seconds). Nothing is resampled, mixed down, cut or made louder: any other
  file is refused, saying what was found (`44100 Hz, not 16000`, `2 channels, not one`), before a weight is read and before a
  file named by its reference is downloaded.
- **stdout** has the text alone; a control character in it other than a line break or a tab is left out. The language goes
  to stderr (`caldrix: language: en`). The model chooses it, among English, German, French, Spanish, Italian, Dutch and
  Polish; it cannot be given.
- **`--json`** prints one JSON line instead: `prompt_ids`; `tokens`, the language tag's id and then the text's;
  `text`; `language`; `finish`, `stop` when the model ended the text and `length` when the context or `--max-tokens`
  did; and `eos_token`, the id of the model's end mark whichever `finish` is. Control characters in it are written as
  escapes, and a file whose language tag holds one from U+007F to U+009F is refused with `--json`.
- `--ctx` is the model's own 320 positions unless you give fewer; more is refused. `--max-tokens` counts the language tag
  and the end mark too.
- The memory is checked before a weight is read, for a clip of 30 seconds whatever the clip's length; for a reference,
  before the download, and the free disk space with it.
- Beside those, only `--dtype f32`, `--threads`, `--cpu-isa` and `--plain` (which changes nothing here) are taken. `-p`, `-i`, `-o`, `--system`, `--tools`,
  `--raw`, the sampling flags (`--temperature 0` too), speculation and `--weight-budget` are refused by name, and
  every other model refuses `--audio`.

`caldrix serve ./whistle.cact` answers the same clips over HTTP ([serve.md](serve.md#transcription)).

Not there yet: `caldrix serve` by a Hub reference, any GPU lane, the browser, clips over 30 seconds, streaming,
word timestamps, and a list of words to listen for. What has run, and how the text can differ from the publisher's own runtime, is in
[models.md](models.md#a-whistle-file).

## Flags

| Flag | Meaning | Default |
| --- | --- | --- |
| `-p PROMPT`, `--prompt PROMPT` | answer this prompt and exit | chat |
| `-o OUT.png`, `--output OUT.png` | an image pipeline, dflow_2b or a speech model only: write the PNG ([Generating an image](#generating-an-image)) or the WAV ([Speaking text](#speaking-text)) here | none; required for a pipeline and dflow_2b, and for a speech model without `--frames-out` |
| `--codec FILE` | a speech model only: the codec decoder GGUF to decode with | the file beside the model; for a repo id, the pinned codec |
| `--frames-out FILE` | a speech model only: also write the codec frames as JSON | none |
| `--audio CLIP.wav` | a Whistle file only: the clip to turn into text ([Turning a clip into text](#turning-a-clip-into-text)) | none; required for a Whistle file |
| `--size WxH` | an image pipeline or dflow_2b only: the image's width and height, each a multiple of 16 | `1024x1024`; for dflow_2b, `512x512` on the `cpu` lane ([Generating an image with dflow_2b](#generating-an-image-with-dflow_2b)) |
| `--steps N` | dflow_2b only: the denoising steps, 1 to 1000 | `50` |
| `--guidance S` | dflow_2b only: the guidance scale, 0 to 30 | `2.5` |
| `--weights bf16\|int8` | dflow_2b only, `cpu` lane: which denoiser weights to read; `int8` needs `model_int8.safetensors` too (1.9 GB more to fetch) ([Generating an image with dflow_2b](#generating-an-image-with-dflow_2b)) | `bf16` |
| `-i IMAGE`, `--image IMAGE` | attach a PNG or JPEG file to the first message; repeatable, up to 8 ([Images](#images)) | none |
| `--tools @FILE` | with `-p`: the tools the model may call, a JSON array in `FILE` ([Tools](#tools)) | none |
| `--tool-choice auto\|none\|required\|NAME` | with `--tools`: `none` reads no call from the answer; `required` or a tool's name forces a call | `auto` |
| `--tool-constraint on\|off` | with `--tools`: hold the answer to the tools ([Tools](#tools)) | `on`; not held where the model writes function blocks |
| `--max-tokens N` | stop after `N` new tokens (a positive integer) | until the end-of-sequence token or a full context; from v0.1.2, 256 tokens for a model without a chat template |
| `--ctx N` | the compiled context length, in tokens | `2048`; for a Whistle file, the model's `320` |
| `--backend auto\|hip\|metal\|nvidia\|cpu` | the lane: AMD GPU, Apple GPU, NVIDIA GPU or CPU | `auto`: the first usable of `metal`, `hip`, `cpu`; ahead of `hip` and `cpu`, an NVIDIA GPU for a dense Llama, Qwen3 or Qwen2 model in a local directory that fits its free memory ([doctor.md](doctor.md#nvidia)) |
| `--draft-model DIR\|ALIAS\|REPO` | speculate with this draft model: a directory, an alias or a Hugging Face repo ([Speculative decoding](#speculative-decoding)) | none |
| `--temperature T` | sample the next token at temperature `T` (finite, `>= 0`; `0` picks the most likely token); for a speech model, each head's code ([Speaking text](#speaking-text)) | `0`; for a speech model, `0.3` |
| `--top-k N` | keep only the `N` most likely tokens (`0` keeps all); for a speech model, codes per head | `0` |
| `--top-p P` | keep the smallest set of tokens whose probability adds up to `P` (`0 < P <= 1`; `1` keeps all); refused for a speech model | `1` |
| `--min-p M` | drop tokens whose probability is below `M` times the most likely token's (`0 <= M <= 1`); refused for a speech model | `0` |
| `--repetition-penalty R` | divide the score of each token already in the last 64 tokens of prompt and reply by `R` (finite, `> 0`; `1` is off); for a speech model, each head's codes of the last 32 frames | `1` |
| `--seed N` | seed the random draw, so the same prompt gives the same reply on this machine and build; a speech run prints the seed it used | fresh entropy per reply |

Any other flag goes to Inferno's serving library, which checks it: `--dtype`, `--threads`, `--cpu-isa`,
`--weight-budget` and the rest are the serving flags in [serve.md](serve.md#flags). A flag is checked, and the
lane chosen, before any download starts.

## Speculative decoding

`--draft-model` names a small model that guesses tokens ahead of the main one; the main model checks the
guesses, and a greedy reply is the same tokens plain decoding gives. One exception is recorded: on the `metal`
lane at bf16 the check runs a different order of arithmetic from plain decoding, and where plain decoding's own
top two choices lie within rounding of each other the reply can take the other one from that point on. It works
on a lane that can check a draft: `caldrix doctor` prints `speculation=yes` or `speculation=no` on each lane line
([doctor.md](doctor.md)), and today every lane says `yes` (on `nvidia` by the explicit `--backend nvidia`: `auto` does not
put a model with a named draft on an NVIDIA card) but `hip` with an RX 7900 XTX, where only your own flags turn
speculation on (below).

- Before any download, a draft the model index describes must pass the architecture gate and, when the index
  also holds the main model, fit beside it: in memory with both models resident, and on disk, where the draft's
  own download is compared with the free space (the main model's download still to come is not counted). A
  draft named as a directory, or a Hub draft the index does not describe at that revision, gets neither check
  from `caldrix`; Inferno's serving library checks it when it loads it. Once the draft's files are fetched, its
  tokenizer must match the main model's.
- A suggested draft that fails the gate or the fit is passed over for the next candidate. A draft that cannot
  be fetched, whose tokenizer differs, or that fails to load is not replaced. None of this stops the run:
  stderr names the draft and why, and the run speculates with n-gram lookup (guesses taken from the text
  already in the conversation) instead.
- Without `--draft-model`, `caldrix` chooses a draft by itself from the model index only on the AMD lane with an
  MI300X, which can check a draft (on an RX 7900 XTX it chooses none); on the `cpu` lane a draft is used only when you name it. On the `metal` lane, without
  `--draft-model`, `caldrix` fetches no draft and speculates with n-gram lookup; `--speculate off` turns that off. `caldrix models drafts <repo>` lists the candidates the index knows ([models.md](models.md)).
- On an RX 7900 XTX speculation is off unless you ask for it: `--backend hip` (`--backend auto` does not choose this
  card) with `--speculate draft --draft DIR`, a draft model's directory, or with `--speculate ngram`, and
  `--max-batch 1` in both cases; without `--max-batch 1` it is refused at start. For example:
  `caldrix run qwen3-0.6b --backend hip --speculate ngram --max-batch 1`. The main model must be a dense Llama-family or Qwen3 model: one whose weights stay quantized is refused before it
  loads. Inferno's tests of this each passed once on a rented card, for Qwen3-0.6B, at f32 and at the default bf16: the engine's, and `caldrix`'s own with the model as its own draft. `--speculate auto` turns itself off there, and a
  `--draft-model` you name is not used, with stderr naming the flags to pass instead.
- A suggested draft that was turned off on this machine in an earlier run is not tried again for the same
  model. A draft you name with `--draft-model` is still tried, and stderr says it lost last time.
- A model that takes images never takes a draft step: `caldrix` fetches no draft for it, and a `--draft-model` you
  name is not used, with stderr saying why.
- Speculation runs one request at a time and over weights held resident. With `--max-batch` other than `1`, or with
  `--weight-budget`, the speculation `caldrix` chooses by itself and `--speculate auto` stay off, and an explicit
  `--speculate draft` or `--speculate ngram` is refused at start, on every lane. Pool members do not speculate, and an Ollama model is not a draft.

Nothing here claims a speed-up: no speed has been measured.

## Sampling

Without a sampling flag every reply is greedy: each token is the most likely one, and the same
prompt gives the same reply. The six flags above turn sampling on. The penalty is applied first,
then `--top-k`, `--top-p` and `--min-p` cut the candidates, then `--temperature` reshapes what is
left and one token is drawn. `--temperature 0` with a penalty keeps the most likely token after the
penalty, with no random draw. On the AMD lane the GPU picks the token, in the same order but with
its own draw, so a seed's reply there can differ from the CPU's pick; `--sampler host` picks on the CPU
([api.md](api.md#sampling)). A value out of range is refused by name before any download starts.

In the chat, the same knobs are commands, applied from the next reply on (a reply already streaming
is not touched, and `/reset` leaves them alone):

```text
/temperature T   /top-k N   /top-p P   /min-p M   /repetition-penalty R   /seed N
```

Each takes a value, `off` (back to its default), or nothing (print its current value); `/sampling`
prints all six on one line.

## Refused flags

| Flag | Why |
| --- | --- |
| `--port`, `--host`, `--admin`, `--admin-port` | `caldrix run` serves no HTTP; use `caldrix serve` |
| `--model-dir` | give the model as the first argument |
| `--backend host` | the serving library's off-hardware test backend; `caldrix` does not expose it |

## Exit status

| Status | When |
| --- | --- |
| `0` | the answer finished, or the chat ended |
| `1` | anything refused or failing after `caldrix`'s own argument check: a model that cannot be resolved or downloaded, an unusable lane, a serving flag the server refuses (`--dtype f16`, `--threads 0`), or the engine; the reason is on stderr |
| `2` | a flag `caldrix` itself refuses ([Refused flags](#refused-flags), a bad `--backend` or `--max-tokens` value, a flag missing its value), a missing or misplaced model argument, or a refused `-i` image ([Images](#images)) |
| `130` | interrupted with Ctrl-C |
