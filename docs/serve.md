# caldrix serve

`caldrix serve <model>` compiles a model for this machine and serves it over an OpenAI-compatible HTTP API
on `http://127.0.0.1:8425`. It takes the same model argument as `caldrix run`, and every serving flag of
Inferno's server; the endpoints are in [api.md](api.md).

## Usage

```text
caldrix serve <model> [--port 8425] [--host 127.0.0.1] [--ctx N] [--backend auto|hip|metal|nvidia|cpu] [serving flags]
```

The model comes first: a directory, a GGUF file's path, an alias or a Hugging Face repo id `owner/name[@revision]`
([run.md](run.md#the-model-argument), [models.md](models.md)). `--backend` picks the lane as in
`caldrix run` ([doctor.md](doctor.md)), and `--ctx N` is `--max-context N`.

## An exchange

```sh
caldrix serve qwen3-0.6b --backend cpu
```

Once the server is up, stderr ends with the line `caldrix: serving Qwen/Qwen3-0.6B on http://127.0.0.1:8425`.
From another terminal:

```sh
curl http://localhost:8425/v1/models
```

```text
{"data":[{"id":"Qwen/Qwen3-0.6B","object":"model","owned_by":"inferno"}],"object":"list"}
```

```sh
curl http://localhost:8425/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 16}'
```

```text
{"choices":[{"finish_reason":"length","index":0,"message":{"content":"","reasoning_content":"Okay, the user is asking for the capital of France. I know","role":"assistant"}}],"created":1798703550,"id":"chatcmpl-1","model":"Qwen/Qwen3-0.6B","object":"chat.completion","usage":{"completion_tokens":16,"prompt_tokens":15,"total_tokens":31}}
```

The model reasons before it answers, and here `max_tokens` cut it inside its reasoning, so `content` is empty
([Reasoning](api.md#reasoning)). Both exchanges were captured on a
Linux x86-64 machine on the CPU lane. The model name in a request must be the
name the server answers to: the repo id for an alias or a repo id, the directory's name for a directory,
or `--served-name`. Ctrl-C stops the server.

## Defaults and your flags

`caldrix serve` starts Inferno's server with its own defaults first and your flags after them:

```text
--model-dir <the model's directory> --backend <the lane> --served-name <the repo id or directory name> --max-context 2048 --port 8425
```

Where a flag is given twice, the last one wins, so any of your flags overrides the default. `--model-dir`
is the one you cannot give: the model is the first argument.

## Flags

Every flag Inferno's server parses, with the default `caldrix serve` runs it at. Each is checked before any
download starts.

| Flag | Meaning | Default |
| --- | --- | --- |
| `--port N` | the HTTP port; `0` takes any free port | `8425` |
| `--host ADDR` | the address to listen on | `127.0.0.1` |
| `--served-name NAME` | the model name the API answers to | the repo id, or the directory's name |
| `--max-context N` (or `--ctx N`) | the compiled context length, in tokens | `2048` |
| `--dtype bf16\|f32` | the type the model is compiled in | `bf16`; `f32` for a quantized model, which refuses `bf16` |
| `--queue-depth N` | requests that may wait for the engine; past it a request gets `429` | `8` |
| `--max-batch 1\|8` | requests decoded together; `8` only on the AMD lane | `8` on the AMD lane; `1` on `metal` and `cpu`, with `--weight-budget`, with `--admin` and for a quantized model, which refuses `8` |
| `--admission fill\|one` | how prompts are admitted between decode steps: `fill` admits into every free slot, `one` at most one per loop iteration | `fill` |
| `--prefill-grid off\|on` | AMD lane only: run each prompt's prefill as one persistent train beside the decode step; `on` needs `--prefill-attention tiles`, `--prefill-gemm inferno`, `--max-batch 8`, bf16, resident weights and a dense Llama model, and is refused otherwise, naming the other flag | `off` |
| `--threads N` | `cpu` only: the size of the thread pool | the physical cores, capped by a cgroup CPU quota |
| `--cpu-isa ROW` | `cpu` only: the instruction-set row to compile for (`x86-64-v2`, `x86-64-v3`, `x86-64-v4`), at or below the probed one | the probed row |
| `--weight-budget BYTES` | stream the weights through this much memory instead of holding them all (`5g`, `4500m` or a byte count); refused on the AMD lane, and on the `nvidia` lane for any model but a mixture of experts | every weight resident |
| `--expert-host-budget BYTES` | with `--weight-budget` on `--backend nvidia`: host memory that keeps the expert weights already read from disk, so an expert the card no longer holds is not read again (`18g`, a byte count); it must hold at least one token's experts, else refused | none: an expert the card does not hold is read from disk |
| `--weight-ring N` | with `--weight-budget`: slots in the streaming ring, at least `2` | `2` |
| `--weight-pin N` | with `--weight-budget`: at most this many layers held resident | no cap |
| `--weight-pins spread\|prefix` | with `--weight-budget`: which layers are held resident, spread over the stack or the first ones | `spread` |
| `--weight-digest every-fill\|at-open` | with `--weight-budget`: `every-fill` compares each fill of a layer, the tail or an expert, and each embedding row a token gathers, with its first fill; `at-open` compares nothing after the first. Without `--weight-budget`, `every-fill` holds each session rebuilt after a job error to the first session's weights, refusing one whose bytes differ by the layer's or tail's name; the next request rebuilds again, and serves once the bytes read match. A candidate built under `--admin` is not held to them, and after a promote later rebuilds are held to the same digests. `at-open` is refused without `--weight-budget` | `every-fill` with `--weight-budget`; off without |
| `--telemetry off\|host\|sampled` | how much of each request's timing is recorded for `/metrics` and `/debug/requests` | `sampled` |
| `--device-sample-period N` | with `sampled`: device timing on one step in `N` | `8` |
| `--device-sample-offset N` | with `sampled`: which step of each period, below the period | `4` |
| `--telemetry-log FILE` | append each request's telemetry record to `FILE` | none |
| `--batch-gemv rows\|x2\|x4` | AMD lane only: the batched GEMV kernel's spelling; `x4` is refused when the plan compiles | `rows` |
| `--tail generated` | AMD lane only: the output-layer kernel's spelling | `generated` |
| `--prefill-attention rows\|tiles` | AMD lane only: the prefill attention kernel's spelling; `tiles` needs `--max-batch 8`, a bf16 Llama model and, with `--prefill-chunk N`, `N` a multiple of 32, and is refused otherwise | `rows` |
| `--batch-attention rows\|grouped` | AMD lane only: the batched attention kernels' spelling | `rows` |
| `--sampler device\|host` | AMD lane only, with `--max-batch 8`: where a sampled token is picked, on the GPU or on the CPU ([api.md](api.md#sampling)) | `device` |
| `--weights bf16\|int8` | dflow_2b only, `cpu` lane: which denoiser weights the server reads for every request; `int8` needs `model_int8.safetensors` beside `model.safetensors` (1.9 GB more to fetch) ([dflow_2b](#dflow_2b)) | `bf16` |
| `--denoiser-weights FILE` | an image pipeline only: read the denoiser from this GGUF file instead of `transformer/`; it runs in f32 ([An image pipeline](#an-image-pipeline)) | the pipeline's `transformer/` |
| `--draft-model DIR\|ALIAS\|REPO` | speculate with this draft model on a lane that can check a draft (`speculation=yes` in [doctor.md](doctor.md)); a draft that fails its checks falls back to n-gram lookup, with a stderr line ([run.md](run.md#speculative-decoding)) | none |
| `--vision` | open a Qwen3.5 checkpoint's vision tower, so chat requests may carry image parts; `--backend cpu` only ([Qwen3.5 with `--vision`](#qwen35-with---vision)) | off |
| `--vision-max-patches N` | with `--vision`: the most 16-pixel patches one image may be after the checkpoint's own resize; a larger image is a `400`; refused by name on a server that opens no tower with `--vision` ([Qwen3.5 with `--vision`](#qwen35-with---vision)) | `1024` |
| `--admin` | open the variant-swap admin endpoint, on loopback only; needs `--admin-port` | off |
| `--admin-port N` | the admin endpoint's port, different from `--port` | none |
| `--shadow-ring N` | with `--admin`: recent requests kept to check a candidate variant against | `8` |
| `--shadow-requests N` | with `--admin`: requests a candidate must match before it serves | `4` |
| `--shadow-timeout SECONDS` | with `--admin`: how long a candidate has to match | `600` |
| `--temperature T`, `--top-k N`, `--top-p P`, `--min-p M`, `--repetition-penalty R`, `--seed N` | the server's default sampling settings, the same knobs as [run.md](run.md#sampling); a request's own fields override them ([api.md](api.md#sampling)) | greedy (`0`, `0`, `1`, `0`, `1`, fresh entropy) |

With `--weight-budget`, a streamed run reads the model's own files and keeps no copy of them; a file whose length or
modification time changes during a run refuses the next fill. Pinned layers, the tail and experts kept by
`--expert-host-budget` are not read again, so a change to their bytes goes unnoticed. The two flags earlier versions took for the copy are refused by name
([troubleshooting.md](troubleshooting.md#a-flag-that-is-no-longer-read)).

The kernel flags (`--batch-gemv`, `--tail`, `--prefill-attention`, `--batch-attention`, `--sampler`) are
refused on the `metal` and `cpu` lanes. The `--admin` flags are refused on the `cpu` lane and with `--weight-budget`.
The sampling flags set the server's defaults for every request; a request's own `temperature`, `top_p`,
`top_k`, `min_p`, `repetition_penalty` and `seed` override them per call ([api.md](api.md#sampling)).

## A vision model

`caldrix serve smolvlm-256m --backend cpu` serves SmolVLM-256M, which takes image parts in a chat message
([api.md](api.md)); at startup stderr carries the line `vision: siglip 12×768, 64 tokens/tile, tower f32`. It runs on the
`cpu`, `hip` (not on an RX 7900 XTX) and `metal` lanes, one request at a time, from its safetensors weights held resident; on `hip` a startup line
says the default `--max-batch` is lowered from 8 to 1. On the `hip` lane `inferno serve` served it on one MI300X;
`caldrix serve` itself has not been exercised there. On the `metal` lane `inferno serve` served it on one Apple M1 Max;
`caldrix serve` itself has not been exercised there ([models.md](models.md#aliases)).

- `--dtype bf16` (the default) runs the text model in bf16; `--dtype f32` runs it in f32. The vision tower
  runs in f32 at either, and its output enters the text model in the text model's type.
- Refused by name at startup, each naming the vision tower: `--max-batch` above `1`, `--weight-budget`, a
  kernel flag (`--batch-gemv`, `--tail`, `--prefill-attention`, `--batch-attention`, `--sampler`) at other than
  its default, `--admin`, `--speculate draft` and `--speculate ngram`, and a GGUF file
  or quantized weights.
- It decodes without speculation, and `caldrix` adds no speculation flag or draft for it. If `--speculate auto`
  is passed, a startup line says speculation is off and why; `--speculate draft` and `--speculate ngram` are refused.
- Its request body limit is 32 MiB, on every route, and at most 2 requests decode images at once
  ([api.md](api.md)).

### Qwen3.5 with `--vision`

A Qwen3.5 checkpoint that carries a vision tower (`Qwen3_5ForConditionalGeneration` with a `vision_config`, such
as `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B`) is served as a text model unless `--vision` is passed:
`caldrix serve <model> --backend cpu --vision` opens the tower, and chat requests may then carry image parts
([api.md](api.md)). At startup stderr carries the line `vision: qwen3.5 tower 12×768, 2×2 patches a token, tower f32, at most 1024 patches an image`
(the 0.8B's).

- It runs on the `cpu` lane only, in f32 (the default with `--vision`), one request at a time. Refused by name
  at startup, each naming `--vision` and the vision tower: another `--backend`, `--dtype` other than `f32`, a
  GGUF file or quantized weights, an adapter, `--weight-budget`, `--speculate draft` and `--speculate ngram`,
  and a checkpoint with no tower.
- It decodes without speculation; if `--speculate auto` is passed, a startup line says speculation is off.
- A request without an image part is the text model's request: tools, prefix reuse and
  `chat_template_kwargs.enable_thinking` work as without `--vision`. A request with an image part takes no
  `tools` (a `400`, "tools are not supported on a request with an image yet") and reuses no held prefix.
- Each image becomes one prompt token per 2×2 block of its 16-pixel patches after the checkpoint's own resize,
  which scales a small image up to at least 65,536 pixels: a 224×224 image takes 64 tokens, a 640×160 one 100,
  and a larger image more. A request whose prompt and image tokens pass `--max-context` is refused before any
  image is decoded. `detail` is accepted and changes nothing: the server does not shrink an image. A video part
  is a `400`.
- An image of more than 1,024 patches after that resize (a 512×512 image is 1,024 patches, 256 tokens) is a
  `400` on its part naming its patch grid and the limit, for example "the image is 68 x 120 patches (8160) once
  resized, above this server's limit of 1024 patches an image; send it smaller". It is decided from the image's
  header, before anything is decoded. `--vision-max-patches N` sets another limit: a 1920×1080 photo (8,160
  patches, 2,040 tokens) needs `--vision-max-patches 8160` and a `--max-context` with room for it. The server
  refuses and never shrinks, so every image it takes gets the reference's tokens.
- The limit is there because a large image is slow, and a request cannot be stopped while the tower runs on an
  image. The tower's time grows faster than the patch count: on the 0.8B at the desk it took about 10 s at
  1,024 patches, about 1 minute at 4,096 and almost 4 minutes at 7,600 (probe readings, one run each).
- Without `--vision` an image part is a `400`, "this model takes text only".

At the desk on the CPU lane (x86-64-v3), `inferno serve --vision` on the published 0.8B and 2B answered a
request with one image, one with two and one with none with the PyTorch reference's 16 greedy tokens, in-process
(no HTTP socket). The reference is transformers with its PIL-backed image processor, which the server's
preprocessing equals pixel for pixel; under transformers' default image processor the reference gave the same
tokens on these requests. No other lane, and not the browser.

## An image pipeline

`caldrix serve` on a directory holding `model_index.json` (a diffusers FLUX.2 klein 4B pipeline) serves
[`POST /v1/images/generations`](api.md#post-v1imagesgenerations) instead of the text endpoints. The
pipeline's recorded lanes are `cpu` and `metal`, and `--backend auto` takes `cpu` on Linux and `metal` on a
Mac where the Metal lane is usable ([doctor.md](doctor.md)). The
Metal lane's record is on one Apple M1 Max ([run.md](run.md#generating-an-image)): there this endpoint
answered one request at 256×256, once, and its image was byte for byte the one `caldrix run` wrote. It has
not been run there with more than one request or with requests at once, nor on another Apple chip or on a
Mac with less memory than that one. `caldrix serve flux2-klein-4b` downloads the
alias as `caldrix run` does ([run.md](run.md#generating-an-image)), its memory check counting the text encoder
kept resident beside the denoiser, then serves the download as a pipeline directory; once downloaded it is
served from the cache with no request. `caldrix serve owner/name` does the same for a Hugging Face repo
whose file list holds `model_index.json` at its top, at the commit that list named. `caldrix` tells a
pipeline from a text model by the first file list it reads for a text model anyway, so serving a text
model makes no extra request. A pipeline directory
takes the same memory check before any weight loads; the check is a lower bound ("needs at least"), and a
pipeline that cannot fit the lane is refused by name. With `--denoiser-weights` a directory's check is
skipped and one line says so, because the check counts the `transformer/` files that flag replaces. The alias and repo-id paths are tested against a local stand-in for the
Hub only; no real download of the alias has run.

- The text encoder loads on the first request and stays resident beside the denoiser, so later requests
  reload nothing; one request is generated at a time. The startup line names the lane, the dtype and the
  weights on disk.
- `--dtype bf16` (the default) or `f32` sets the text encoder's and the denoiser's type; the autoencoder
  always runs in f32.
- `--denoiser-weights FILE` reads the denoiser from a GGUF file in Black Forest Labs' layout (unsloth's
  files) instead of `transformer/`. Its rows are widened to f32 when they load, so it runs in f32: it is
  the default for it, and an explicit `--dtype bf16` is refused. A Q8_0 file's header, byte order and
  widened rows are checked against the safetensors at the desk; no image has been made from a GGUF
  denoiser of the real checkpoint. A file holding a tensor type inferno does not read (a Q4_K_M file's
  Q5_K tensors) is refused by name.
- Refused by name at startup: a `--backend` other than `cpu` or, on a Mac build, `metal`, `--threads` or
  `--cpu-isa` with `--backend metal`, `--max-batch` above `1`, a draft model, `--speculate draft` and
  `--speculate ngram`, `--weight-budget`, `--admin`, and the sampling flags, whatever their value
  (`--temperature 0` included; a request's `seed` seeds its image). A tokenizer that can produce ids
  past the text encoder's vocabulary is refused before anything loads.
- `INFERNO_HIDDEN_STATE_LAYERS=a,b,c` names the text encoder's hidden-state layers for a reduced test
  pipeline whose encoder is shallower than klein's: three integers, strictly ascending, each at least 1
  and below the encoder's layer count, else refused by name. Unset, klein's layers are used.

## dflow_2b

`caldrix serve dflow-2b` (or `data-archetype/dflow_2b`, or a dflow_2b directory, [run.md](run.md#generating-an-image-with-dflow_2b))
serves [`POST /v1/images/generations`](api.md#post-v1imagesgenerations) for dflow_2b instead of the text
endpoints, on the `cpu` lane only. The alias is checked for memory and downloaded as `caldrix run` does it, its
three licences printed when it is first downloaded, then served from the two repos' snapshots in the cache, as
`dflow-2b`; a directory is checked for memory on its files and served under its own name.

- One request is generated at a time, and no stage stays loaded between requests: each request loads and releases
  the text encoder, the denoiser and the decoder in turn. The startup line names the lane, the endpoint, the
  default size (`512x512`, the `cpu` lane's), the weights (`weights bf16` or `weights int8`) and the limits a
  request's `size`, `steps` and `guidance` are held to.
- `--weights bf16|int8` (default `bf16`) is the server's choice for every request, as `caldrix run` takes it
  ([run.md](run.md#generating-an-image-with-dflow_2b)): `int8` reads the published 8-bit weights of the denoiser's
  linear layers and needs `model_int8.safetensors` too, fetched (1,913,546,368 bytes, about 1.9 GB) only for it. A
  request cannot choose: a body naming `weights` is refused as an unknown field. A `bf16` server never fetches,
  opens or checks that file. `int8` on a directory without it is refused at startup naming the file and the flag;
  `--weights` on a text model, FLUX.2 klein or a speech model is refused by name, and `int8` with a `--backend`
  other than `cpu` is refused before anything is fetched. Each response says which weights it used (`weights`,
  [api.md](api.md#dflow_2b)).
- Refused by name at startup, before anything is downloaded or loaded: a `--backend` other than `cpu`, a `--dtype`
  other than `f32`, `--denoiser-weights` and `INFERNO_HIDDEN_STATE_LAYERS` (FLUX.2 klein's), a draft model,
  `--max-batch` above `1`, `--speculate draft` and `--speculate ngram`, `--weight-budget`, `--admin`, and the sampling
  flags, whatever their value (a request's `seed` seeds its image).
- The text endpoints answer `400` naming the image endpoint, as on an image pipeline.

What has run: tests at the desk on a tiny generated model: the endpoint's requests in-process (no network), the
alias's path against a local stand-in for the Hub up to one image from the started server's worker, and `caldrix
serve` on a directory up to its startup line. `caldrix serve dflow-2b` has been run on the real weights at the desk: two
requests at 256×256 and four steps, answered with one image, byte for byte the one `caldrix run` wrote for the same
request. The server's `--weights int8` has run in tests on a tiny generated model and a local stand-in for the Hub,
not on the real 8-bit weights (`caldrix run --weights int8` has run on them once, at 256×256 and four steps: [run.md](run.md#generating-an-image-with-dflow_2b)). No request has been sent to it at 512×512 or at 50 steps.

## Speech

`caldrix serve` on a speech model directory (one holding `gepard_config.json`: Gepard 1.0) serves
`POST /v1/audio/speech` instead of the text endpoints, on the CPU lane at f32 only. The codec is found as
`caldrix run` finds it: beside the model, named by `--codec FILE`, or, for a repo id, fetched at its pin. The
startup lines name the model, the default decoding (`seed per request` when `--seed` is not given) and the
voice rule, then `serving <name> on http://<addr> (POST /v1/audio/speech)`.

One request is one whole WAV (mono, 16-bit, the codec's 22,050 Hz), the same bytes `caldrix run -p TEXT -o
FILE.wav` writes for the same text, knobs and seed. One request is generated at a time; `--queue-depth` more
wait and the next is a 429. The body is at most 4 MiB and its keys are closed: a key not in this table is a 400
`unknown field`, and every refusal names its field. A field given as `null` is read as absent, except `voice` and
`instructions`.

| Field | Accepted | Refused |
|---|---|---|
| `model` | the served name (`GET /v1/models`) | any other |
| `input` | a non-empty string of at most 4096 characters, which the tokenizer can encode | empty, longer, text it cannot encode, or text whose tokens exceed what the server's context holds (a fixed 400 naming `input`, with the token count and the limit; `--max-context` sets the context) |
| `voice` | any string or `{"id": ...}`, ignored | any other type |
| `response_format` | `wav` (the default when absent) or `pcm` (the WAV's samples: raw 16-bit little-endian mono at 22,050 Hz, the codec's rate, not 24 kHz) | every other string (`mp3`, `opus`, `aac`, `flac`, ...) |
| `speed` | absent, `1` or `1.0` | any other number |
| `stream_format` | absent or `audio` | `sse` and anything else |
| `instructions` | | present at all |
| `seed` | a non-negative integer | anything else |
| `temperature`, `top_k`, `repetition_penalty` | as `caldrix run`'s flags, defaulting to the server's | out of range, or a penalty other than 1 with `temperature` 0 |

- **`model` must equal the served name**, the one `GET /v1/models` lists. A client that sends `tts-1` can be met by
  starting the server with `--served-name tts-1`.
- **The context.** A speech server not given `--max-context` holds 4096 rows; a value too small for even a one-token
  text and the frame cap is refused at startup, naming `--max-context`.
- **`voice` is the one field that is accepted and ignored.** The model has no named voices yet, so any value is
  accepted, the startup line says so (`voice: any value is accepted and ignored (this model has no named voices
  yet)`), and every response carries `x-inferno-voice: ignored`.
- **The seed.** A body's `seed` wins, then the server's `--seed`, else each request draws its own. The response
  header `x-inferno-seed` says which was used (`0` when the request is greedy, `temperature` 0), so a request
  is repeatable from its answer.
- **The response** is `200` with `Content-Type: audio/wav` (`audio/pcm` for `pcm`) and the headers
  `x-inferno-seed`, `x-inferno-finish` (`stop`, or the frame cap reached, which is still a 200) and
  `x-inferno-voice`. An engine or decode refusal is a 500 with the message `caldrix run` prints; the server
  answers the next request.
- `/v1/models`, `/healthz` and `/health` answer as on an image pipeline; the text and image endpoints answer 400
  naming `POST /v1/audio/speech`.
- The log holds each request's length in characters and tokens, its seed, frames, finish and times, never the
  input text.
- Refused at startup as `caldrix run` refuses them: a lane but the CPU, a dtype but f32, `--top-p`, `--min-p`.

```sh
curl -s -X POST http://127.0.0.1:8425/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model":"gepard-1.0","input":"The capital of France is Paris.","voice":"alloy","seed":0}' \
  -o out.wav
```

At the desk, one such request on the real checkpoint (directory form, with `--codec`) returned a WAV
byte for byte equal to the one `caldrix run ... --seed 0` wrote. That is the one request run; the repo-id form,
a second request, requests at once and the 429 have not run against the real model, and no one has listened to
the audio.

## Transcription

`caldrix serve` on a Whistle file, Cactus Compute's speech-to-text model ([models.md](models.md#a-whistle-file)), serves
`POST /v1/audio/transcriptions` instead of the text endpoints: one clip a request, turned into text, on the `cpu` lane at
f32 only. The file is named by its Hub reference, in any of [its forms](models.md#a-whistle-file), or by its path on this
machine:

```sh
caldrix serve Cactus-Compute/whistle
caldrix serve ./whistle.cact
```

A clip sent to the first of these:

```sh
curl http://127.0.0.1:8425/v1/audio/transcriptions \
  -F model=Cactus-Compute/whistle \
  -F file=@clip.wav
```

```text
{"text":"<the transcript>"}
```

- **By a reference, the file is fetched when it is not on this machine**, and kept in the caldrix cache. The flags, the
  context, the memory and the free disk space are checked first, and the download is held to the size and SHA-256 of the
  repository's listing before it is used. While the file is not kept, a start reads its beginning from the Hub to learn
  what it holds. The published model index has no row for this model yet; with one, a lane or a flag (but `--ctx`) that the
  server does not take would be refused for the bare name before the Hub is asked for anything, as it is once
  the bare name has fetched the file.
- **A bare name needs the model index and the repository's `config.json`.** Online, if there is no index to read (it cannot be
  downloaded and no earlier copy is on this machine), or if the repository has no `config.json`, the start is refused and the
  message gives the form that names the file (`Cactus-Compute/whistle:whistle.cact`), which needs neither.
- **The repository is looked up once, when the server starts.** A running server does not follow it; start the server again
  to take a newer file.
- **Offline** (`CALDRIX_OFFLINE` or `HF_HUB_OFFLINE` set) the kept file is hashed and served with no request. A bare name
  starts offline only when the file was fetched by the bare name before.
- **The clip** is a mono 16 kHz WAV file, 16-bit PCM or 32-bit float, of 400 samples to 30 seconds, as for
  `caldrix run --audio`. Any other file is a `400` that says what was found; nothing is resampled or mixed.
- **`model` must equal the served name**, the one `GET /v1/models` lists. For a bare reference that is the repo id, without
  its revision (`Cactus-Compute/whistle`); for a reference that names the file, the reference itself
  (`Cactus-Compute/whistle:whistle.cact`); for a path, the file's name (`whistle.cact`). `--served-name` gives another, of at
  most 256 bytes.
- **The answer** is JSON with the text alone, the text as plain text (`response_format=text`), or JSON with the language and
  the clip's length too (`response_format=verbose_json`). The fields, the limits, the errors and the differences from
  OpenAI's endpoint are in [api.md](api.md#post-v1audiotranscriptions).
- **One clip is transcribed at a time.** At most `--queue-depth` more wait for the engine, and two uploads are read at once
  while others wait; past that a request gets `429`. An upload from which no byte arrives for 30 seconds, or that has not
  ended 300 seconds after the server began to read it, gets `408` and its connection is closed.
- **The model's kernels are compiled at startup.** A clip of a new length prepares its plan before it runs, which takes longer
  for a longer clip; the next clip of the same length prepares nothing.
- **Flags.** `--host`, `--port`, `--queue-depth`, `--served-name`, `--threads`, `--cpu-isa` and `--dtype f32` are taken. The
  context is the model's own (320 positions for the published file), and `--ctx` with any other value is refused. So are,
  by name, before a weight is read and before a reference's file is downloaded, every other lane, `--dtype bf16`, a draft
  model, the sampling flags, `--weight-budget`, `--max-batch 8`, `--telemetry-log` and `--admin`.
- `/v1/models`, `/healthz` and `/health` answer as on the other servers. A `POST` to `/v1/chat/completions`, `/v1/completions`,
  `/v1/images/generations`, `/v1/audio/speech` or `/v1/audio/translations` answers `400` naming
  `POST /v1/audio/transcriptions`. There is no `/metrics`.
- The log has each clip's size and samples, the token count, how it ended and the time, never the text, the language or
  the file's name.
- **Ctrl-C or SIGTERM** stops the server once the requests it has accepted are answered: it waits for the clip being
  transcribed, the clips queued behind it and the uploads under way, which can take minutes when clients are slow.
- There is no authentication and no TLS ([Binding and proxies](#binding-and-proxies)).

What has run, at the desk on one `x86-64-v3` machine, one request at a time. One server on the published `whistle.cact`, by its
path, was sent 23 requests: ten clips, each as 32-bit float and as 16-bit PCM with `verbose_json`, then the longest, the
shortest and the longest again in the default form. By its Hub reference at one pinned commit, one server that fetched the
file and a second one, offline, that used the kept file were sent 9 requests each: three short English clips in the same
forms. Every answer had our reference's text, and with `verbose_json` its language. The reference without a commit and the one
that names the file have started a server in tests alone, against a stand-in for the Hub.
`response_format=text` and the refusals have run in tests on a tiny generated model, the `429` and the uploads ended for their time in
tests with a stand-in for the engine, and none of these on the published file. No accuracy or speed is claimed.

## Binding and proxies

The server listens on `127.0.0.1`, so only this machine can reach it. `--host 0.0.0.0` (or any address
that is not loopback) exposes it to that network, and the server prints a warning: there is no
authentication and no TLS.

To serve other machines, keep the default and put a reverse proxy in front that terminates TLS and
authenticates clients, forwarding to `http://127.0.0.1:8425`. Answers stream as server-sent events, so turn
off response buffering for `/v1/` in the proxy. A request body over 4 MiB is refused with `413` by the
server itself (32 MiB for a vision model).
