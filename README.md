![Caldrix](https://caldrix.ai/brand/caldrix-banner.png)

# caldrix

caldrix runs and serves language models with the Inferno compiler. It is one binary: `caldrix run` chats with a model in your terminal, `caldrix serve` starts an OpenAI-compatible HTTP server, and `caldrix doctor` tells you what your machine can run.

These docs track the main branch, which can be ahead of the latest release; what each release
changed is in the [changelog](https://github.com/caldrix-ai/caldrix/blob/main/CHANGELOG.md).

## Install

```sh
curl -fsSL https://caldrix.ai/install.sh | sh
```

With [mise](https://mise.jdx.dev): `"github:caldrix-ai/caldrix" = "latest"` under `[tools]` in `mise.toml`
([install](docs/install.md#install-with-mise)).

A container image (linux/amd64, the CPU lane) is `ghcr.io/caldrix-ai/caldrix:latest` ([install](docs/install.md#the-cpu-container-image)).

## Start

```sh
caldrix doctor
caldrix run qwen3-0.6b -p "What is the capital of France?"
caldrix serve qwen3-0.6b
```

Then, from another terminal:

```sh
curl http://localhost:8425/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

## Supported hardware and models
A lane is supported only on hardware it has been verified on. Hardware the binary accepts but that has
not been verified is listed as not verified on hardware; everything else is not supported.

| Lane | Hardware | Status | Notes |
| --- | --- | --- | --- |
| `hip` | AMD Instinct MI300X (`gfx942`) on Linux, with ROCm's hipBLASLt | supported | verified on hardware |
| `metal` | Apple M1, M2 and M4 on macOS | supported | verified on hardware on M1, M2 and M4 |
| `cpu` | Linux on an `x86-64-v3` CPU; it links with the `ld.lld` shipped beside `caldrix`, or with a C compiler (`cc`) on `PATH` | supported | verified on hardware at `x86-64-v3` with small models; 8B models have not been verified on this lane |
| `metal` | other Apple silicon on macOS | accepted by the binary, not verified on hardware | the lane runs on any Metal device it finds; no other chip has been verified |
| `cpu` | Linux on an `x86-64-v2` or `x86-64-v4` CPU | accepted by the binary, not verified on hardware | `caldrix doctor` reports the lane usable at these rows; they have not been verified |
| `nvidia` | an NVIDIA GPU of compute capability 6.1 on Linux, with the NVIDIA driver | supported | verified on hardware on one GeForce GTX 1080 with three small dense models (one each of the Llama, Qwen3 and Qwen2 families), by `--backend nvidia`: Inferno's kernel and token tests, `caldrix run` and one `caldrix serve` request per model. `--backend auto` uses the GPU for a dense Llama, Qwen3 or Qwen2 model in a local directory that fits the GPU's free memory, and for any dense model the lane runs when no other lane is usable; every other model keeps its other lane. `auto` choosing the GPU is verified on that one GTX 1080 for each of those models' directories; the no-other-lane case is not verified on hardware. A quantized GGUF file runs on this lane by `--backend nvidia` only: Inferno's own tests ran Q8_0 and Q4_K_M files on that card, and `caldrix run` and one `caldrix serve` request passed there on one Q4_K_M Ollama tag of SmolLM2-135M. The safetensors Qwen3.5 model runs on this lane by `--backend nvidia` only: Inferno's own tests ran it on that card, and `caldrix run` and one `caldrix serve` request passed there on Qwen3.5-0.8B-Base. A quantized Qwen3.5 file runs on this lane by `--backend nvidia` only: Inferno's own token tests ran a Q6_K and a Q8_0 file of the 0.8B on that card, and `caldrix run` and one `caldrix serve` request passed there on the Q8_0 Ollama tag `qwen3.5:0.8b`. A model that takes images (SmolVLM) runs on this lane by `--backend nvidia` only: Inferno's own token test ran SmolVLM-256M on that card, and `caldrix serve` (four image requests) and `caldrix run -i` (one reply) gave the reference tokens there. A quantized Qwen3.5 file whose value heads outnumber its key heads (the 27B files) and image generation are refused on this lane |
| `nvidia` | an NVIDIA GPU of compute capability 8.6 on Linux, with the NVIDIA driver | supported | verified on hardware on one GeForce RTX 3060: Inferno's kernel and token tests (the small dense models, the quantized GGUF files, Qwen3.5 0.8B, SmolVLM-256M and speculative decoding), and `caldrix run` and one `caldrix serve` request per model by `--backend nvidia` for the same classes. `--backend auto` chose the GPU there for the small Llama, Qwen3 and Qwen2 models. The 30B mixture-of-experts model ran on another RTX 3060 by `--backend nvidia` with `--weight-budget` and `--expert-host-budget`: Inferno's token test, `caldrix run` and two `caldrix serve` requests |
| `nvidia` | an NVIDIA GPU of compute capability 7.5 on Linux, with the NVIDIA driver | supported | verified on hardware on one GeForce RTX 2080 Ti for the engine's tests and another for `caldrix`: Inferno's kernel and token tests (the small dense models, the quantized GGUF files, Qwen3.5 0.8B, SmolVLM-256M and speculative decoding), and `caldrix run` and one `caldrix serve` request per model by `--backend nvidia` for the same classes. `--backend auto` chose the GPU there for the small Llama, Qwen3 and Qwen2 models. The 30B mixture-of-experts model ran on a Tesla T4 by `--backend nvidia` with `--weight-budget` and `--expert-host-budget`: Inferno's token test, `caldrix run` and two `caldrix serve` requests |
| `nvidia` | an NVIDIA GPU of compute capability 8.9 on Linux, with the NVIDIA driver | supported | verified on hardware on one GeForce RTX 4070 for the engine's tests and another for `caldrix`: Inferno's kernel and token tests (the small dense models, the quantized GGUF files, Qwen3.5 0.8B, SmolVLM-256M and speculative decoding), and `caldrix run` and one `caldrix serve` request per model by `--backend nvidia` for the same classes. `--backend auto` chose the GPU there for the small Llama, Qwen3 and Qwen2 models. The 30B mixture-of-experts model ran on an RTX 4070 by `--backend nvidia` with `--weight-budget` and `--expert-host-budget`: Inferno's token test, `caldrix run` and two `caldrix serve` requests |
| `nvidia` | an NVIDIA GPU of compute capability 12.0 on Linux, with the NVIDIA driver | supported | verified on hardware on one GeForce RTX 5070 for the engine's tests and another for `caldrix`: Inferno's kernel and token tests (the small dense models, the quantized GGUF files, Qwen3.5 0.8B, SmolVLM-256M and speculative decoding), and `caldrix run` and one `caldrix serve` request per model by `--backend nvidia` for the same classes. `--backend auto` chose the GPU there for the small Llama, Qwen3 and Qwen2 models. The 30B mixture-of-experts model ran on an RTX 5070 by `--backend nvidia` with `--weight-budget` and `--expert-host-budget`: Inferno's token test, `caldrix run` and two `caldrix serve` requests |
| `nvidia` | an NVIDIA GPU of compute capability 8.0 on Linux, with the NVIDIA driver | supported | verified on hardware on one A100 for the engine's tests and one for `caldrix`: Inferno's kernel and token tests (the small dense models, the quantized GGUF files, Qwen3.5 0.8B, SmolVLM-256M and speculative decoding), and `caldrix run` and one `caldrix serve` request per model by `--backend nvidia` for the same classes. `--backend auto` chose the GPU there for the small Llama, Qwen3 and Qwen2 models. The 30B mixture-of-experts model ran on an A100 by `--backend nvidia` with `--weight-budget` and `--expert-host-budget`: Inferno's token test, `caldrix run` and two `caldrix serve` requests |
| `nvidia` | NVIDIA GPUs of any other compute capability | not supported | `caldrix doctor`'s `nvidia` line names the card and its compute capability and refuses it |
| `hip` | AMD Radeon RX 7900 XTX (`gfx1100`) under WSL2, on inferno's own runtime; it needs neither ROCm's HIP runtime nor hipBLASLt | accepted by the binary, not verified on hardware | Inferno's kernel, token and server tests, and `caldrix`'s own test, passed on one rented card under WSL2 with this runtime as the card's default, the one real model among them a small dense one (SmolLM2-135M). Quantized GGUF files and Ollama tags are accepted on this card since then, one request at a time: Inferno's token test passed there for three small Ollama tags (two SmolLM2-135M files and one Qwen2.5-0.5B file), `caldrix` itself has not run one on a card, and a wide quantized model may be refused when it loads ([models.md](docs/models.md#ollama-tags)). Only `--backend hip` uses the card: `--backend auto` does not choose it, and `caldrix doctor` says so. Speculative decoding is accepted on this card only when asked for, by `--speculate draft` with `--draft <dir>` or by `--speculate ngram`, each with `--max-batch 1` (one request at a time), and only for a dense Llama-family or Qwen3 model. Inferno's tests of it each passed once on a rented card, for one small model (Qwen3-0.6B), the engine's and then `caldrix`'s own with the model as its own draft: the output matched plain decoding with a draft model and with n-gram lookup, at f32 and at the default bf16, after an earlier build had differed at one token at bf16; `--speculate auto` turns itself off there. On this card the lane refuses, by name, `--prefill-grid`, `--prefill-chunk`, `--weight-budget`, sampled telemetry, models that take images and Qwen3.5. The card on native Linux is refused, and a WSL2 machine whose GPU library cannot create a queue runs no AMD lane |
| `hip` | AMD GPUs other than `gfx942` and `gfx1100` | not supported | Inferno generates GPU code for `gfx942` and `gfx1100` only |
| `cpu` | the CPU lane on macOS | not supported | the lane builds for Linux only |

Release archives are built for `x86_64-linux` (glibc 2.38 or newer) and, from v0.1.1, `aarch64-darwin`
(macOS 14.0 or newer on Apple silicon). The installer refuses any other platform.

Models: the import accepts checkpoints of eleven architectures (`LlamaForCausalLM`,
`MistralForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, the mixture-of-experts
`Qwen3MoeForCausalLM`, Qwen3.5's `Qwen3_5ForCausalLM`, with `Qwen3_5ForConditionalGeneration` as text
only, NemotronH's `NemotronHForCausalLM`, on the `cpu` lane and, in the forms the models page lists, the `metal` lane, and
Raon-1-nano's `Raon1NanoForCausalLM` and Raon-1-mini's `Raon1MiniForCausalLM`, its routed experts read as
stored (mxfp8), on the `cpu` lane only, Gemma 4's `Gemma4ForConditionalGeneration`, as text only, and
`Gemma4ForCausalLM` (and the 12B's `Gemma4UnifiedForConditionalGeneration` and `Gemma4UnifiedForCausalLM`), at E2B's size and at E4B's, 12B's, 31B's and 26B-A4B's from an MLX checkpoint, and at the 12B's from a compressed-tensors checkpoint at 4-bit symmetric integers, group 32, bf16 scales (google's `google/gemma-4-12B-it-qat-w4a16-ct` the one that has run; another kind or size is refused), on the `cpu` lane only, and GPT-2's `GPT2LMHeadModel`, on the `cpu` and `metal`
lanes and in the browser, from f32, f16 or bf16 weights at f32 and for completion only) in safetensors, bf16, f32 or f16. Mistral is accepted by the import but has not been verified on hardware.
Aliases name the models Inferno has run on hardware, each pinned to a revision: `smollm2`,
`smollm2-instruct`, `llama-8b`, `qwen3-0.6b`, `qwen3-30b-a3b` and `decider-0.8b` ([models.md](docs/models.md));
`smollm2-instruct` (from v0.1.2) is verified on the CPU lane (x86-64-v3), not on Metal or AMD GPUs: its
tokens on a plain-text prompt; its chat template is not exercised by any gate. `qwen3-30b-a3b` is verified
by its token gates on one MI300X (resident), one M1 Max streamed under a 56 GiB `--weight-budget`, and
the CPU lane (x86-64-v3) streamed under a 20 GiB budget ([models.md](docs/models.md)).
`decider-0.8b` (Qwen3.5) is a decision model, not a chat model; its token gates and the Qwen3.5 base
model's ran at the desk on the CPU lane (x86-64-v3), on one MI300X and on one Apple M1 Max (through the
engine), and `caldrix` runs Qwen3.5 on the `cpu`, `hip` (not on an RX 7900 XTX) and `metal` lanes, and on the `nvidia` lane by `--backend nvidia` only (there the engine's token gates, `caldrix run` and one `caldrix serve` request ran on one GeForce GTX 1080 with one 0.8B model); in the browser the wasm tier takes a quantized Qwen3.5 GGUF file (one Q6_K file of the 0.8B ran, in headless Chromium)
([models.md](docs/models.md)).
Quantized: `caldrix` admits GGUF files of Q8_0, Q4_K_M and Q6_K, from an Ollama tag or a Hugging Face repo's file ([models.md](docs/models.md#gguf-files-of-a-hugging-face-repo)); what has run: Ollama Q4_K_M and Q8_0 tags on the `metal` lane and, at the desk, on the `cpu` lane (`x86-64-v3`); on the `hip` lane, five tags were token-exact in f32 on one MI300X ([models.md](docs/models.md#ollama-tags)); quantized safetensors checkpoints of gptq, awq, compressed-tensors int and bitsandbytes nf4 are kept compressed on the `cpu` lane where a `cpu` record holds their blocks (the `cpu` lane has desk readings of one real checkpoint of each format, not runs), and expanded in memory at load on the `metal`, `hip` and `nvidia` lanes, which admit them and have run none; FP8 checkpoints are refused pending their verification. Cactus Compute's CQ archives of Gemma 4 E2B and 26B-A4B (1 to 4 bits) are admitted on the `cpu` lane alone, named by their Hugging Face reference (`owner/name[@revision]:cq<width>` or `owner/name[@revision]:<file>.zip`: checked before the download, then downloaded, verified and unpacked by `caldrix`) or unzipped by hand; what has run, at the desk: E2B's `cq2.54` by its reference and `cq4` and `cq2.54` unzipped, and the 26B-A4B's `cq4` by its reference and unzipped; the 26B-A4B's `cq2` and `cq3` pass the check before a download and have not run ([models.md](docs/models.md#a-cactus-directory)).

Generation is greedy unless asked: `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--repetition-penalty`
and `--seed` turn sampling on, and the chat changes them with `/temperature` and its siblings
([run.md](docs/run.md#sampling)).

## Docs, for humans and agents

The [docs](docs/index.md) are plain Markdown, one task per page: [install](docs/install.md), [doctor](docs/doctor.md), [run](docs/run.md), [serve](docs/serve.md), [HTTP API](docs/api.md), [models](docs/models.md), [pool](docs/pool.md), [troubleshooting](docs/troubleshooting.md). Agents can start at [caldrix.ai/llms.txt](https://caldrix.ai/llms.txt).

## In the browser: caldrix.js

caldrix.js runs a language model in a web page, in a worker, on WebGPU or WebAssembly. It is the npm
package `@caldrix-ai/caldrix`; see [its docs](docs/caldrix-js.md).

aerix.js runs an agent with tools on that engine, in the page; it is the npm package
`@caldrix-ai/aerix`; see [its docs](docs/aerix-js.md).

## License

caldrix is free for non-commercial use. Production and commercial use need a commercial license: jyothsna@caldrix.ai. See [LICENSE.md](LICENSE.md) and the [License Terms](https://caldrix.ai/terms).

## Bugs and security

File bugs as [issues](https://github.com/caldrix-ai/caldrix/issues/new/choose) and include `caldrix --version` and `caldrix doctor` output. Report security issues privately: see [SECURITY.md](SECURITY.md).
