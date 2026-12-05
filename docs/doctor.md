# caldrix doctor

`caldrix doctor` reports, for each of the four lanes (Apple GPU through Metal, NVIDIA GPU, AMD GPU through
HIP, the CPU), whether this machine can use it and why, then what models Inferno runs on which lane. It
reports only what it probed, launches no kernel, and exits with status 1 when no lane is usable. Six NVIDIA
compute capabilities are accepted, 6.1, 7.5, 8.0, 8.6, 8.9 and 12.0; the `nvidia` line says `no` for every other
card.

## Run it

```sh
caldrix doctor
```

On a Linux x86-64 machine with neither an AMD GPU nor the NVIDIA driver, a build of the current source
(hence `unknown commit`) printed the output below. Three kinds of machine-specific text are replaced by
`…`: the `nvidia` line's loader message after `detail:` (it names the driver library file the loader
looked for and why it failed), the `cpu` line's path to its linker and its memory readings, and the cache
directories under the `index` and `ollama cache` blocks.

```text
caldrix 0.2.0 (unknown commit, x86_64-linux)

lanes
  metal  no      the Metal lane exists on macOS only; speculation=yes
  nvidia no      no NVIDIA driver library; detail: …; speculation=yes
  hip    no      the HIP runtime did not load: dlopen libamdhip64.so: libamdhip64.so: cannot open shared object file: No such file or directory; speculation=yes
  cpu    usable  x86-64-v3 (12 physical cores, cgroup quota 8) features=sse4_2,popcnt,avx,avx2,fma,f16c,bmi1,bmi2,movbe,lzcnt; ld.lld at …; libm glibc 2.42; …; speculation=yes

index
  absent   no manifest at …

ollama cache
  …: empty

dense snapshots
  none

model support
  Inferno admits GGUF files of F32, F16, BF16, Q8_0, Q4_K_M and Q6_K, from an Ollama tag or a Hugging Face repo; the quantized ones have run on the metal lane (all three) and the hip lane (Q8_0, Q4_K_M), the engine's gates have run Q8_0 and Q4_K_M files on the nvidia lane (caldrix itself has run one Q4_K_M Ollama tag there), and the cpu lane has desk readings of all three (not runs); quantized safetensors checkpoints of gptq, awq, compressed-tensors int and bitsandbytes nf4 are admitted, kept compressed on the cpu lane where a cpu record holds their blocks (the cpu lane has desk readings of one checkpoint of each format, not runs) and expanded in memory at load on the metal, hip and nvidia lanes (admitted there, run on none); Jlama Q4 checkpoints are admitted and expanded in memory at load on every lane (the cpu lane has a desk reading of one checkpoint, not a run); mlx checkpoints are on the next line; FP8 checkpoints (pending verification; Raon-1-mini's mxfp8 routed experts, on its line below, are the one exception) and every other quantization method are not supported
  Inferno admits mlx checkpoints, kept compressed on the cpu lane where a cpu record holds their variant and expanded in memory at load otherwise (the cpu lane has desk readings of one checkpoint of each recorded mode and variant, not runs, and none of an expansion with experts but NemotronH's, on the NemotronH line; the metal, hip and nvidia lanes have run none). Refused before any download: one with experts whose expansion would be f32, on every lane but the cpu lane and on the cpu lane where its variant has no record (a NemotronH aside: it is never refused for its experts, and one with an unrecorded variant at any place, its expert stacks' included, runs expanded on the cpu lane); one with an nvfp4 global scale (a NemotronH one in a recognised form aside: on the NemotronH line); and --dtype bf16 with one whose values bf16 does not hold, which runs at the f32 plan. A Qwen3.5 one runs at the f32 plan only (its A_log and norm rows are f32), and --dtype bf16 with it is refused. A JANG conversion of Qwen3.5 dense (jang_config.json beside its config.json) runs on the cpu lane alone, each module's bits and group read from its tensors where config.json's entries disagree with them; JANGQ-AI/Qwen3.5-4B-JANG_4S is the only one recorded (x86-64-v3; a desk reading, not a run: kept compressed, affine 4-bit and 6-bit, group 64, f16 scales, the engine gave the 16 greedy tokens of the pinned reference class at f32 over its dequantized weights on one prompt, and caldrix run and one caldrix serve request gave the same 16); its other sizes, the 9B among them, are admitted by their variants and have not run; every other lane, the browser's included, refuses it by name before any weight is read. An mlx checkpoint of Qwen3.5 with a mixture of experts (a JANG conversion or not, though an unmarked one has not run; text only, its vision tower and multi-token-prediction head dropped) runs on the cpu lane alone and kept compressed alone, its expert stacks in their stored kind and its router and shared-expert gate held dense at f32: one with a module at a variant no cpu record holds at its place is refused by name there too, its experts never expanded, and every other lane, the browser's included, refuses it by name before any weight is read; JANGQ-AI/Qwen3.5-35B-A3B-JANG_4K is the only one recorded (x86-64-v3; a desk reading, not a run: kept compressed, affine 3-, 4-, 5- and 8-bit, group 128, f16 scales, the engine gave the 16 greedy tokens of the publisher's loader at f32 on one prompt, and caldrix run and one caldrix serve request gave the same 16; no bound is claimed for its logits); no other checkpoint of the class has run, and a safetensors one that is not mlx-quantized is refused by name
  Inferno runs Qwen3.5 on the cpu lane (x86-64-v3; a desk reading, not a run), the hip lane (one MI300X), the metal lane (one Apple M1 Max) and the nvidia lane by --backend nvidia alone (the engine's gates, caldrix run and one caldrix serve request on one GTX 1080 with one 0.8B model)
  Inferno runs a quantized Qwen3.5 file on the cpu lane (x86-64-v3; a desk reading, not a run), the metal lane (one Apple M1 Max) and the nvidia lane by --backend nvidia alone (the engine's gate on one GTX 1080 with a Q6_K and a Q8_0 file of the 0.8B model, and caldrix run and one caldrix serve request there on one Q8_0 Ollama tag)
  Inferno runs NemotronH on the cpu lane (x86-64-v3; a desk reading, not a run: the engine and caldrix run gave the reference's 16 greedy tokens on one prompt for a 0.9B model with a mixture of experts and a 4B one without), from a dense checkpoint at the f32 plan or an mlx one, kept compressed where a cpu record holds its variant at each place (the 4B's mlx 4-, 6- and 8-bit ones and the 0.9B's affine 4-bit and mxfp4 ones: the engine and caldrix run gave the reference's 16 greedy tokens over its dequantized weights) and expanded in memory at load otherwise (run on the 0.9B converted to affine 4-bit and to mxfp4 alone); one with a mixture of experts keeps its expert stacks in their stored kind on the compressed route, and is kept compressed only where a cpu record has run its stacks' variant so: affine 4-bit (group 64) and mxfp4 (the 0.9B converted to each: the engine and caldrix run gave the reference's 16 greedy tokens with the stacks in kind), so Elastic-12B's mxfp4 conversion is kept compressed by its variant with no run of its own. An mlx one with an nvfp4 global scale in either recognised form (a direct multiplier on the expert stacks, the shared expert and the head, declared at the top of its quantization block with its scope; or mlx's own form on the expert stacks, declared per module) is expanded in memory at load (the engine's tests on two tiny generated checkpoints alone; no real checkpoint with one has run). A GGUF file of it (nemotron_h, nemotron_h_moe) is read on the cpu lane at the f32 plan, with a dt floor of 0.001 (a GGUF file carries none) and the file's add_bos_token honoured, its expert stacks served as stored, in their kind (caldrix's fit counts them at their stored size and refuses a file too large for the machine before any download, and the engine loaded on its own does not size the machine); it runs only in the kinds a NemotronH GGUF record holds at each place: Q8_0, Q4_K, Q5_0, Q5_K, Q6_K and Q4_1 at the matmuls and Q8_0, Q5_0 and Q4_1 at the embedding (the 4B's published Q8_0, Q4_K_M and Q4_1 files and the 0.9B converted to Q8_0: the engine and caldrix run gave the reference's 16 greedy tokens over the file's dequantized weights; no published file with a mixture of experts has run), and its expert stacks run compressed only in a kind a NemotronH GGUF record has run them in: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and MXFP4 (the 0.9B converted to Q8_0, and five copies of it with only its stacks re-quantized at the desk to each other kind: the engine and caldrix run gave the reference's 16 greedy tokens with the stacks in kind), so Lightning-30B's published Q4_0 file (Q8_0 matmuls and embedding, Q4_0 stacks) is admitted by its kinds with no run of its own, while Elastic-12B's Q2_K file is refused by kind; an expert stack in any other kind is refused by kind, by name, before any download, as is every other quantized kind at a matmul or the embedding, and an all-F32 one is accepted with no real-model record (the engine's tests on tiny generated files alone). On the metal lane (one Apple M1 Max: the engine gave the cpu records' 16 greedy tokens for Lightning-0.9B, Nano-4B and the desk's 0.9B converted to Q8_0, and the tiny generated models their recorded tokens; caldrix has not run it there) it runs resident, one sequence at a time, at the f32 plan from a dense checkpoint or a Q8_0 GGUF (every quantized tensor Q8_0, its expert stacks decoded to f32 at load, which caldrix's fit counts); an mlx one, a GGUF file with a quantized tensor in any other kind and an all-F32 GGUF file are refused there by name, before any download. Refused: every other lane, by name, whatever the format, before any download; a checkpoint of any quantization method but mlx (gptq, awq, compressed-tensors, bitsandbytes, fp8 or another), by name, before any download; an mlx one with a global scale of any other form, by name: declared in its quantization block, before any download; stored beside a module, from the Hub's safetensors headers before any download or a local directory's at load; a GGUF file off the cpu and metal lanes (the browser's wasm tier reads one, in caldrix.js), a quantized one with a matmul, embedding or expert stack in a kind no record holds there, one with an F16 or BF16 matmul, embedding or expert stack, one with a per-tensor scale (the nvfp4 GGUFs), latent expert tensors, grouped routing without its used count, a multi-token-prediction block or a tied head, by name, at its header, before any download; --dtype bf16, by name, before any download where caldrix's precheck judges the model (a local directory, a GGUF file's header, or a Hub repository the index describes) and at load otherwise; --weight-budget (a streamed load), by name, before any load or download
  Inferno runs Raon-1-nano (Raon1NanoForCausalLM) on the cpu lane alone (x86-64-v3; a desk reading, not a run: the engine gave the 16 greedy tokens of KRAFTON's reference class at f32 on one prompt, and caldrix run and one caldrix serve request gave its first 11 and stopped at its 12th, the model's stop token), resident, from a dense checkpoint at the f32 plan, its per-layer embedding table held at its stored size (caldrix's fit counts it so, but a repository looked up on the Hub before download gets no needed figure); no bound is claimed for it: the op bounds derived for it do not hold at this checkpoint (two of their premises fail on its weights). Refused: every other lane, by name, before any download; --dtype bf16, by name, before any download where caldrix's precheck judges the model (a local directory or a Hub repository the index describes) and at load otherwise; --weight-budget (a streamed load), by name, before any load or download
  Inferno runs Raon-1-mini (Raon1MiniForCausalLM) on the cpu lane alone (x86-64-v3; a desk reading, not a run: the engine gave the 16 greedy tokens of KRAFTON's reference at f32 on one prompt at both of its reasoning-effort steering strengths, and caldrix run and one caldrix serve request gave the same 16 at the default strength), resident at the f32 plan from its published checkpoint, its routed experts read in place, as stored (mxfp8), from the checkpoint's files (caldrix's fit counts them as file-backed, outside needed, but a repository looked up on the Hub before download gets no needed figure); no bound is claimed for it: the op bounds derived for it were not read against the reference on its weights. Refused: every other lane, by name, before any download; --dtype bf16, by name, before any download where caldrix's precheck judges the model (a local directory or a Hub repository the index describes) and at load otherwise; --weight-budget (a streamed load), by name, before any load or download
  Inferno runs Gemma 4 E2B (Gemma4ForConditionalGeneration and Gemma4ForCausalLM), text only, on the cpu lane alone (x86-64-v3; a desk reading, not a run: the engine gave the 16 greedy tokens of the pinned reference class at f32 on one prompt for google/gemma-4-E2B-it, google/gemma-4-E2B-it-qat-q4_0-unquantized and JANGQ-AI/gemma-4-E2B-it-qat-JANG_4M, and caldrix run and one caldrix serve request on each gave its first 8 and stopped at its 9th, the model's end-of-turn token), resident at the f32 plan, its per-layer embedding table held as stored (caldrix's fit counts it so, from a local directory's safetensors headers or, before any download, from the model index's record of a repository's (tested on the recorded headers; every run recorded was of a local directory); an mlx repository whose table the index does not record is refused, its size unknown); the JANG_4M checkpoint kept compressed (affine 8-bit attention projections and 4-bit MLP and per-layer projections, group 32, f16 scales), and an mlx conversion of it with a variant no cpu record holds expanded in memory at load (none has run), provided its token embedding, per-layer embedding table and per-layer gate matrices are stored dense: one that stores scales beside any of them is refused by name; no bound is claimed for it: no op bound was read against the reference on its weights. Refused: every other lane, the browser's included, by name, before any download; E4B, 12B, 31B and 26B-A4B, as not in this release, and any other shape, by name, from its config before any weight; an image or audio input, by name; batched serving and speculative decoding, by name; a GGUF file of it, as an architecture this build does not list; a sequence resumed past row 0 (caldrix serve prefills every request from row 0); --dtype bf16, by name, before any download where caldrix's precheck judges the model (a local directory or a Hub repository the index describes) and at load otherwise; --weight-budget (a streamed load), by name, before any load or download
  Inferno runs Phi-3 (Phi3ForCausalLM) on the cpu lane (x86-64-v3; a desk reading, not a run: the engine gave the 16 greedy tokens of the pinned reference class at f32 for microsoft/Phi-3-mini-4k-instruct on one chat prompt and on one prompt of 2040 ids whose steps cross its 2047-position window, and caldrix run and one caldrix serve request at f32 gave its first 7 and stopped at its 8th, the model's end-of-turn token; at bf16 the engine gave the bf16 reference's first 14 and parted from it at the 15th, an exact tie in that reference, and caldrix has not run it at bf16), from a dense checkpoint with the default rope, and on the metal lane (one Apple M1 Max: caldrix run gave the reference's 16 greedy tokens at f32 for microsoft/Phi-3-mini-4k-instruct on one prompt; caldrix has not run it there at bf16). Refused: the hip and nvidia lanes and the browser, by name, before any weight is read; a rope scaling but the default (longrope, and its su and yarn spellings), a partial_rotary_factor other than 1, attention or mlp biases and an activation but silu, by name, from its config before any weight
  Inferno runs OPT (OPTForCausalLM) on the cpu lane (x86-64-v3; a desk reading, not a run: the engine gave the 16 greedy tokens of the pinned reference class at f32 for facebook/opt-125m and facebook/opt-350m on one prompt, read from their torch pickles through inferno's own reader, and caldrix run and one caldrix serve request at f32 gave the same 16 for facebook/opt-125m) and in the browser on the wasm tier (a desk reading: caldrix.js gave the same 16 for both in headless Chromium) and the webgpu tier on software adapters (SwiftShader and lavapipe) alone, at the f32 plan from a dense checkpoint, its context its max_position_embeddings (2048): a prompt and asked-for tokens past it are refused by name, never slid; and on the metal lane by --backend metal alone (built at the desk, not run on a Mac), which auto never chooses. Refused: the hip and nvidia lanes, by name, before any weight is read; --dtype bf16, by name, before any download where caldrix's precheck judges the model (a local directory or a Hub repository the index describes) and at load otherwise; speculative decoding and a GGUF file of it, by name
  Inferno runs a dense checkpoint on the nvidia lane, on compute capabilities 6.1, 7.5, 8.0, 8.6, 8.9 and 12.0 (on 7.5, 8.0, 8.6, 8.9 and 12.0 the engine's gates, caldrix run, one caldrix serve request and auto's choice held on one RTX 2080 Ti, one A100, one RTX 3060, one RTX 4070 and one RTX 5070): by --backend nvidia (the engine's gates, caldrix run and one caldrix serve request held on one GTX 1080 with one small model each of the Llama, Qwen3 and Qwen2 classes), and by auto for a dense Llama, Qwen3 or Qwen2 directory that fits the card's free memory, or for any dense model the lane runs when no other lane is usable, every other model keeping its other lane (auto took the card on one GTX 1080 for each of those models' directories); a quantized GGUF file runs there by --backend nvidia alone (the engine's gates held on Q8_0 and Q4_K_M files on one GTX 1080, and caldrix run and one caldrix serve request held there on one Q4_K_M Ollama tag), a quantized Qwen3.5 file whose value heads outnumber its key heads is refused there, and a model that takes images runs there by --backend nvidia alone (the engine's gate, caldrix serve and caldrix run held on SmolVLM-256M on one GTX 1080), never by auto
  images on metal: yes (SmolVLM, 64 tokens per 512-px tile)
  images on nvidia: yes (SmolVLM, 64 tokens per 512-px tile)
  images on hip: yes (SmolVLM, 64 tokens per 512-px tile)
  images on cpu: yes (SmolVLM, 64 tokens per 512-px tile)
  image generation on metal: yes (FLUX.2 klein 4B, one Apple M1 Max at 256x256)
  image generation on nvidia: no
  image generation on hip: no
  image generation on cpu: yes (FLUX.2 klein 4B, CPU desk record)

no kernel was launched; `caldrix run` is what shows a lane works
```

## Reading the report

- **The first line** is `caldrix --version`: the version, the commit the binary was built from
  (`unknown commit` for a build outside the release script) and the platform.
- **`lanes`** has one line per lane: `metal`, `nvidia`, `hip`, `cpu`. Each says `usable` with what was
  found, or `no` with the reason. `caldrix run` and `caldrix serve` with `--backend auto` (the default) take
  the first usable lane of `metal`, `hip` and `cpu`, in that order. Ahead of `hip` and `cpu` they take a
  usable `nvidia` lane only for a dense Llama, Qwen3 or Qwen2 model in a local directory that fits the GPU's free
  memory, and after them only as the last resort ([`nvidia`](#nvidia)); a usable `nvidia` line alone does
  not mean `auto` takes it.
- **`speculation=yes` or `speculation=no`** ends each lane line: whether the lane can check a draft model's
  guesses, so `--draft-model` can speculate there ([run.md](run.md#speculative-decoding)). It reports what the
  build supports, not a measurement; today every lane says `yes`.
- **The `index`, `ollama cache` and `dense snapshots` blocks** say what `caldrix` found in its caches on
  disk; `doctor` reads them and makes no request. `caldrix` no longer writes dense snapshots: an adapter
  is folded and a quantized checkpoint kept compressed or expanded in memory at load. Snapshots an earlier version wrote are listed,
  then one line saying their directory's space is reclaimable; `caldrix` removes none of them.
- **`model support`** says which GGUF quants `caldrix` admits, from either source, and on which lanes the quantized ones have run, and where Qwen3.5
  (`Qwen3_5ForCausalLM`) runs: `caldrix` runs it on the `cpu`, `hip` and `metal` lanes, and on the `nvidia` lane by `--backend nvidia` only ([models.md](models.md#aliases)). The MLX line before it ends with two clauses. The first is a JANG conversion of dense Qwen3.5 (an MLX checkpoint with `jang_config.json` beside its `config.json`): it runs on the `cpu` lane alone, each module's bits read from its tensors, and every other lane and the browser refuse it by name; `JANGQ-AI/Qwen3.5-4B-JANG_4S` is the one recorded, a desk reading, kept compressed, and its other sizes are admitted by their variants and have not run. The second is an MLX checkpoint of Qwen3.5 with a mixture of experts, a JANG conversion or not (an unmarked one has not run): it runs on the `cpu` lane alone and only kept compressed, so one with a module at a variant no `cpu` record holds is refused by name there too, its experts never expanded, and every other lane and the browser refuse it by name; `JANGQ-AI/Qwen3.5-35B-A3B-JANG_4K` is the one recorded, a desk reading, and no other checkpoint of the class has run ([models.md](models.md#quantized-safetensors-checkpoints)).
  The line after it is the quantized Qwen3.5 file's: the `cpu` lane, a desk reading, the `metal` lane, where the engine's token gate ran it once on one Apple M1 Max, and the `nvidia` lane by `--backend nvidia` only, where the engine's token gates ran a Q6_K and a Q8_0 file of the 0.8B on one GeForce GTX 1080 and `caldrix run` and one `caldrix serve` request passed on the Q8_0 Ollama tag `qwen3.5:0.8b`.
  The next is NemotronH's (`NemotronHForCausalLM`), on two lanes: the `metal` lane, in the forms its own sentence below gives, and the `cpu` lane, a desk reading, where the engine and `caldrix run --backend cpu` gave the reference's 16 greedy tokens on one prompt for a 0.9B model with experts and a 4B one without, from a dense checkpoint at the f32 plan, and for MLX checkpoints of both (the 0.9B converted to affine 4-bit and to mxfp4, the 4B's 4-, 6- and 8-bit ones), kept compressed at their recorded variants and expanded in memory at load otherwise; the expanded route has run on the two 0.9B conversions alone. On the compressed route an MLX checkpoint with experts keeps its expert stacks in their stored kind, and it is kept compressed only where a `cpu` record has run its stacks' variant that way: affine 4-bit (group 64) and mxfp4, on the 0.9B conversions, where the engine and `caldrix run --backend cpu` gave the reference's 16 greedy tokens with the stacks in kind; any other stack variant expands. Elastic-12B's mxfp4 conversion is kept compressed by its variant and has no run of its own. An MLX one with an nvfp4 global scale in one of the two forms Inferno recognises (a direct multiplier declared at the top of the `quantization` block with its `scope`, or MLX's own per-module form on the expert stacks) is expanded in memory at load; that rests on Inferno's own tests over two tiny generated checkpoints, and no real checkpoint with a global scale has run. A GGUF file of it (`nemotron_h` or `nemotron_h_moe`) is read on the `cpu` lane at the f32 plan, with a dt floor of 0.001 (a GGUF file carries none) and the file's `add_bos_token` honoured, its expert stacks served as stored, in their kind; caldrix's fit counts them at their stored size and refuses a file too large for the machine before any download, while the engine loaded on its own does not size the machine. It runs only in the kinds a NemotronH GGUF record holds at each place: `Q8_0`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K` and `Q4_1` at the matmuls and `Q8_0`, `Q5_0` and `Q4_1` at the embedding, on the records of the 4B's published `Q8_0`, `Q4_K_M` and `Q4_1` files and of the 0.9B converted to `Q8_0` at the desk, where the engine and `caldrix run --backend cpu` gave the reference's 16 greedy tokens over the file's dequantized weights (no published file with experts has run). Its expert stacks run compressed only in a kind a NemotronH GGUF record has run them in: `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1` and `MXFP4`, on the records of the 0.9B converted to `Q8_0` and of five copies of it whose stacks alone were re-quantized at the desk to each other kind, where the engine and `caldrix run --backend cpu` gave the reference's 16 greedy tokens with the stacks in kind. Admission is by kind and place, not by model: Lightning-30B's published `Q4_0` file (`Q8_0` matmuls and embedding, `Q4_0` stacks) is admitted by its kinds and has no run of its own, and Elastic-12B's `Q2_K` file is refused by kind. An expert stack in any other kind is refused by kind. Every other quantized one is refused by kind, before any download, and an all-F32 one is accepted on the `cpu` lane with no real-model record, on Inferno's tests over tiny generated files alone. On the `metal` lane (one Apple M1 Max: the engine gave the `cpu` records' 16 greedy tokens for Lightning-0.9B, Nano-4B and the desk's 0.9B converted to `Q8_0`, and the tiny generated models their recorded tokens; caldrix has not run it there, and no speed is claimed) it runs resident, one sequence at a time, at the f32 plan, from a dense checkpoint or a `Q8_0` GGUF file (every quantized tensor `Q8_0`, its expert stacks decoded to f32 at load, which caldrix's fit counts); an MLX one, a GGUF file with a quantized tensor in any other kind and an all-F32 GGUF file are refused there by name, before any download. The line ends with what stays refused and where: every other lane before any download, a checkpoint of any quantization method but MLX (GPTQ, AWQ, compressed-tensors, bitsandbytes, FP8 or another) before any download, an MLX one with a global scale in any other form (before any download when its block declares it or the Hub's headers carry it, at load from a local directory), a GGUF file off the `cpu` and `metal` lanes (caldrix's own lanes; the browser's wasm tier reads one, in caldrix.js), a quantized one in a kind no record holds, and one with an F16 or BF16 matmul, embedding or expert stack, a per-tensor scale (the NVFP4 GGUFs), latent expert tensors, grouped routing without its used count, a multi-token-prediction block or a tied head, each at its header before any download, `--dtype bf16` before any download where caldrix's precheck judges the model (a local directory, a GGUF file's header, or a Hub repository the index describes) and at load otherwise, and `--weight-budget` (a streamed load) before any load or download ([models.md](models.md#what-the-import-refuses)).
  The next is Raon-1-nano's (`Raon1NanoForCausalLM`), on the `cpu` lane alone, a desk reading: on `KRAFTON/Raon-1-nano` the engine gave the 16 greedy tokens of KRAFTON's reference class at f32 on one prompt, and `caldrix run --backend cpu` and one `caldrix serve` request gave its first 11 and stopped at its 12th, the model's stop token `<|im_end|>`; it runs resident from a dense checkpoint at the f32 plan, its per-layer embedding table held at its stored size, which caldrix's fit counts (a repository looked up on the Hub before download gets no `needed` figure). The line claims no error bound for it, because two premises of the bounds derived for its operations do not hold on its weights, and ends with what stays refused: every other lane before any download, `--dtype bf16` and `--weight-budget` ([models.md](models.md#what-the-import-refuses)).
  The next is Raon-1-mini's (`Raon1MiniForCausalLM`), on the `cpu` lane alone, a desk reading: on `KRAFTON/Raon-1-mini` the engine gave the 16 greedy tokens of KRAFTON's reference at f32 on one prompt at both of its reasoning-effort steering strengths, and `caldrix run --backend cpu` and one `caldrix serve` request gave the same 16 at the default strength; it runs resident at the f32 plan from its published checkpoint, its routed experts read in place, as stored (mxfp8), from the checkpoint's files, which caldrix's fit counts as file-backed, outside `needed` (a repository looked up on the Hub before download gets no `needed` figure). The line claims no error bound for it, because the bounds derived for its operations were not read against the reference on its weights, and ends with what stays refused: every other lane before any download, `--dtype bf16` and `--weight-budget` ([models.md](models.md#what-the-import-refuses)).
  The next is Gemma 4's (`Gemma4ForConditionalGeneration`, read as text only, and `Gemma4ForCausalLM`), at E2B's size, on the `cpu` lane alone, a desk reading: on `google/gemma-4-E2B-it`, `google/gemma-4-E2B-it-qat-q4_0-unquantized` and the MLX checkpoint `JANGQ-AI/gemma-4-E2B-it-qat-JANG_4M` the engine gave the 16 greedy tokens of transformers' own Gemma 4 class at f32 on one prompt, and `caldrix run --backend cpu` and one `caldrix serve` chat request on each gave its first 8 and stopped at its 9th, the model's end-of-turn token; it runs resident at the f32 plan, its per-layer embedding table held as stored, which caldrix's fit counts, from a local directory's safetensors headers or, before any download, from the model index's record of a repository's (tested on the recorded headers; every run recorded was of a local directory); an MLX repository whose table the index does not record is refused before download, its size unknown. JANG_4M is kept compressed (affine 8-bit attention projections, affine 4-bit MLP and per-layer projections, group 32, f16 scales); another MLX conversion of E2B with a variant no `cpu` record holds is expanded in memory at load, and none has run, provided its token embedding, per-layer embedding table and per-layer gate matrices are stored dense; one that stores scales beside any of them is refused by name. The line claims no error bound, because no bound derived for its operations was read against the reference on its weights, and ends with what stays refused: every other lane (the browser's included) before any download, the other published sizes (E4B, 12B, 31B and 26B-A4B, not in this release) and any other shape from `config.json` before any weight file, an image or audio input, batched serving, speculative decoding, a GGUF file of it, a sequence resumed past row 0, `--dtype bf16` and `--weight-budget` ([models.md](models.md#what-the-import-refuses)).
  The next line is the `nvidia` lane's: how the lane is chosen, what ran on an NVIDIA card (Inferno's own tests, and `caldrix run` and `caldrix serve` by `--backend nvidia`, and `auto` choosing the GPU for that model's directory, on one GeForce GTX 1080), what runs there by the flag alone, and what is refused there.
  Then one `images on <lane>:` line per lane, in the lanes' order: `yes` where a model that takes images
  runs on that lane (today SmolVLM, `smolvlm-256m`, on `cpu`, `hip` and `metal`: 64 prompt tokens for each 512-pixel tile), else
  `no` ([run.md](run.md#images)). Then one `image generation on <lane>:` line per lane: `yes` on a lane
  where a run on record made images from a prompt (today FLUX.2 klein 4B, the `flux2-klein-4b` alias or a
  pipeline directory, on `cpu` and `metal`), with the record named in brackets — `CPU desk record` for the
  desk's run on the CPU lane, `one Apple M1 Max at 256x256` for the Metal lane's, which is all it covers
  ([run.md](run.md#generating-an-image)) — else `no`. Like the rest of the block, it says what this build
  supports, not what was probed on this machine: a Linux machine prints the `metal` line's `yes` too.
- **The last line** is a reminder: the report comes from probes, and only `caldrix run` shows a lane
  actually works.

## What each lane needs

### `metal`

- macOS. On any other system the line reads `the Metal lane exists on macOS only`.
- A binary built with Metal support; the macOS release archive is. Otherwise the line says the binary was
  built without the `metal` feature.
- A Metal device. When the device query fails, the line reads `no Metal device:` and the error.
- When usable, the line names the device. The working-set limit is not probed.

### `nvidia`

Six compute capabilities are accepted, 6.1, 7.5, 8.0, 8.6, 8.9 and 12.0: on such a card the line says
`usable`, and `--backend nvidia` runs a dense model there. Inferno's kernel and token tests, `caldrix run` and
one `caldrix serve` request passed by `--backend nvidia` with three small dense models (SmolLM2-135M,
Qwen3-0.6B and Qwen2.5-0.5B-Instruct) on one card of each capability: a GeForce GTX 1080 (6.1), an RTX 2080 Ti
(7.5), an A100 (8.0), an RTX 3060 (8.6), an RTX 4070 (8.9) and an RTX 5070 (12.0). The rest of this paragraph
names what ran on the GTX 1080 only, unless it names another card. A quantized GGUF file runs on this lane by `--backend nvidia` only (Inferno's own tests ran Q8_0 and Q4_K_M files on that card, and `caldrix run` and one `caldrix serve` request passed there on one Q4_K_M Ollama tag of SmolLM2-135M). The safetensors Qwen3.5 model runs on this lane by `--backend nvidia` only (Inferno's own tests ran it on that card, and `caldrix run` and one `caldrix serve` request passed there on Qwen3.5-0.8B-Base). A quantized Qwen3.5 file runs on this lane by `--backend nvidia` only: Inferno's own token tests ran a Q6_K and a Q8_0 file of the 0.8B on that card, and `caldrix run` and one `caldrix serve` request passed there on the Q8_0 Ollama tag `qwen3.5:0.8b`. A model that takes images (SmolVLM) runs on this lane by `--backend nvidia` only: Inferno's own token test ran SmolVLM-256M on that card, and `caldrix serve` (four image requests) and `caldrix run -i` (one reply) gave the reference tokens there. A mixture-of-experts model runs on this lane by `--backend nvidia` with `--weight-budget` only, its expert weights streamed from disk through that much of the card's memory; `--expert-host-budget` keeps the experts already read in host memory. Inferno's own token test ran Qwen3-30B-A3B that way on one GeForce GTX 1080 and one GTX 1080 Ti (eight greedy tokens of one prompt, the reference's), and on that GTX 1080 Ti `caldrix run` and `caldrix serve` (two requests) gave the same tokens with a 6 GiB `--weight-budget` and an 18 GiB `--expert-host-budget`; it ran the same way on one RTX 3060, one Tesla T4, one RTX 4070, one RTX 5070 and one A100. For any other model `--weight-budget` is refused on this lane. A quantized Qwen3.5 file whose value heads outnumber its key heads (the 27B files) and image generation are refused on this lane. For every other card the line says
`no`, and `--backend nvidia` is refused with the same reason before anything is downloaded.

**What `--backend auto` does with the GPU.** On Linux, with an NVIDIA GPU of compute capability 6.1, 7.5, 8.0, 8.6, 8.9 or 12.0 and the
NVIDIA driver, `caldrix run` and `caldrix serve` under `auto` use the GPU in two cases:

- **A dense Llama, Qwen3 or Qwen2 model in a local directory that fits the GPU's free memory.** These are
  the families whose token tests have passed on an NVIDIA GPU, and that `caldrix run` and `caldrix serve`
  have run there (SmolLM2-135M, Qwen3-0.6B and Qwen2.5-0.5B-Instruct, on one card of each accepted
  capability), and the
  directory's `config.json` says what it is before anything is loaded. `auto` uses the GPU for it ahead of
  the `hip` and `cpu` lanes.
- **When no other lane is usable,** any dense model the lane runs that fits the GPU's free memory: a model
  directory, or a Hugging Face repository (a repo id, or an alias of one) of the Qwen3, Qwen2 or Mistral
  class whose class the model index or the Hub names before the download. Without the GPU such a command
  would be refused with `no usable lane`.

Everything else keeps the lane it has on a machine with no NVIDIA GPU. While another lane is usable that
is: every model named by Hugging Face repository or alias (no model fetched from the Hub has run on an
NVIDIA GPU, so `auto` prefers the GPU for a local directory only), and a directory of the Mistral class (no
Mistral model has run on an NVIDIA GPU). In both cases it is also:
quantized, Qwen3.5 and image models; a GGUF file; Ollama references; `caldrix pool` members;
mixture-of-experts models; a model with an adapter; a model that uses the mish activation; Hugging Face
repositories of the Llama class, because a repository does not state its activation before the download; a
repository whose class is not known before the download (no model index, offline, a pinned revision); a
command that names a draft model, passes `--weight-budget`, or passes a flag the lane refuses, such as
`--max-batch 8`; a model whose fit cannot be worked out; and a GPU whose free memory cannot be read. For a
directory the fit counts the weight files' size, which over-counts a model stored wider than it runs, so a
directory close to the GPU's size stays off it. `--backend nvidia` forces the GPU for any dense model the
lane runs, and `--backend cpu` forces the CPU.

`auto` choosing the GPU has run by `caldrix run` on a local directory of each of those three models, with a
usable CPU lane beside the card, on one card of each accepted capability. `auto`'s rule for a machine where no
other lane is usable, and `caldrix serve` and `caldrix pool` under `auto`, are tested without a card. `auto` taking
the GPU says the lane runs the model, not that it is faster than the CPU lane. The free memory is read once,
before the load: if another process fills the GPU in between, the load fails and `--backend cpu` runs the
model.

What the line names is what `doctor` read:

- Linux. On any other system: `the NVIDIA lane exists on Linux only`.
- The NVIDIA driver library. When it does not load, the line reads `no NVIDIA driver library` and the
  loader's message after `detail:`. `INFERNO_NVIDIA_DRIVER` names the library by absolute path instead; a
  relative value is refused by name and nothing is loaded.
- When the driver loads and sees no card: `the NVIDIA driver reports no device`. When a driver call fails:
  `the NVIDIA driver failed`, with the failed call's status and name after `detail:`.
- When it sees a card of compute capability 6.1, 7.5, 8.0, 8.6, 8.9 or 12.0, the line says `usable` and names the card and its
  capability, then `chosen by --backend nvidia, and by auto for a dense Llama, Qwen3 or Qwen2 directory that fits its
  free memory or when no other lane is usable`, the driver version and the card's total memory.
- When it sees any other card, the line names it, its compute capability and why that capability is not
  admitted (no card of that capability has a recorded run), then the driver version and the card's memory.

`caldrix doctor` and `--backend nvidia` load the driver library to read the card. `--backend auto` loads it
only on Linux and only once it has seen that the model and the command are ones it would use the GPU for
(the two cases above); it then reads the card and, for a card of compute capability 6.1, 7.5, 8.0, 8.6, 8.9 or 12.0, its free memory.
For any other model `auto` loads nothing, and the other lanes never do. `doctor` does not read the free memory. Where no lane is
usable, `auto`'s refusal says on its `nvidia` line why it did not use a GPU
([troubleshooting.md](troubleshooting.md#no-usable-lane)).

### `hip`

- Linux. On any other system: `the AMD lane runs on Linux only`.
- The HIP runtime (`libamdhip64.so`) loads and reports a device. The line reports what happened:
  the runtime did not load (with the loader's error), it loaded and reported no device, or a HIP call
  failed. A GPU architecture other than `gfx942` is reported as a failed call.
- hipBLASLt: a `libhipblaslt.so*` file under `$ROCM_PATH/lib`, or `/opt/rocm/lib` when `ROCM_PATH` is
  unset. The line names the directory it searched.
- `ld.lld`: the `INFERNO_LLD` variable, else the `ld.lld` installed beside `caldrix`, else one on `PATH`.
- When usable, the line names the GPU architecture, its compute units and VRAM, the hipBLASLt files and
  where `ld.lld` is.

### `cpu`

- Linux. On any other system: `the CPU lane is built for Linux only`.
- An x86-64 instruction set at `x86-64-v2` or above. Below that: `this host is below
  x86-64-v2; the CPU lane cannot run here`.
- A linker: the lane links its kernels when the model loads, with `ld.lld` (the `INFERNO_LLD` variable, else
  the `ld.lld` installed beside `caldrix`, else one on `PATH`) or, when there is none, with a C compiler
  named `cc` on `PATH`. With neither: `no linker: the CPU lane links its kernels at load, and neither
  ld.lld (beside caldrix, in INFERNO_LLD or on PATH) nor cc is found`.
- When usable, the line names the instruction-set row, the physical cores (and the cgroup CPU quota
  when one is set, as in a container), where the linker is (`ld.lld at …`, else `cc at …`), and the libm version.

## Exit status

| Status | When |
| --- | --- |
| `0` | at least one lane is usable |
| `1` | no lane is usable |
| `2` | an argument was given; `caldrix doctor` takes none |

## Next

A lane that says `no` names what is missing; [troubleshooting.md](troubleshooting.md) has the fixes. With a
usable lane, ask a model something: [run.md](run.md).
