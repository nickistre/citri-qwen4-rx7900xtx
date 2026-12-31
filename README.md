## About this branch

`main-custom` is upstream `v0.2.2` plus the items below. Each item lives on its own branch off `v0.2.2` and is merged with `--no-ff`. It needs the `main-custom` branch of the [citri core](https://github.com/kazuho/citri) fork, for item 1. Up to `4a5dbbf` the branch was based on Citron, from before it became Citri; the port was made on `main-custom-citri` and replaced those files in one merge.

Tested on an RX 7900 XTX with GSQ-RCO IQ3_S in llamacpp-amd's image (2026-12-30): the whole suite with its GPU cases (57 runs, 0 failures), sessions restored from disk after evictions and restarts, the same greedy text with and without DFlash2 on 4 prompts, and prompts of up to 514K tokens in a 512K context.

1. **Persistent prompt cache** (`feature/citri-prompt-cache-disk-tier`, `9dd80c7`, merged in `04a4463` and `8d59f19`). Adds `--cache-dir`, `--cache-disk`, `--enable-cache-disk-shared` and `--cache-min-checkpoints`; see [Persistent Prompt Cache](#persistent-prompt-cache).
   - Rewritten for Citri: the prompt cache is in the core now, and so is the disk tier. This branch has the options.
   - Unlike before, sessions with images go to disk too, since image tokens now come from the image's digest, and a session can be continued from any of its checkpoints without losing its file.
   - Files of the old tier (`*.citron.pcache-*`) are not read.
2. **OpenAI `reasoning_effort` aliases** (`feature/citri-reasoning-effort-aliases`, `0efede6`, merged in `d28319c`). `none` and `minimal` mean `off`, `medium` means `high` (the default effort), so clients and proxies that send OpenAI or llama-server values no longer get 400 "unknown reasoning effort". Other unknown values still return 400.
3. **Tool JSON spaced like the template's `tojson`** (`feature/citri-tool-json-spacing`, `3bea45a`, merged in `4b5ff09`). Tool schemas in the system prompt, and non-string arguments of earlier tool calls, are written the way llama.cpp and Hugging Face render the GGUF template's `tojson` (Python `json.dumps`: `", "` and `": "`, non-ASCII kept) instead of compact JSON. Tool-call arguments in responses stay compact.
   - Why: with reasoning off and no system message, Qwen4 denied having tools with compact JSON (0/4 calls on taki; llama-server on the same GGUF 6/6). A raw-prompt A/B went from 1/3 to 3/3 with the spacing.
4. **`tool_choice` `required` and named functions** (`feature/citri-tool-choice-required`, `4d8a96c`, merged in `17a825e`). `tool_choice` also accepts `"required"` and `{"type": "function", "function": {"name": ...}}`; a named function is the only tool offered. Either form makes the answer open with `<tool_call>`: reasoning runs as usual, then the first answer token is forced (DFlash2 verification rejects any other draft). Unknown values, unknown names and a required call without tools still return 400.
   - Why: llama_index sends `required` (Paperless-ngx AI suggestions use `tool_required=True`), and citron's 400 "tool_choice must be auto or none" surfaced as a Paperless 500.
5. **`$ref` and `anyOf` tool arguments read as JSON** (`feature/citri-tool-args-schema-refs`, `a93a653`, merged in `7117e3d`). A tool-call parameter was decoded as JSON only when its schema had a non-string `type`. Local `$ref`s (`#/$defs/...`, `#/definitions/...`) are now resolved, and an `anyOf`/`oneOf`/`allOf` branch with a non-string type also selects JSON, with the text kept if it doesn't parse. String-typed and typeless parameters still keep the text.
   - Why: Pydantic writes nested models as `{"$ref": "#/$defs/Model"}`; Paperless-ngx's AI suggestions got `tags` etc. back as JSON strings and failed validation ("Input should be a valid dictionary").
6. **Log of tool calls the model got wrong** (`feature/citri-tool-call-log`, `8d83dc2`, merged in `4d857b0`). A call that cannot be parsed reaches the client as text, and nothing on the server showed it. The server now logs `POST /v1/chat/completions: tool call: <problem>` for a malformed or unterminated call, an unknown function, an array or object argument that is not valid JSON, and a `<tool_call>` or `</tool_call>` outside of a call. The lines name the problem and the function, not the model's text. Replies are unchanged.
   - Why: Hermes strips leaked `<tool_call>` tags before it stores a reply, so their rate could not be measured when comparing IQ3_XXS with IQ3_S.
7. **Tool arguments that contain parameter tags** (`feature/citri-tool-args-markup`, `11c4981`, merged in `fc0cf51`). A value ended at its first `</parameter>`, so a call whose value contains that tag, such as a file about tool calls, failed to parse and reached the client as raw text. A value now ends at a closing tag that is followed by another parameter or the end of the call and is not part of a pair of tags inside the value. If the call can be read two ways, it is still passed on as text.
   - Why: the only source of leaked markup in llamacpp-amd's tool-call benchmark (`scripts/bench-tool-calls.py`): 29 of 390 replies with IQ3_XXS and 24 of 390 with IQ3_S.
   - Side effect: text that the model puts between two parameters becomes part of the earlier value; such calls were rejected before.

8. **Disconnect test for core 0.2.4** (`feature/citri-core-0.2.4-disconnect-test`, `fed9480`, merged in `c9cf588`). The core now raises the error of a failed write, and the test expects it. The engine is unchanged.
9. **Prompt batches in shorter GPU submissions** (`feature/citri-split-prompt-submits`, `c55c99d`, merged in `956ae70`). A prompt batch went to the GPU as one submission. It is now one per group of 8 layers, so that amdgpu's limit of 2 s applies to each.
   - Why: with an embedding model busy on the same card, prompts of about 500K tokens failed with "Vulkan returned -4" after `ring gfx_0.0.0 timeout` in the kernel log.
   - Tested on taki: two such prompts with embeddings running throughout, no timeout; the GPU suite; the same greedy text as before on 4 prompts; the same speed.

The 4096-row prefill for GSQ-RCO IQ3_S (item 7 before the port) is gone: upstream uses it for every model since `68baf34`.

---

**Citron has become [Citri](https://github.com/kazuho/citri): a runtime, and engines that each run one model on one kind of hardware, distributed as RubyGems. This repository, Citron's original home, now maintains the engine for Qwen4 on the Radeon RX 7900 XTX (`Qwen4/RX7900XTX`). See [#29](https://github.com/kazuho/citri-qwen4-rx7900xtx/issues/29) for the migration.**

**Engines for other hardware, including macOS, are listed on the [Citri wiki](https://github.com/kazuho/citri/wiki).**

# Citri for Qwen4 on RX 7900 XTX

This engine is designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response). Other RDNA3 cards are supported, provided that they have enough memory.

The table below shows the throughput in tokens/s with [Strata's frozen 65,024-token prompts](benchmark.md#iq3_xxs-with-65024-input-tokens-in-a-256k-window) in the default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.1 | 197.46 | 4,571.6 | 230.70 |
| Python | 4,565.9 | 197.62 | 4,574.9 | 362.63 |

[Benchmarks](benchmark.md#iq3_xxs-with-65024-input-tokens-in-a-256k-window) · [Near-full window](benchmark.md#iq3_xxs-with-261673-input-tokens-in-a-256k-window) · [llama.cpp and Strata](benchmark.md#q4-and-iq3-against-llamacpp-and-strata-at-64k) · [Reproduction](benchmark.md#reproduce-the-iq3_xxs-results)

This repository is the `Qwen4/RX7900XTX` engine of Citri. The `citri` command, its OpenAI-compatible server and the chat UI come from the [citri core repository](https://github.com/kazuho/citri).

## Install Using Gem

Installing the gem builds the engine. It needs Ruby 3.2 or later with its development headers, Git and Git LFS, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc` from shaderc 2025.2 or later, SPIR-V Headers, SPIR-V Tools and `unzip`.

```sh
gem install citri-qwen4-rx7900xtx
citri --engine Qwen4/RX7900XTX --listen
```

The gem brings in the `citri` gem and fetches the llama.cpp and LangFix commits it pins. `citri` then serves the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1` and the chat UI at `http://127.0.0.1:8080/`.

The first start downloads the following into the Hugging Face cache. Later starts reuse them, also offline.

| Download | From |
| --- | --- |
| GSQ-RCO IQ3_XXS model (15.5 GB) and its shared Q8_0 n-gram table (21.8 GB) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| DFlash2 drafter (BF16, 0.8 GB), gufo-org's conversion of [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | [gufo-org](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) |
| Vision projector (BF16, 0.9 GB) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |

On an RX 7900 XTX, the server keeps two sessions of up to 262,144 tokens in GPU memory by default and uses 19.9 GiB after startup, and about 0.9 GiB more once it has encoded an image. Other sessions move to main memory.

The main options are:

- `-m MODEL`: the model to run. `ista:iq3xxs` is the default, and `ista:q4ks` is the Q4_K_S model (20.9 GB). A path runs a local GGUF: pass its first shard, and the engine finds the second in the same directory. [Unsloth's UD-IQ4_XS and UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) are also supported.
- `--listen [HOST:]PORT`: listen on another address. Without `--listen`, `citri` answers one prompt from stdin; the answer goes to stdout and the reasoning to stderr.
- `--context-size N`: the longest session, in tokens (default 262,144, or less to fit in GPU memory).
- `--parallel N`: answer up to N requests at a time, in turns of about a second (default 1).
- `--gpu-sessions N`: keep N sessions in GPU memory (default: as many as fit beside the image encoder). With 1, the server uses 17.1 GiB.
- `--cache-size MIB`: main memory for the other sessions (default 4,096).
- `--draft FILE`, `--mmproj FILE`: use a local drafter or vision projector.
- `--disable-draft`, `--disable-vision`: run without speculative decoding or image input.
- `--reasoning off|low|high|xhigh`: the reasoning effort (default `high`). Sampling follows the [defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off.

`citri --engine Qwen4/RX7900XTX --help` lists all options.

## Building Manually

Build from a checkout with the tools above and Rake, using the `citri` gem for the command and the chat UI:

```sh
gem install citri
git clone https://github.com/kazuho/citri-qwen4-rx7900xtx.git
cd citri-qwen4-rx7900xtx
git submodule update --init
rake
citri -I lib --engine Qwen4/RX7900XTX --listen
```

`-I lib` adds this checkout to the launcher's load path. `rake test` runs the tests; with Minitest 6, first run `gem install minitest minitest-mock`. `bin/citri-engine` runs one generation in this engine directly and reports its timings, for benchmarks and profiling; it accepts the same model and sampling options, and `--raw-prompt` completes stdin verbatim. `rake gem` builds the gem from the checkout.

## Features

### DFlash2 Drafter

The engine loads gufo-org's BF16 drafter as `llama-quantize --tensor-type 'selector_.*=bf16' … q8_0` would convert it, with its matrices in Q8_0 and its selector tables in BF16, so no conversion step is needed. A local drafter can be in either format.

### Images

Chat messages can include images as `image_url` parts with base64 data URLs. Citri encodes each image on the GPU with llama.cpp’s mtmd, which takes 1.3 GiB while it runs. When that much is not free and GPU memory holds one session, its K/V moves to main memory for the time.

### Persistent Prompt Cache

By default, sessions are lost when the server stops, and those that `--cache-size` has no room for are dropped. To keep them in files, give the cache a directory and a limit in MiB:

```sh
citri --engine Qwen4/RX7900XTX --listen --cache-dir /var/cache/citri --cache-disk 100000
```

A session goes to disk when `--cache-size` would drop it or leave it fewer than `--cache-min-checkpoints` checkpoints (default 1; `-1` keeps all, `0` never writes for this reason), when it is too large for `--cache-size`, and at exit, the one used last first. A later request that goes on with it, or shares its beginning, continues from the file. Allow for the time that writing takes when something stops the server with a timeout.

Files are named `MODEL.citri.pcache-HASH-N`. The hash covers the model, the drafter, the projector, the adapter and `--enable-langfix`; files of the same model with another hash are deleted at start. `-1` means no limit; otherwise the files used least recently go first. With `--enable-cache-disk-shared`, the limit covers every `*.pcache-*` file in the directory, as llama-server's `--cache-disk-shared` does, and files with another hash stay.

This needs the `main-custom` branch of the citri core fork.

### Fixing Language Mixtures

Use `--enable-langfix` to reduce unintended language switching in the answer. Citri skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature

[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Three-pass Adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. DFlash2 works with the three-pass target as well.

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [Citri wiki](https://github.com/kazuho/citri/wiki).

Citri takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
