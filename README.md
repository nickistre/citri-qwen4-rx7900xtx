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
