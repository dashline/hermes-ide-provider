# Industrial Data Inference for Hermes Agent

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) model provider for [Industrial Data Inference (IDE)](https://infer.industrialdata.ca): open models (Qwen, Nemotron) on Canadian GPUs, OpenAI-compatible, billed per token to your IDE wallet.

## Requirements

- Hermes Agent **1.0.3 or newer** (`hermes --version`).
- An IDE key from <https://infer.industrialdata.ca/account> with **Internet: any Core** (or **Internet: my Cores**) turned on.

## Install

```bash
hermes plugins install dashline/hermes-ide-provider
```

It is a model-provider plugin, so it works as soon as it is installed, with no `hermes plugins enable`. Plugins are installed per profile: add `-p <profile>` for a named one.

To install from a local copy instead, copy this folder to `~/.hermes/plugins/model-providers/ide/`.

## Set your key and pick a model

```bash
hermes config set IDE_API_KEY ide_sk_...   # or set IDE_API_KEY in your environment
hermes model                               # choose "Industrial Data Inference", then a model
```

Or for one chat:

```bash
hermes chat --provider ide -m qwen4-35b-a3b
```

The provider is `ide` (aliases `industrialdata`, `industrial-data`). The model list comes from IDE's live catalog, so models IDE adds show up without updating the plugin. Speech-to-text models are left out of the chat list.

## Thinking

Every IDE chat model thinks by default. Hermes's reasoning setting maps to each model's own controls:

| Hermes setting | Qwen4 35B A3B | Qwen3.8 27B | Qwen3.6 35B A3B, Nemotron 3.5 Lightning |
| --- | --- | --- | --- |
| off / `none` | off | off | off |
| minimal, low | low | low | on |
| medium | high | medium | on |
| high | high | xhigh | on |
| xhigh, max | xhigh | xhigh | on |
| not set | the model's default (high) | the model's default (xhigh) | on |

Off is sent as `reasoning: {"enabled": false}`. Levels are sent as `reasoning_effort`, which IDE passes to the model's chat template.

## What it sends where

- **Model list:** `GET https://infer.industrialdata.ca/v1/models` (or your `IDE_BASE_URL`) when Hermes lists models. The catalog is public, so your key is not sent with it.
- **Chat:** Hermes sends your key, prompts, images, tool definitions, tool calls and their results to `https://infer.industrialdata.ca/v1/chat/completions` (or your `IDE_BASE_URL`), billed to your IDE wallet.
- The plugin reads no files, runs no commands, stores nothing, and has no telemetry. Hermes holds the key.

## Development

Tests run against a Hermes checkout:

```bash
cd /path/to/hermes-agent
.venv/bin/python -m pytest /path/to/this/plugin/tests
hermes plugins validate /path/to/this/plugin --install-deps
```
