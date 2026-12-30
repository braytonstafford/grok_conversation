# xAI Grok Conversation

**Home Assistant conversation agent + cloud Voice TTS/STT + AI Task, powered by xAI Grok.**

One Marketplace install → **Conversation agent**, **Speech-to-text**, **Text-to-speech**, and **AI Task** engines that use your existing xAI API key.

<!-- ha-marketplace:exclude-start -->
[![Open your Home Assistant instance and open a repository in the Marketplace.](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=braytonstafford&repository=grok_conversation&category=integration)
[![GitHub release](https://img.shields.io/github/v/release/braytonstafford/grok_conversation)](https://github.com/braytonstafford/grok_conversation/releases)
[![HA](https://img.shields.io/badge/Home%20Assistant-2026.7%2B-blue)](https://www.home-assistant.io/)
<!-- ha-marketplace:exclude-end -->

---

## What's included

| Engine | Where it appears | API |
| --- | --- | --- |
| **Conversation** | Voice assistants → Conversation agent → **Grok** | Chat / tools / live search |
| **Speech-to-text** | Voice assistants → Speech-to-text → **xAI Grok** | `POST https://api.x.ai/v1/stt` |
| **Text-to-speech** | Voice assistants → Text-to-speech → **xAI Grok** | `POST https://api.x.ai/v1/tts` (unary) · `wss://api.x.ai/v1/tts` (streaming; same path as docs.grok.com `wss://api.grok.com/v1/tts`) |
| **AI Task** | Automations → `ai_task.generate_data` / `ai_task.generate_image` / `ai_task.evaluate` → **Grok AI Task** | Chat Completions + Imagine generate/edit + structured evaluation |

Replace Piper / speech-to-phrase with Grok cloud quality while keeping your Satellite1 (or any Assist pipeline) wake word local.

---

## Features

| Feature | Description |
| --- | --- |
| **Assist / LLM tools** | Control exposed HA entities via the standard LLM HASS API |
| **AI Task** | `ai_task.generate_data` (structured JSON + image/PDF/document attachments), `ai_task.generate_image` (optional reference attachments → Imagine edits), and `ai_task.evaluate` when Home Assistant exposes it (noul/choice/score probabilities via the same structured-output path; available on HA 2026.11+, no-op on HA 2026.7/2026.10) |
| **xAI TTS** | 25+ expressive voices (Eve, Ara, Rex, Luna, …), speed, languages; Assist streaming via documented WebSocket TTS with POST fallback |
| **xAI STT** | Multilingual transcription (25+ languages), PCM/WAV from Assist satellites |
| **Voice API check** | Probes the key for Voice access at setup; warns if chat-only |
| **Interaction modes** | `tools` · `pipeline` · `chat_only` |
| **Live Search** | Web / X / Full + citations; in-loop tools or legacy pre-search |
| **Services** | `ask`, `photo_analysis`, `home_briefing`, image/content generation |

### Live Search strategies

When Live Search is **off** (default), Assist uses Chat Completions only — no change.

When Live Search is **web** / **x** / **full**:

| Strategy | Behavior |
| --- | --- |
| **Pre-search** (default) | Legacy two-pass (#26): a Responses search call builds a brief, then the Chat Completions HA tool loop runs. Existing entries without a strategy option keep this path. |
| **In-loop** | One Responses loop with `web_search` / `x_search` **and** HA function tools. The model chooses whether (and when) to search; server-side search runs inside xAI, HA tools execute locally. Final assistant text is delivered via the Assist delta stream so the UI is not blank while the Responses turn finishes. |

Optional domain / X-handle / date filters apply to both strategies.

### Code interpreter

Opt-in per conversation subentry (**Configure → Code interpreter**, default off). When enabled, Assist uses the Responses API with xAI’s documented server tool `{"type":"code_interpreter"}` ([Code execution tool](https://docs.grok.com/developers/tools/code-execution)) beside HA function tools.

- **In-loop** Live Search: `web_search` / `x_search` and `code_interpreter` share one Responses loop.
- **Pre-search** Live Search: the legacy search brief still runs first; `code_interpreter` then joins the HA tool loop without re-attaching search tools.
- Requests `include: ["code_interpreter_call.outputs"]` so stdout/stderr can be surfaced if the model returns no assistant text.
- Successful calls are billed by xAI (~$5 / 1,000) in addition to tokens; when `cost_in_usd_ticks` is present it is used as the full USD amount for that turn, otherwise the sensor adds $0.005 per successful call on top of the token estimate.
- Chat Completions alone cannot host this tool — the integration reuses the Responses path from in-loop Live Search (#56).

### Server-side conversation memory

Opt-in per conversation subentry (**Configure → Server-side conversation memory**, default off). When enabled, Assist uses the Responses API with `store: true` and remembers the last `response.id` per **subentry +** Home Assistant `conversation_id` (in-memory LRU, max 500, with a TTL). Follow-up turns send `previous_response_id` plus **only the new user input**, instead of replaying the full chat log ([Generate text → Chaining](https://docs.grok.com/developers/model-capabilities/text/generate-text)).

- xAI retains stored responses **server-side for 30 days**, then deletes them. This integration’s local id cache uses the same 30-day TTL and is cleared on HA restart / integration reload.
- Compatible with HA tool calls, in-loop Live Search, code interpreter, and Assist streaming — those still use the Responses loop; memory only changes how history is continued across turns.
- **Document / PDF turns** upload Files API ids that are deleted when the turn ends, so those turns do **not** leave a chainable id (the next turn does a full replay).
- If the stored id is expired or rejected, Assist clears it and retries **once** with a full history replay (the retry does not consume a tool-iteration slot).
- The stored id is cleared when the **model**, raw configured prompt template, tool definitions/filters, Assist/`llm_api` selection, interaction mode, related flags (home-context setting, location context, voice-optimized, send-user-name), caller `extra_system_prompt`, or **Assist exposure list** (entity ids + names/areas, not live states) change (fingerprint mismatch), including auto model routing between turns. The fingerprint uses those **raw/stable inputs** — never rendered system text or entity states — so minute-to-minute home/time context and state-only changes cannot reset the chain. Adding or removing an exposed entity (or renaming it) does start a new chain.
- Volatile / per-turn values are built separately and, because xAI rejects `instructions` together with `previous_response_id`, follow-up turns omit `instructions` and deliver them as a **system input item**: the current rendered user prompt (so Jinja output that depends on sensors/`now()` reaches the model without resetting the chain), the current HA API prompt (exposed devices/areas/satellite context), the caller `extra_system_prompt`, integration home context (local time, person presence, weather), HA’s date/time line when Assist/`GetDateTime` (including namespaced `llm__GetDateTime`) is absent, and per-turn pre-search briefs (#85).
- **Token growth:** each chained turn resends the **full** rendered user prompt and the **full** HA Assist API prompt (every exposed device/area), plus home/time and any caller extras, as a system input item. xAI retains those updates in the server-side conversation for the life of the stored response chain (up to 30 days), so they **accumulate** as additional input tokens on later turns even when the lists did not change. The model is instructed to prefer the latest values. Long Assist sessions with many exposed entities therefore cost more tokens than a short local full-history replay would suggest.
- **Caveat:** only the raw Jinja template string is fingerprinted — changes in *rendered* template output do not reset the chain; the current render is delivered on each chained turn instead. Generated person/weather values are flattened to a single line so multiline attributes stay structured.
- `store=true` is sent only when this option is on; with the option off, Responses requests omit `store` (unchanged from prior behavior).

### Custom tools (YAML)

Opt-in per conversation subentry (**Configure → Custom tools (YAML)**). Paste a YAML list of tools Grok can call **alongside** Assist tools. Leave empty to disable. Each tool needs `name`, `description`, JSON Schema `parameters`, and an `action`:

- `service` / `script` — call an **allowlisted** Home Assistant service with Jinja-templated `data` / `target` (arguments are template variables). Allowed domains: `light`, `switch`, `fan`, `cover`, `climate`, `media_player`, `scene`, `input_*`, `counter`, `timer`, `vacuum`, `lock`, `number`, `select`, `button`, `humidifier`, `water_heater`, `valve`, `siren`, and exposed `script.*` only. For `scene.*`, every entity listed in the scene’s `entity_id` attribute must also be Assist-exposed. Declaring `service: script.<name>` (or `type: script`) always requires that script entity to be Assist-exposed.
- `template` — evaluate a **limited** Jinja `value_template` with the tool arguments (formats/transforms args only — **no** `states()` / hass access)

Declared parameter constraints (`enum`, `minimum` / `maximum`, `minLength` / `maxLength`, `pattern`, `additionalProperties: false`, nested `items` / `properties`) are enforced at call time—including when `type` is omitted but constraints imply a type; violations return a tool error and **no** Home Assistant service is called. Nested schema keys that were previously ignored (for example `uniqueItems`, `examples`, or schema-valued `additionalProperties`) now **invalidate the saved custom-tools YAML at load**, so those tools are dropped until the schema is fixed. Entity, area, device, label, and floor targets are resolved with HA’s target helpers. **`target.exclude` only** is a selector; `data.exclude` is allowed solely as a named-script field (rejected for other domains). Unknown/null/empty exclude selector values are rejected at config time. Matching selector keys in `target` and `data` are combined rather than overwritten. Entity ids are normalized (`strip` + lowercase) before subtraction. **Helper groups** (light/switch/cover/…), old-style `group.*`, and nested group members inside scenes are expanded recursively via the `entity_id` attribute (cycles fail closed) for includes, excludes (including when a group is matched by area/device/label/floor), and scene membership checks; scenes that would still reach an excluded entity are denied. Excluding a scene removes that scene from the call (other targets still run). An excluded entity with no state (for example an unloaded YAML group) fails closed. **Every** resolved entity must be **exposed to Assist**, or the call is denied (`scene.apply` also checks exposure of `data.entities`). Targeting `all` is rejected. Domain/service ids are lowercased and must be plain `[a-z0-9_]+`. Reserved names (`Hass*`, `intent__*`, `GetLiveContext`, `web_search`, `x_search`, `code_interpreter`, …) are rejected. Template/service failures return to the model as tool errors. Custom tool specs are included in the response-memory fingerprint.

**Chat Only** mode (`Chat Only (no device control)`): Assist tools stay off, and **only `type: template` custom tools are attached** (service/script and any other action types are dropped). Use tools or pipeline mode when you want device-controlling custom tools.

```yaml
- name: set_porch_brightness
  description: Set the porch light brightness (1–255)
  parameters:
    type: object
    properties:
      brightness:
        type: integer
        minimum: 1
        maximum: 255
    required: [brightness]
  action:
    type: service
    service: light.turn_on
    target:
      entity_id: light.porch
    data:
      brightness: "{{ brightness }}"

- name: format_greeting
  description: Build a short greeting from a name argument
  parameters:
    type: object
    properties:
      name:
        type: string
    required: [name]
  action:
    type: template
    value_template: "Hello, {{ name }}!"
```

### Attachments (images + documents)

`ai_task.generate_data` accepts HA media attachments. **Images** stay on Chat Completions as `image_url` data URIs (≤25 MB). **Documents** (PDF, plain text, Markdown, CSV, JSON, common code/text types) upload to the xAI Files API (≤50 MB each, ≤100 MB / 5 files per turn) and attach as Responses `input_file` + `file_id` — xAI file chat is Responses-only and auto-enables document search. Unsupported types and oversize/invalid PDFs raise clear errors before the model call. Image-only turns keep the previous Chat Completions path.

Assist conversation will use the same pipeline when Home Assistant supplies `UserContent.attachments` (AI Task already does).

### Example: AI Task automation

```yaml
- action: ai_task.generate_data
  data:
    task_name: Driveway check
    entity_id: ai_task.grok_ai_task
    instructions: How many cars are in the driveway?
    attachments:
      media_content_id: media-source://camera/camera.driveway
      media_content_type: image/jpeg
    structure:
      cars:
        selector:
          number:
  response_variable: result

- action: ai_task.generate_data
  data:
    task_name: Summarize report
    entity_id: ai_task.grok_ai_task
    instructions: What was total revenue in this report?
    attachments:
      media_content_id: media-source://media_source/local/sales-report.pdf
      media_content_type: application/pdf
  response_variable: report
```

---

<!-- ha-marketplace:exclude-start -->
## Installation (Marketplace)

On **Home Assistant 2026.11+**, open **Settings → Marketplace**, search **xAI Grok**, and install (or use the badge above for one click). Then:

1. Restart Home Assistant if prompted
2. Settings → Devices & Services → Add Integration → **xAI Grok Conversation**
3. Paste API key from [console.x.ai](https://console.x.ai/)

On **Home Assistant 2026.7–2026.10**, use HACS instead: the integration is in the HACS default list (no custom repository needed). Download **xAI Grok (Conversation + Voice TTS/STT)**, restart, then add the integration as above.
<!-- ha-marketplace:exclude-end -->

### Wire Assist (Voice assistants UI)

1. **Settings → Voice assistants →** edit *Local Assistant* (or add one)
2. **Conversation agent** → **Grok**
3. **Speech-to-text** → **xAI Grok** · Language e.g. `en` / English
4. **Text-to-speech** → **xAI Grok** · Language e.g. `en` · **Voice** → Eve / Ara / Rex / …
5. **Try voice** to preview TTS
6. Save / Update

Default voice/language can also be set under the integration **Configure** options (TTS voice, TTS language, STT language, speed).

### Voice API access

Setup probes your key against the Voice endpoints. If chat works but TTS/STT fail:

- In the [xAI console](https://console.x.ai/), ensure the key/team has **Voice** enabled
- Check HA logs for `xAI Voice API not available for this key`
- Conversation still loads; only TTS/STT need Voice permissions

### Streaming TTS

When Home Assistant exposes `TTSAudioRequest` / `async_stream_tts_audio` (HA 2026.7+), **xAI TTS** prefers xAI’s documented **WebSocket** streaming endpoint (`wss://api.x.ai/v1/tts`, same `/v1/tts` path as [docs.grok.com Text to Speech](https://docs.grok.com/developers/model-capabilities/audio/text-to-speech): `text.delta` → `text.done` → `audio.delta` / `audio.done`).

- Assist can start playback as audio chunks arrive instead of waiting for a full MP3.
- On any WebSocket failure **before** audio is yielded, the entity falls back to the existing unary `POST /v1/tts` path and returns that MP3 as a single chunk.
- Non-streaming callers (`async_get_tts_audio` / “Try voice”) keep using POST only.

---

## Configuration options

Config entries follow the Home Assistant **subentry** model (same pattern as core OpenAI / Anthropic / Google): a **parent entry** holds the xAI API key (plus TTS/STT/budget), with addable **Conversation** and **AI Task** subentries. Parent **Configure** holds TTS/STT and budget; reconfigure each subentry for Assist or AI Task settings. Existing installs migrate automatically (config entry minor version 4) without changing conversation entity ids.

The config flow **aborts** if you try to add a second parent with the same API key (legacy duplicates already in the registry are left alone and are not merged). Services that take a config entry (`generate_content`, `ask`, …) resolve Assist options from an optional `conversation_entity` / `conversation_subentry_id`, otherwise the conversation subentry with the lexicographically lowest `subentry_id`. Migration rewrites the existing service device’s identifiers to the conversation subentry (area / name / labels stay with Assist); TTS/STT/usage sensors keep unique_ids on `entry_id` and attach to a fresh parent device (so any area, name, or labels on the old shared device no longer apply to them). Downgrading below this release recreates a conversation entity keyed by `entry_id` with default Assist options.

| Scope | Option | Notes |
| --- | --- | --- |
| Parent | Enable xAI TTS / STT | Toggle engines (reload after change) |
| Parent | Default TTS voice / language / speed | Eve, Ara, Rex, … · `en`, `es-ES`, … · 0.7–1.5 |
| Parent | Default STT language + optional STT options | Keyterms, keep filler words, VAD threshold (0=off) |
| Parent | Budget warning (USD) | 0 = off |
| Conversation subentry | LLM HASS API | Assist control (not "No control") |
| Conversation subentry | **Chat / Fast / Fallback / Vision model** | Live list from xAI API; vision fallback default `grok-4.3` |
| Conversation subentry | Live Search | off / web / x / full |
| Conversation subentry | Live Search strategy | **Pre-search** (default): Responses search brief → Chat Completions HA tool loop. **In-loop**: `web_search` / `x_search` beside HA tools in one Responses loop |
| Conversation subentry | Code interpreter | Opt-in xAI `code_interpreter` server tool (Python sandbox). Default **off**. Runs on the Responses path beside HA tools and in-loop web/X search |
| Conversation subentry | Server-side conversation memory | Opt-in Responses `previous_response_id` + `store=true` (default **off**). xAI keeps responses 30 days; local id TTL matches |
| Conversation subentry | Custom tools (YAML) | Opt-in YAML tools (service/script/template) beside Assist tools; empty = off |
| Conversation subentry | Search filters (optional) | Web domains (max 5); X handles (max 20) + `from_date`/`to_date` |
| Conversation subentry | Interaction mode | tools / pipeline / chat_only |
| AI Task subentry | Name, chat model, image model | `ai_task.generate_image` / `ai_task.evaluate` (HA 2026.11+ when EVALUATE is exposed); use `grok-imagine-image-2.0` for reference edits |
| Sensors | Usage | Total / prompt / completion / **cached prompt** tokens, request count, estimated cost |

---

## Services

### `grok_conversation.generate_image`

Generate images with Grok Imagine. Only documented xAI parameters are sent. With `reference_images`, the call uses `POST /v1/images/edits` (JSON data URI / public URL) instead of `/v1/images/generations`.

| Field | Notes |
| --- | --- |
| `prompt` | Required |
| `model` | Default `grok-imagine-image`. Prefer `grok-imagine-image-2.0` for edits (and optional `quality`). `grok-imagine-image-quality` was [retired Nov 2 2026](https://docs.x.ai/developers/migration/imagine-image-quality-nov-2) and redirects to `grok-imagine-image-2.0` at `quality: low` |
| `aspect_ratio` | Optional (`1:1`, `16:9`, `9:16`, …). Omit for xAI `auto` |
| `resolution` | Optional `1k` / `2k` |
| `quality` | Optional `low` / `medium` / `auto` (2.0 only) |
| `n` | 1–10 (default 1) |
| `response_format` | `url` (default) or `b64_json` |
| `reference_images` | Optional. Media-source id, local path (`allowlist_external_dirs`), `camera.`/`image.` entity, or public `http(s)` URL. JPEG/PNG/WebP (magic-byte sniffed), ≤10 MB each / 20 MB total, up to 5. **Requires an edit-capable model** (`grok-imagine-image-2.0`). The default `grok-imagine-image` is text-to-image only and rejects attachments even though the AI Task entity advertises attachment support for `generate_data` |

Deprecated (still accepted): `size` (mapped to aspect ratio), `style` (ignored), `quality: standard|hd` (ignored).

```yaml
action: grok_conversation.generate_image
data:
  config_entry: YOUR_ENTRY_ID
  prompt: A cozy living room at dusk
  aspect_ratio: "16:9"
  response_format: b64_json
  model: grok-imagine-image-2.0
```

Edit with a reference image (snapshot or local file):

```yaml
action: grok_conversation.generate_image
data:
  config_entry: YOUR_ENTRY_ID
  model: grok-imagine-image-2.0
  prompt: Render this as a pencil sketch with detailed shading
  reference_images:
    - /config/www/living_room.png
```

```yaml
action: ai_task.generate_image
data:
  task_name: Sketch the driveway
  entity_id: ai_task.grok_ai_task
  instructions: Render this as a pencil sketch with detailed shading
  attachments:
    - media_content_id: media-source://camera/camera.driveway
      media_content_type: image/jpeg
```

Response includes `images` (list of `{url}` or `{b64_json}` plus `mime_type` when present). When `response_format=url`, `url` is also set to the first image URL.

### Vision services

`photo_analysis`, `query_image`, `generate_content` (with image files), and AI Task attachments share one resolution rule: an **image-capable chat model always wins**; the **Vision model** option is only the fallback when the chat model cannot take images (default `grok-4.3`). Per-call `model` overrides remap retired ids (`grok-2-vision-*`).

---

## Troubleshooting

**xAI Grok missing from STT/TTS dropdowns**

- Update to **1.7.0+**, restart HA
- Integration → Configure → **Enable TTS** / **Enable STT** on
- Confirm entities under Developer Tools → States (`tts.`, `stt.`)

**TTS/STT errors in logs**

- Key must allow Voice (`/v1/tts`, `/v1/stt`)
- Re-save the integration after enabling Voice on the key

**Tools / device control**

See 1.6.2 notes — real tool payloads + ToolInput fix. Set LLM HASS API to Assist and expose entities.

---

## Development

```text
custom_components/grok_conversation/
  __init__.py          # setup + services + platforms + migration
  entity.py            # shared LLM base (tool loop, structured output, attachments)
  conversation.py      # Assist conversation agent
  ai_task.py           # AI Task entity (generate_data + generate_image + evaluate)
  tts.py               # TextToSpeechEntity → /v1/tts
  stt.py               # SpeechToTextEntity → /v1/stt
  voice_api.py         # HTTP client + Voice probe
  voice_const.py       # voices + languages
  config_flow.py       # parent options + conversation / ai_task_data subentries
  sensor.py / usage.py
```

CI: Hassfest + Marketplace (hacs/action) validation + pytest on push/PR/nightly.

Pytest matrix:

| Job | HA target | Test plugin |
| --- | --- | --- |
| `latest` | 2026.12.4 (`openai==3.26.0`) | official [`pytest-homeassistant`](https://pypi.org/project/pytest-homeassistant/) |
| `ha-2026.7` | 2026.7.0 (minimum / `hacs.json`) | [`pytest-homeassistant-custom-component`](https://pypi.org/project/pytest-homeassistant-custom-component/) |

Do not install both plugins in one environment — they supply overlapping fixtures. Shared helpers import `MockConfigEntry` via `tests/ha_testing.py` so either plugin works. Dependency bumps are proposed by Dependabot (grouped pip + GitHub Actions); they are not auto-merged.

---

## Version

**Unreleased** — Fallback read-only allowlist follow-up (#103): HA's built-in calendar and to-do read tools (`CalendarGetEventsTool`, `TodoGetItemsTool`) are recognized via `isinstance` against their exact HA classes (helpers on 2026.7, component modules on 2026.10+), so a mid-turn primary failure during those reads can still fall back. On HA 2026.7, an `IntentTool` named `HassGetState`/`GetState` is trusted only when its handler is HA's own `GetStateIntentHandler` (class/module) — never by name or namespace; a local custom intent with that name stays state-changing. Remote MCP `readOnlyHint` remains untrusted.

**Unreleased** — Response memory treats a partially malformed Assist exposure map as unresolved (#100): if any entry has an unexpected shape, fingerprinting fails closed like a missing helper (one debug log, store cleared, full-history turn, no chain) instead of silently dropping the bad entries. Behavior tests cover mixed valid/invalid flat and bucketed maps.

**Unreleased** — Custom tools exclude follow-up (#93): excluding a scene in `target.exclude` removes that scene from the call (other scene targets still run) instead of denying the whole call; an unregistered YAML group listed in `target.exclude` before it has loaded (no `entity_sources` entry and no member attribute) fails closed so its members cannot be acted on through another target. Behavior tests exercise HA service entry points for both cases.

**Unreleased** — Keep provider error bodies and model output out of document-upload and AI Task evaluation errors (#106): Files API upload failures raise metadata-only `HomeAssistantError` messages (type / status / request id) with the xAI body at DEBUG and `__cause__` suppressed; evaluation choice/parse failures keep the question id but omit model choice text and parsing exception values (detail at DEBUG). Caplog regressions exercise AI Task `generate_data` upload and evaluate entry points with sentinel payloads.

**Unreleased** — Stop logging model output, tool content, and voice payloads at WARNING+ (#91): error/warning paths across conversation, AI Task, entity/tool loops, helpers, custom tools, and TTS/STT log only exception type / HTTP status / request id (plus lengths where useful); full exception text and model/voice bodies stay on DEBUG. Raised `HomeAssistantError` messages that Home Assistant may persist (TTS manager, script runner, AI Task / service calls) are also metadata-only — TTS suppresses `__cause__` so HA ERROR lines cannot inherit the xAI body. Deprecated `generate_image` size/quality warnings log the field name only (values at DEBUG). Caplog regressions cover sentinel leaks including HA’s TTS pipeline and script-executed services. Keeps #81’s no-chat-text-at-INFO guarantee.

**Unreleased** — Fallback safety follow-up (#96): synthetic tool results for interrupted calls use a fixed generic message ("This action may already have run…") instead of replaying raw exception text (including never copying one parallel tool's error onto another). Read-only status for fallback is proven only via `isinstance` against HA's own built-in tool classes (exact modules), local HA/this-integration annotations, or template custom tools — never via tool names or NamespacedTool namespaces. Bare or namespaced MCP tools named `GetLiveContext` (including MCP servers titled Assist/HomeAssistant/LLM) and remote MCP `readOnlyHint` annotations stay state-changing so fallback cannot repeat a write.

**1.13.1** (2026-12-30) — Server-side conversation memory no longer resets when only generated time/date or home-state context changes. The fingerprint hashes raw/stable inputs (prompt template, model, tool schemas, Assist/`llm_api` ids, interaction mode, flags, caller `extra_system_prompt`, and Assist-exposed entity ids/names — not live states or rendered system text). Chained turns omit `instructions` and deliver the current rendered prompt, HA API prompt (exposed devices/areas), caller extra, home/time context, and pre-search briefs as a system input item (including HA date/time when namespaced `llm__GetDateTime` is absent). Exposure add/remove resets the chain; state-only changes keep it. If Assist exposure cannot be read reliably, memory refuses to chain (full-history turn) instead of silently continuing. Jinja render changes update via the chained input without resetting. Full prompt/API sections accumulate in xAI’s server-side history (token cost grows with chain length and exposure size) (#85).

**1.13.1** (2026-12-30) — Keep conversation image/file attachments on every Chat Completions round after tool calls (streaming and non-streaming), including when the user message content is already a list; Responses document turns continue to chain the uploaded file via `previous_response_id` (or keep it on id-less replay) (#84).

**1.13.1** (2026-12-30) — Keep structured AI Task `text.format` / `response_format` on every model round after tool calls (Responses document path and Chat Completions), including when the tool round had no assistant text (#83). Unstructured Responses turns no longer drop tools or forward the model reply as a plain `text` string on follow-ups — they omit `text` and keep tools available so further tool calls remain possible.

**1.13.1** (2026-12-30) — Don't retry the fallback model after a state-changing Assist/custom tool has already been dispatched on the primary (Chat Completions and Responses); keep the tool history (with synthetic error results for interrupted calls so the next turn is API-replayable) and warn that actions may already have run. Mid-stream httpx timeouts/disconnects still fall back when no write ran; unannotated `mcp__*` tools count as writes. Unexpected local errors no longer fall through to the fallback (#82).

**1.13.0** (2026-12-30) — Custom YAML tools hardenings (#80): enforce declared parameter constraints (`enum`, min/max, length, pattern, `additionalProperties: false`, nested `items`/`properties`, inferred types, reject NaN/Inf; compile patterns at config time) before any service call — previously accepted nested schema keys such as `uniqueItems` / `examples` or schema-valued `additionalProperties` now invalidate the saved YAML at load (fail-safe). Require Assist exposure for `service: script.<name>` the same as `type: script`; honor `target.exclude` only (`data.exclude` is script-only passthrough; rejected for other domains), reject unknown/null/empty exclude selector values, normalize entity ids, recursively expand helper groups (light/switch/cover/…) and old-style groups via the `entity_id` attribute for includes, excludes, and scene members (deny when a scene would still reach an excluded entity); combine colliding target/data selectors; check `scene.apply` `data.entities` exposure; in **Chat Only** mode attach only `type: template` tools.

**1.13.0** (2026-12-30) — Fix API key validation so setup and the config flow actually await `models.list` (the previous executor path discarded the awaitable and never checked the key). Rejected keys raise `ConfigEntryAuthFailed` and start a reauth flow; replacing the key reloads the existing entry and its subentries. Connection failures still raise `ConfigEntryNotReady`. (#77)

**1.13.0** (2026-12-30) — Treat aiohttp `TimeoutError` like other voice network failures (#79): the setup Voice probe returns unavailable and logs a warning so conversation / AI Task / TTS / STT still load; unary TTS and STT wrap timeouts as `XAIVoiceError` (streaming TTS fallback unchanged). `asyncio.CancelledError` is not swallowed.

**1.13.0** (2026-12-30) — Don't log conversation user text at INFO (#81): Assist turn logs keep mode/device_id metadata at INFO and move the user message (and sqlite rendered-query text) to DEBUG.

**1.13.0** (2026-12-30) — CI latest leg moves to Home Assistant 2026.12.4 with official `pytest-homeassistant` 2026.12.4 (pins match HA package constraints, including `openai==3.26.0`). Keep the `ha-2026.7` PHACC leg. Dual-plugin-safe test imports (detect via importlib; fail if both plugins are installed); AI Task evaluate tests require real HA types on the latest leg (`GROK_REQUIRE_EVALUATE_TYPES`). Pytest installs against each HA version’s `package_constraints.txt` and asserts the expected HA version. Tests use a writable `hass_tmp_config_dir` so HA 2026.12 TTS cache init can create its `tts/` folder. Grouped Dependabot for pip + GitHub Actions (no auto-merge; PHACC ignored so the min leg stays on 2026.7).

**1.12.1** (2026-12-26) — Marketplace readiness for Home Assistant 2026.11+: README Marketplace wording and official install badge (with `ha-marketplace:exclude` markers for GitHub-only badge/install steps); `categories` and `connectivity` in the manifest; local `brand/` icons; drop undocumented `render_readme` from `hacs.json`; rename the HACS validation workflow to Marketplace Validation.

**1.12.0** (2026-12-26) — **Custom YAML tools**: opt-in conversation subentry field for user-defined tools (name, description, JSON Schema parameters, service/script or Jinja template action); validated in the config flow; exposed beside Assist tools; respects Assist exposure + a conservative service-domain allowlist; template/service errors return to the model; included in the response-memory fingerprint; works with streaming, search, code_interpreter, and previous_response_id. **Server-side conversation memory**: opt-in per conversation subentry (default off) chains Responses turns with `previous_response_id` + `store=true`, keeps the last response id in an LRU (subentry-scoped) with a TTL, fingerprints model + full tool specs, skips chaining after document uploads, sends only new input on follow-ups, retries once with full replay if the id is rejected (outside the tool-iteration cap), and notes xAI’s 30-day retention. **Code interpreter**: opt-in per conversation subentry (default off) adds xAI Responses `code_interpreter` beside HA tools and in-loop web/X search; includes `code_interpreter_call.outputs`, surfaces logs when needed, and records per-call tool cost. **Streaming TTS**: WebSocket `wss://api.x.ai/v1/tts` (`text.delta` / `audio.delta`, per xAI Voice docs) behind HA `async_stream_tts_audio` / `TTSAudioRequest`, with automatic fallback to unary `POST /v1/tts` if the stream fails before audio. **AI Task evaluate** (#65): when Home Assistant exposes `AITaskEntityFeature.EVALUATE` / `ai_task.evaluate`, the AI Task subentry entity answers noul/choice/score questions via the existing structured-output (`json_schema`) path; on HA 2026.7/2026.10 the feature is absent and setup is unchanged. **Conversation subentries** (#62): parent config entry holds the xAI API key + TTS/STT/budget, with addable/reconfigurable Conversation and AI Task subentries (core OpenAI/Anthropic/Google style). Config flow aborts on a duplicate API key; legacy same-key parents are not merged. Minor-4 migration splits flat v1 options into parent + conversation subentry without losing Assist options or conversation entity ids (unique_id moves to the subentry; recovers if a prior run created the subentry but stopped before reminting the entity). Existing device identifiers move to the conversation subentry (area/labels preserved); TTS/STT/sensors keep `entry_id` unique_ids on a new parent device (area/name/labels on the old shared device stay with Assist only). **Downgrade note:** rolling back after this migration creates a new conversation entity keyed by `entry_id` with default Assist options. Services optionally take `conversation_entity` / `conversation_subentry_id`, else the lowest `subentry_id`. Streaming, in-loop Live Search, attachments, `prompt_cache_key`, and search filters remain per conversation subentry. Recommend `grok-imagine-image-2.0` after the [Nov 2 2026 `grok-imagine-image-quality` retirement](https://docs.x.ai/developers/migration/imagine-image-quality-nov-2) (slug still accepted; redirects to 2.0 at `quality: low`). Send `prompt_cache_key` keyed to the HA `conversation_id` on Chat Completions and Responses requests; expose **Cached prompt tokens** on usage sensors. Optional Live Search filters: web `allowed_domains` / `excluded_domains`, X `allowed_x_handles` / `excluded_x_handles` + `from_date` / `to_date`. Optional STT options: `keyterms`, keep filler words, VAD threshold (xAI defaults when unset). Assist conversation streaming: `_attr_supports_streaming` + Chat Completions `stream=True` deltas via `chat_log.async_add_delta_content_stream` (including tool-call loops); AI Task and non-streaming entities keep the classic completion path. Live Search **in-loop** strategy: `web_search` / `x_search` as Responses server tools beside HA function tools (model chooses); final in-loop text is painted through the Assist delta stream; iteration-cap soft-stops with the best answer so far; id-less Responses replay keeps server-side search/reasoning items. **Pre-search** remains the default for backward compatibility. PDF/document attachments on AI Task (and conversation when HA supplies attachments): upload via Files API → Responses `input_file` + `file_id` with size/type limits; uploaded file ids are deleted after the turn (`expires_after` backstop). Image attachments now enforce a 25 MB cap, reject empty files, and require image MIME after encode (behavior change vs earlier unlimited image reads). Images otherwise keep the Chat Completions `image_url` path.

**1.11.2** — Advertise `ConversationEntityFeature.CONTROL` when a registered Home Assistant LLM API is selected (tools/pipeline modes) via `llm.async_get_apis` discovery (#49). Fixes Assist "This assistant cannot control your home" / `supported_features=0` caused by calling `llm.async_get_api` without `llm_context` (and without awaiting) under a broad `except`. Tool calling path unchanged.

**1.11.1** — Test coverage for in-allowlist symlink reference paths: assert `_stat_and_read_path` (and the allowlist check) receive the resolved target path, not `Path(ref)` (#47). No behavior change.

**1.11.0** — Image generation reference attachments (#45): `ai_task.generate_image` enabled; optional `reference_images` on `grok_conversation.generate_image` and HA media attachments on `ai_task.generate_image` call xAI `POST /v1/images/edits` (JSON `image`/`images` with data URI or public URL — not OpenAI multipart). Edit-capable models: `grok-imagine-image-2.0` (and retired `grok-imagine-image-quality` slug) (default `grok-imagine-image` rejects refs — set the AI Task image model or service `model`). Validates JPEG/PNG/WebP via magic bytes; 10 MB/image and 20 MB aggregate (stat before read); camera/image refs require `POLICY_READ`; paths use allowlist via executor. Text-only generation unchanged when no reference is given.

**1.10.4** — Send `reasoning_effort` / `reasoning.effort` only for documented families (`grok-4.3` / `4.5` / `4.6` / `4.7`, `grok-build-latest`, `*multi-agent*`) via an explicit allow-list (#42). `*-non-reasoning*`, `grok-4.20*-reasoning`, and unknown ids omit the parameter (conservative). Unset / recommended effort is provider default (not sent) on both the main chat and live-search passes — only an explicit Low/Medium/High is sent. Entries that already store Low/Medium/High (including the old UI default Low) now have it sent to the allow-listed models (4.3/4.5/4.6/4.7, multi-agent); set Provider default (not sent) to omit. A stored value on `grok-4.20*-reasoning` is no longer sent.

**1.10.3** — Lower openai floor to `>=2.21.0,<4` so the requirement resolves under HA 2026.7.0 (`openai==2.21.0`); 2026.8+ still resolve to their core pins (2.45.0 / 3.10.0).

**1.10.2** — Do not send `reasoning_effort` / `reasoning.effort` to `-non-reasoning` model ids (fixes silent fallback after xAI 400). Options UI adds Provider default (not sent) (`none`) for reasoning effort (omits the param; does not disable reasoning).

**1.10.1** — Require `openai>=2.45.0,<4` (HA core 2.x / 3.x); ToolResult-compatible tool seeds with dict fallback for HA before 2026.10.

**1.10.0** — `generate_image` uses documented xAI params (`aspect_ratio` / `resolution` / `quality` / `n` / `response_format`); deprecated `size` / `style` / `quality: standard|hd` still accepted with warnings; `quality` is sent only for `grok-imagine-image-2.0`. Vision default `grok-4.3` with options picker + shared resolution (image-capable chat model wins; vision option is fallback). Replace retired fast/fallback defaults (`grok-4-1-fast-non-reasoning`, `grok-3-mini-fast`) with `grok-4.3` after the [May 15 2026 retirement](https://docs.x.ai/developers/migration/may-15-retirement) (no cheaper/faster documented non-reasoning tool-calling model remains). Options picker rejects retired ids; runtime remap + warning. Minor-3 migration rewrites stored vision/fast/fallback/chat ids on entry options and conversation/ai_task_data subentries.

**1.9.0** — AI Task platform (`generate_data` + structured output + image attachments). Shared LLM entity base. Config subentry + migration (minor 2). `generate_image` deferred to a follow-up.

**1.8.0** — Pipeline live-search deny-list (#30); satellite TTS prewarm before continue (#31); persona on search pass + no spoken citations (#32). Thanks @CodyJon.

**1.7.7** — Declare `voluptuous-openapi` so setup works on HA 2026.9 (#28).

**1.7.6** — Search pass always gets location/time/presence (#27); "near me" heuristics.

**1.7.5** — Live Search works with Assist tools (#26 two-pass: search brief → tool loop).

**1.7.4** — Always-visible model pickers (chat / fast / fallback) loaded live from xAI `/v1/models` (non-chat models filtered).

**1.7.3** — Merge all anyOf object-branch properties for timer tools (#25, thanks @CodyJon).

**1.7.2** — Sanitize HA tool JSON schemas for xAI (fix HassStartTimer anyOf/oneOf 400).

**1.7.1** — Fix STT crash (`SAMPLERATE_22050` → valid HA rates); rename engines to **xAI TTS** / **xAI STT**.

**1.7.0** — xAI Voice **TTS** + **STT** engines for Assist (shared API key, voice catalog, languages, Voice API probe).

**1.6.2** — Issue sweep: real tool results, openai pin, Assist API UX.

**1.6.1** — Tool calls on HA 2026.8+.

**1.6.0** — Live search, modes, sensors, services.

## License / trademarks

MIT. Unofficial. xAI / Grok are trademarks of xAI Corp. API use subject to [xAI terms](https://x.ai/legal/).
