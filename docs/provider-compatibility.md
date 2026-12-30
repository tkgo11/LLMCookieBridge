# Provider compatibility audit

Observed on 2026-12-30 from one cloud network. Initial base `2a9db6b`; this repair is based on `f19eb34`. HTTP results are point-in-time observations. Only an actual non-empty expected completion is a live pass. No raw live response bodies or credentials are stored in this repository.

## Results

Scira's new server event shape and the stale parser were reproduced and repaired; real text returned afterward. Pi answered both the initial and post-repair live probes. The documented API modes for Arena, Z.ai, Felo and iAsk were implemented against their published contracts and tested with mocks only, **not** authenticated live requests; they can incur charges. Existing legacy adapters have not been certified by this work. No temporary accounts, false ages, CAPTCHA solving, or paid API calls were made.

## All 61 registry entries

| Provider | Initial root HTTP | Current evidence | Detail |
|---|---:|---|---|
| `abacus` | 301 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `ai360` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `aistudio` | 302 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `andi` | 200 | Legacy route unavailable | 404 Not Found; official Andi API is search retrieval, not equivalent to consumer chat. |
| `baichuan` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `blackbox` | 404 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `bolt` | 200 | Login required | 401 Login Required. |
| `characterai` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `chatglm` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `chatgpt` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `claude` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `cody` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `cohere` | 404 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `copilot` | 301 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `coze` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `deepai` | 200 | Access denied | 403 CloudFront error page. |
| `deepseek` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `devv` | 503 | Network unavailable | 503 upstream connection timeout. |
| `doubao` | 302 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `duckai` | 200 | Blocked by protocol / policy | Legacy status response lacks required token; no challenge solving or consumer automation workaround. |
| `felo` | 308 | Official API option / mocked only | Legacy chat endpoint returned 404. Explicit official key enables documented query API. |
| `gemini` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `genspark` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `githubmodels` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `grok` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `groq` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `hailuo` | 301 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `huggingface` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `iask` | 200 | Official API option / mocked only | Legacy endpoint returned 406. Explicit official key enables documented query API. |
| `kagi` | 302 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `kimi` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `komo` | 200 | Legacy route unavailable | 404 Not Found; reviewed public materials do not establish a general-chat API for this adapter. |
| `lmarena` | 301 | Official API / mocked only | Legacy domain redirected to arena.ai; consumer automation restricted. Official API key now required. |
| `lovable` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `lumo` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `merlin` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `meta` | 403 | Not attempted | Existing anonymous flow can submit arbitrary age and accept terms; no account/session consent. |
| `mistral` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `monica` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `notebooklm` | 301 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `openrouter` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `perplexity` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `phind` | 403 | Origin/DNS unavailable | 530 Cloudflare Origin DNS error. |
| `pi` | 403 | Live passed | Both initial and post-repair anonymous streams returned the exact test text. |
| `poe` | 307 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `popai` | 301 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `qwen` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `scira` | 200 | Live passed after repair | Current SSE text-delta parser returned the exact test text after the fix. |
| `sensechat` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `sider` | 403 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `skywork` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `sparkdesk` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `together` | 307 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `tongyi` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `v0` | 307 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `venice` | 403 | Access denied | 403 Site Unavailable. |
| `websim` | 301 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `wrtn` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `you` | 200 | Login required | 401 Unauthorized. |
| `yuanbao` | 200 | Authentication needed / live unverified | No authorized credentials available; root status alone is not chat evidence. |
| `zai` | 200 | Official API option / mocked only | Legacy guest and chat creation returned 404, final call 403; no fake session. Explicit official key enables documented chat API. |

## Sources and scope

- [Arena consumer terms](https://help.arena.ai/articles/5629909088-terms-of-use) restrict programmatic consumer use; [official API](https://platform.arena.ai/docs/api) is a separate, potentially billed surface.
- [Z.ai API](https://docs.z.ai/api-reference/introduction), [Felo Search API](https://openapi.felo.ai/docs/api-reference/chat), [iAsk API](https://docs.iask.ai/guide/iaskai-api) provide documented contracts.
- [Andi public API](https://docs.andiai.com/) exposes search rather than a chat-completion contract.
- [Duck.ai terms](https://duckduckgo.com/duckai/privacy-terms) restrict automated querying and circumventing safeguards; the changed bootstrap is not a reason to defeat protections.
- [AI SDK UI-message SSE](https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol) explains the Scira wire format.
- [Cloudflare access challenge](https://developers.cloudflare.com/cloudflare-challenges/challenge-types/challenge-pages/detect-response/) explains the explicit challenge header.

A homepage challenge or redirect does not establish that a provider's API fails: Pi's homepage returned a challenge, while its chat path responded. Remaining providers require individually authorized, permitted test environments. No live credentials were available for this audit.
