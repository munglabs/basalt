# Image sources

A request names an image as a `data:` URL, `http(s)` URL, `file:` URL or path. What the server reads depends on whether the request is
from this machine. A [document](documents.md) named by URL or path follows the same rules.

| Source | From this machine | From anywhere else |
|---|---|---|
| `data:` URL | yes | yes |
| `http(s)` URL | yes, any host | only a host named with `--image-url-host` |
| path or `file:` URL | yes, any file the server's user can read | only under a directory named with `--image-dir` |

Limits for every source: 32 MiB and 64 megapixels per image, 60 s per read, regular files only, 1 GiB of files per request.
Videos follow the same rules, with 1 GiB per video and per request.

**Earlier pictures and videos:** one from the last user message on, which the model has not replied after, is refused when it cannot be
read. An earlier one that does not read (a file gone, a link expired, bytes the encoder refuses) becomes `[image omitted: it could not
be read]` or `[video omitted: it could not be read]` in the prompt, with a warning in the log, so the conversation goes on. A source the
policy below refuses is refused in any turn.

`--max-image-pixels N` (or `"max-image-pixels": N` in the config's `server` block) caps the **final image canvas**
for `qwen4exp` and `mistral5` models with vision enabled, on both dynamic and sidecar encoders. Other architectures are rejected.
N must be at least 65,536 (the Qwen4 model's 64-cell minimum); the effective budget is rounded down to whole cells (32×32-pixel
cells for `qwen4exp`, 28×28-pixel cells for `mistral5`). The model's normal resize approximately preserves aspect ratio; its existing minimum can still enlarge small
images, but the option never increases the model's existing maximum. The default leaves the model's geometry unchanged.
The independent 64 Mi-pixel source safety limit still applies before decoding. Video frames use their own budget.
For native direct calls the corresponding engine or sidecar argument is `--image-canvas-max-pixels N`.

`--max-image-edge N` (or `"max-image-edge": N` in the config's `server` block) caps **each side** of the final image
canvas for `qwen4exp` and `mistral5` models with vision enabled, on both dynamic and sidecar encoders; other architectures are
rejected. N must be at least 256; each side is rounded down to whole cells (32×32-pixel cells for `qwen4exp`, 28×28-pixel
cells for `mistral5`; a 1024 edge cap is 1,008 pixels for `mistral5`) and the resize approximately preserves aspect ratio;
extreme aspect ratios and tight combined budgets can require more distortion to meet the minimum grid. With
`--max-image-pixels` the two bounds
compose: the canvas stays inside both. The default leaves the model's
geometry unchanged, and the independent 64 Mi-pixel source safety limit still applies before decoding. Video frames
use their own budget. For native direct calls the corresponding engine or sidecar argument is
`--image-canvas-max-edge N`.

**This machine** means a loopback peer with no forwarding header, no non-local `Host`, and no `Origin` or `Sec-Fetch-Site` other than
`none` (any web page counts as remote, including the server's own page). `--image-remote-only` makes every request remote.

- `--image-url-host HOST[:PORT]`: exactly that host. A name must resolve only to public addresses. An IP address is taken as written, so
  `192.168.1.20:8000` works for a machine on the network.
- `--image-dir DIR`: the resolved path must stay under `DIR`, after symlinks and `..`.

**Forwarders:** anything on this machine that passes on other people's requests (nginx by default, `ssh -L`, `socat`, LiteLLM and similar)
makes them look local. Set `--image-remote-only` there. Caddy, Apache, Traefik and `tailscale serve` add forwarding headers.

**Shared machines:** local requests read files as the server's user. Set `--api-key` there.

**Containers:** a published port's clients look remote. Use `data:` URLs, or the two flags.
