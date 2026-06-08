# Background Removal API — Usage Guide

A single HTTP endpoint that accepts an image and returns the same image with the background removed (transparent PNG).

> **Base URL:** `<BASE_URL>` — e.g. `https://bgremove.internal.example.com`
> Replace this in every example below with the actual deployment URL once it's live.

---

## Endpoints

| Method | Path           | Purpose                                         |
| ------ | -------------- | ----------------------------------------------- |
| `GET`  | `/health`      | Liveness probe. Returns `{"status":"ok",...}`.  |
| `POST` | `/remove-bg/`  | Background removal. Returns `image/png`.        |

---

## `POST /remove-bg/`

### Request

| Field            | Where        | Type   | Required | Default | Notes                                          |
| ---------------- | ------------ | ------ | -------- | ------- | ---------------------------------------------- |
| `file`           | form-data    | file   | yes      | —       | The input image. See **Input format** below.   |
| `threshold`      | query string | float  | no       | `0.5`   | Foreground probability cutoff. Range `0.0–1.0`.|
| `feather`        | query string | int    | no       | `3`     | Edge softening radius in px. Range `0–20`.     |

**Content-Type:** `multipart/form-data`
**Encoding:** the `file` part is the raw image bytes — do not base64-encode it.

### Input format

| Property        | Value                                                                 |
| --------------- | --------------------------------------------------------------------- |
| MIME types      | `image/jpeg`, `image/png`, `image/webp`, `image/bmp`                  |
| Color           | RGB (alpha channel ignored on input)                                  |
| Min size        | None enforced. Practical minimum ~256 × 256 for usable output.        |
| Recommended     | 512 × 512 to 2048 × 2048. Larger images are downscaled internally.    |
| Max upload size | **15 MiB** per request. Larger uploads return `413`.                  |
| Aspect ratio    | Any.                                                                  |

> The server resizes the image internally to its inference resolution (1024 × 1024 by default) and then resamples the resulting alpha back to the **original** dimensions, so the returned PNG matches your input width and height exactly.

### Response

| Status | Body                              | Headers                              |
| ------ | --------------------------------- | ------------------------------------ |
| `200`  | PNG bytes (RGBA, 8-bit per chan)  | `Content-Type: image/png`            |
| `400`  | `{"detail":"..."}`                | Bad / empty / undecodable image      |
| `413`  | `{"detail":"..."}`                | Upload exceeds 15 MiB                |
| `500`  | `{"detail":"inference failed"}`   | Server-side processing error         |
| `503`  | `{"detail":"model not initialized"}` | Server still warming up at startup |

The returned PNG has a transparent background; the foreground (person + clothing) keeps its original colors.

---

## Examples

### cURL

```bash
curl -X POST "<BASE_URL>/remove-bg/?threshold=0.5&feather=3" \
     -F "file=@./photo.jpg" \
     --output cutout.png
```

### JavaScript / Node (axios)

```javascript
import fs from "node:fs";
import FormData from "form-data";
import axios from "axios";

const form = new FormData();
form.append("file", fs.createReadStream("./photo.jpg"));

const res = await axios.post(
  "<BASE_URL>/remove-bg/?threshold=0.5&feather=3",
  form,
  { headers: form.getHeaders(), responseType: "arraybuffer" },
);

fs.writeFileSync("cutout.png", res.data);
```

### Browser (fetch)

```javascript
const fd = new FormData();
fd.append("file", fileInput.files[0]);  // <input type="file">

const res = await fetch("<BASE_URL>/remove-bg/?threshold=0.5", { method: "POST", body: fd });
if (!res.ok) throw new Error(`bg-remove failed: ${res.status}`);
const blob = await res.blob();           // image/png
const url = URL.createObjectURL(blob);   // <img src={url}/>
```

### Python (requests)

```python
import requests

with open("photo.jpg", "rb") as f:
    r = requests.post(
        "<BASE_URL>/remove-bg/",
        files={"file": ("photo.jpg", f, "image/jpeg")},
        params={"threshold": 0.5, "feather": 3},
        timeout=30,
    )
r.raise_for_status()
with open("cutout.png", "wb") as out:
    out.write(r.content)
```

### PHP (Guzzle)

```php
$client = new GuzzleHttp\Client();
$res = $client->post('<BASE_URL>/remove-bg/', [
    'query'     => ['threshold' => 0.5, 'feather' => 3],
    'multipart' => [['name' => 'file', 'contents' => fopen('photo.jpg', 'r')]],
]);
file_put_contents('cutout.png', $res->getBody());
```

---

## Tuning the cut-out

| Want…                                  | Try                                    |
| -------------------------------------- | -------------------------------------- |
| Crisper, harder edges (e.g. flat lay)  | `threshold=0.6`, `feather=0`           |
| Default look                            | `threshold=0.5`, `feather=3`           |
| Softer hair / fur edges                 | `threshold=0.4`, `feather=8`           |

If the output looks too aggressive (cuts into the subject), **lower** `threshold`. If background bleeds in, **raise** it.

---

## Operational notes

* **Latency:** ~150–600 ms on GPU per image at 1024 × 1024 inference; ~3–8 s on CPU.
* **Concurrency:** the server is async; multiple requests run on a worker-thread pool. Plan for the GPU as the bottleneck — 2–4 simultaneous in-flight requests per GPU is a reasonable rule of thumb.
* **Idempotent / stateless:** safe to retry. No request data is stored server-side.
* **Authentication:** none built in. Front the service with your usual API gateway / auth proxy (mTLS, signed JWT, etc.) before exposing it externally.
* **CORS:** not enabled by default. If a browser will call the API directly cross-origin, ask infra to enable CORS for the relevant origins.

---

## Health check

```bash
curl <BASE_URL>/health
# → {"status":"ok","model_loaded":true}
```

Use this as your readiness probe. `model_loaded` is `false` only during the few seconds between process start and weight-loading completion; route traffic away during that window.
