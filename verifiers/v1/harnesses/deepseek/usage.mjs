// DSH accepts missing cache counts but rejects nulls from some Messages gateways.
const fetch = globalThis.fetch;
const base = new URL(process.env.DEEPSEEK_BASE_URL);
base.pathname = base.pathname.replace(/(?:\/v1)?\/?$/, "/v1/messages");

function normalize(line) {
  if (!line.startsWith("data:") || !line.includes("null")) return line;
  let data;
  try {
    data = JSON.parse(line.slice(5));
  } catch {
    // Preserve SSE sentinels and non-JSON data for the upstream parser.
    return line;
  }
  let changed = false;
  for (const usage of [data?.usage, data?.message?.usage]) {
    if (!usage) continue;
    for (const key of ["cache_read_input_tokens", "cache_creation_input_tokens"]) {
      if (usage[key] === null) {
        delete usage[key];
        changed = true;
      }
    }
  }
  return changed ? `data: ${JSON.stringify(data)}` : line;
}

async function errorDetail(response) {
  if (!response.body) return "";
  const reader = response.clone().body.getReader();
  const decoder = new TextDecoder();
  let detail = "";
  try {
    while (detail.length < 1000) {
      const { value, done } = await reader.read();
      if (done) return detail + decoder.decode();
      // A 4 KiB chunk already covers 1,000 UTF-16 units, even across a BOM.
      detail += decoder.decode(value.subarray(0, 4096), { stream: true });
    }
    return detail.slice(0, 1000);
  } finally {
    // Cancelling a tee can wait for the caller to consume the original response.
    reader.cancel().catch(() => {});
  }
}

globalThis.fetch = async (input, init) => {
  const href = input instanceof Request ? input.url : new URL(input).href;
  if (href !== base.href) return fetch(input, init);

  if (typeof init?.body === "string") {
    const body = JSON.parse(init.body);
    // DSH enables thinking without a budget; Messages gateways require either
    // a budget or adaptive thinking. Eval sampling overrides apply downstream.
    if (body.thinking?.type === "enabled" && body.thinking.budget_tokens === undefined) {
      body.thinking = {type: "adaptive"};
      init = {...init, body: JSON.stringify(body)};
    }
  }
  const response = await fetch(input, init);
  if (!response.ok) {
    const detail = await errorDetail(response);
    console.error(`DeepSeek Messages HTTP ${response.status}: ${detail}`);
  }
  if (!response.body || !response.headers.get("content-type")?.includes("text/event-stream")) {
    return response;
  }

  let pending = "";
  const body = response.body
    .pipeThrough(new TextDecoderStream())
    .pipeThrough(new TransformStream({
      transform(chunk, controller) {
        // Only the new chunk can contain a newline. A long event can span many reads.
        let start = 0;
        let end;
        while ((end = chunk.indexOf("\n", start)) !== -1) {
          const line = pending + chunk.slice(start, end);
          controller.enqueue(`${normalize(line)}\n`);
          pending = "";
          start = end + 1;
        }
        pending += chunk.slice(start);
      },
      flush(controller) {
        if (pending) controller.enqueue(normalize(pending));
      },
    }))
    .pipeThrough(new TextEncoderStream());
  const headers = new Headers(response.headers);
  headers.delete("content-length");
  return new Response(body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
};
