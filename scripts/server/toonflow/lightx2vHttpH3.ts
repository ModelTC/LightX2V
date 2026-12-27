// Import this file as a Toonflow custom media provider. The types come from the host.
type Host = ProviderContext<{ imageBaseUrl: string; videoBaseUrl: string }>;
type Kind = "image" | "video";

function baseUrl(host: Host, kind: Kind): string {
  const value = kind === "image" ? host.config.imageBaseUrl : host.config.videoBaseUrl;
  if (!value?.trim()) throw new Error("Set the " + kind + " service base URL in the media provider settings.");
  const url = new URL(value.trim());
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error("Enter an HTTP(S) base URL reachable from the Toonflow backend, without credentials, a query string, or a fragment.");
  }
  return url.href.replace(/\/+$/, "").replace(/\/v1$/, "");
}

async function checked(host: Host, url: string, init?: RequestInit): Promise<Response> {
  const response = await host.tool.fetch(url, { ...init, signal: host.signal });
  if (!response.ok) {
    const detail = host.tool.errorMessage(await response.text());
    throw new Error("HTTP " + response.status + (detail ? " " + detail : ""));
  }
  return response;
}

async function referenceImage(host: Host, input: MediaInput): Promise<string> {
  if (input.type === "base64") return input.data.replace(/^data:[^,]*;base64,/i, "");
  if (input.type === "binary") return Buffer.from(input.data).toString("base64");
  const response = await checked(host, input.url);
  return Buffer.from(await response.arrayBuffer()).toString("base64");
}

function shape(kind: Kind, ratio: string): number[] {
  if (ratio === "9:16") return [1024, 576];
  if (ratio === "16:9") return [576, 1024];
  if (ratio === "1:1") return kind === "image" ? [1024, 1024] : [576, 576];
  throw new Error("Choose an aspect ratio of 9:16, 16:9, or 1:1.");
}

function h3Prompt(prompt: string, imageCount: number): string {
  if (!prompt?.trim()) throw new Error("Enter a prompt.");
  // The canvas can label text references in Chinese or English. H3 numbers only images.
  const textRefs = new Set<number>();
  const normalized = prompt.replace(/(^|\r?\n\r?\n)(?:Reference|\u53c2\u8003) (\d+)[:\uFF1A](\r?\n)/gi, (_header, prefix, number, newline) => {
    textRefs.add(Number(number));
    return prefix + "Reference " + number + ":" + newline;
  });
  return normalized.replace(/\{\{ref (\d+)\}\}/g, (tag, number) => {
    const ref = Number(number);
    if (textRefs.has(ref)) return "Reference " + ref;
    const picture = ref - Array.from(textRefs).filter(index => index < ref).length;
    if (picture < 1 || picture > imageCount) throw new Error("No image is connected for " + tag + ". Check the canvas connections.");
    return "<Picture " + picture + ">";
  });
}

// LightX2V's multi-task image schema requires "task". Its single-task schema forbids it.
async function imageSelector(host: Host, root: string, task: "t2i" | "i2i"): Promise<{ task?: string }> {
  const document = await (await checked(host, root + "/openapi.json")).json();
  const schema = document.paths?.["/v1/tasks/image/"]?.post?.requestBody?.content?.["application/json"]?.schema;
  const mapping = schema?.discriminator?.mapping;
  if (mapping && Object.hasOwn(mapping, task)) return { task };
  const ref = schema?.$ref?.split("/").pop();
  const fields = ref && document.components?.schemas?.[ref]?.properties;
  if (fields) {
    if (fields.task) return { task };
    if ((fields.image_path ? "i2i" : "t2i") === task) return {};
  }
  throw new Error("The image service does not advertise " + task + " in its OpenAPI schema. Check the startup task and the service's /docs page.");
}

async function finish(host: Host, kind: Kind, root: string, taskId: string): Promise<MediaAsset[]> {
  const endpoint = root + "/v1/tasks/" + encodeURIComponent(taskId);
  for (;;) {
    host.signal?.throwIfAborted();
    const state = await (await checked(host, endpoint + "/status")).json();
    if (state.status === "completed") break;
    if (state.status === "failed" || state.status === "cancelled") {
      throw Object.assign(new Error(host.tool.errorMessage(state.error) || ("LightX2V marked the task as " + state.status + ".")), { code: "MEDIA_TASK_FAILED" });
    }
    if (state.status !== "processing" && state.status !== "pending") throw new Error("LightX2V returned an unrecognized task status.");
    await new Promise(resolve => setTimeout(resolve, 1500));
  }
  const result = await checked(host, endpoint + "/result");
  const data = new Uint8Array(await result.arrayBuffer());
  const expected = kind === "image"
    ? data[0] === 0x89 && data[1] === 0x50 && data[2] === 0x4e && data[3] === 0x47
    : String.fromCharCode(...data.subarray(4, 8)) === "ftyp";
  if (!expected) throw new Error("The LightX2V result does not match the requested media type.");
  return [{ type: "binary", mediaType: kind, mimeType: kind === "image" ? "image/png" : "video/mp4", data }];
}

async function submit(host: Host, kind: Kind, root: string, prompt: string, fields: Record<string, unknown>) {
  const text = h3Prompt(prompt, Array.isArray(fields.image_path) ? fields.image_path.length : 0);
  const unique = Date.now().toString(36) + "-" + Math.random().toString(36).slice(2);
  const filename = "toonflow-" + unique + (kind === "image" ? ".png" : ".mp4");
  const response = await checked(host, root + "/v1/tasks/" + kind + "/", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...fields, prompt: text, save_result_path: filename }),
  });
  const { task_id: taskId } = await response.json();
  if (typeof taskId !== "string" || !taskId) throw new Error("LightX2V did not return a task ID.");
  await host.saveTaskData?.({ kind, taskId, service: host.tool.hash(root).toString() });
  return finish(host, kind, root, taskId);
}

export default {
  id: "lightx2vHttpH3",
  label: "LightX2V H3 · Native HTTP",
  version: "2.0.1",
  readme: "Connect to running LightX2V FastAPI services that accept unauthenticated requests. Enter the image and Ref2AV video base URLs as seen from the Toonflow backend. H3 Image generates one PNG per request from a prompt and optional reference images. The adapter reads /openapi.json to detect the image service's single-task or multi-task mode. H3 Ref2AV uses 1 to 9 reference images in the supplied order and returns an MP4 with synchronized audio. At 24 fps, the adapter rounds the requested duration up to the next supported frame count and keeps the original playback speed. An 8-second request yields exactly 192 frames.",
  rules: [
    { type: "input", field: "imageBaseUrl", title: "H3 Image HTTP base URL", value: "", props: { placeholder: "http://127.0.0.1:18540" } },
    { type: "input", field: "videoBaseUrl", title: "H3 Ref2AV HTTP base URL", value: "", props: { placeholder: "http://127.0.0.1:18541" } },
  ],
  models: [
    { id: "h3HttpImage", label: "H3 Image · HTTP", type: "image", mode: ["text", "singleImage", "multiReference"], imageSizes: ["1K"], imageRatios: ["9:16", "16:9", "1:1"] },
    { id: "h3HttpRef2av", label: "H3 Ref2AV · HTTP", type: "video", mode: [["imageReference:9"]], audio: true,
      durationResolutionMap: [{ duration: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], resolution: ["576p"], ratio: ["9:16", "16:9", "1:1"] }] },
  ],
  async generateImage(this: Host, request: ImageRequest): Promise<MediaAsset[]> {
    const refs = request.images ?? [];
    if (request.model !== "h3HttpImage" || (request.size && request.size !== "1K") || (request.outputFormat && request.outputFormat !== "png")) throw new Error("Select H3 Image with 1K PNG output.");
    if ((request.n ?? 1) !== 1 || request.mask || refs.length > 16) throw new Error("H3 Image generates one image per request, accepts up to 16 reference images, and does not support masks.");
    const root = baseUrl(this, "image");
    const selector = await imageSelector(this, root, refs.length ? "i2i" : "t2i");
    const images = await Promise.all(refs.map(input => referenceImage(this, input)));
    return submit(this, "image", root, request.prompt, { ...selector, size: shape("image", request.ratio ?? "1:1"), ...(images.length ? { image_path: images } : {}) });
  },
  async generateVideo(this: Host, request: VideoRequest): Promise<MediaAsset[]> {
    const refs = request.images ?? [];
    if (request.model !== "h3HttpRef2av" || (request.resolution && request.resolution !== "576p")) throw new Error("Select H3 Ref2AV at 576p.");
    if (request.generateAudio === false) throw new Error("Enable audio for H3 Ref2AV. It generates video and audio together.");
    if (!refs.length || refs.length > 9 || request.firstFrame || request.lastFrame || request.videos?.length || request.audios?.length) throw new Error("Supply 1 to 9 reference images in order. First or last frames, video inputs, and audio inputs are unsupported.");
    const seconds = request.duration ?? 8;
    if (!Number.isInteger(seconds) || seconds < 2 || seconds > 15) throw new Error("Choose a whole number of seconds from 2 to 15.");
    const frames = 5 + 17 * Math.ceil((24 * seconds - 5) / 17);
    const root = baseUrl(this, "video");
    const images = await Promise.all(refs.map(input => referenceImage(this, input)));
    return submit(this, "video", root, request.prompt, { task: "ref2av", size: shape("video", request.ratio ?? "9:16"), num_frames: frames, image_path: images });
  },
  async resumeTask(this: Host, data: ProviderTaskData): Promise<MediaAsset[]> {
    if ((data.kind !== "image" && data.kind !== "video") || typeof data.taskId !== "string" || !data.taskId) throw new Error("The saved LightX2V task is missing its media type or task ID.");
    const root = baseUrl(this, data.kind);
    if (this.tool.hash(root).toString() !== data.service) throw new Error("Restore the service base URL used to submit this task before resuming it.");
    return finish(this, data.kind, root, data.taskId);
  },
};
