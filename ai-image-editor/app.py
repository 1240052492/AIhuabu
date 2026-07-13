#!/usr/bin/env python3
"""
AI 图片编辑 - Public 版
======================
支持多家图像生成模型，API key 由前端 localStorage 通过 HTTP header 传入。

模型路由：
  gpt-image-2 / gpt-image-1     → CometAPI OpenAI 兼容 (/v1/images/edits|generations)
  gemini-3-pro-image            → CometAPI Gemini 原生 (v1beta generateContent)
  doubao-seedream-4-0-250828 等 → 火山方舟 (ark.cn-beijing.volces.com，国内可用)

依赖:
    pip install flask requests
用法:
    python app.py
    浏览器自动打开 http://localhost:5002
"""

import os
import json
import base64
import re
import io
import time
from urllib.parse import urlparse
import requests

from flask import Flask, render_template, request, jsonify, Response

# PIL 可选：有则用（标准化为 PNG），无则透传 base64 + 上游 mime
try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20MB

# === 端点常量（不含 key，key 由请求 header 传入） ===
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
COMETAPI_BASE = "https://api.cometapi.com"
CHAT_ENDPOINT = f"{COMETAPI_BASE}/v1/chat/completions"
GEMINI_IMAGE_ENDPOINT = f"{COMETAPI_BASE}/v1beta/models/gemini-3-pro-image:generateContent"
OPENAI_GENERATIONS_ENDPOINT = f"{COMETAPI_BASE}/v1/images/generations"
OPENAI_EDITS_ENDPOINT = f"{COMETAPI_BASE}/v1/images/edits"

VOLC_BASE = "https://ark.cn-beijing.volces.com/api/v3"
VOLC_IMAGE_ENDPOINT = f"{VOLC_BASE}/images/generations"
VOLC_CHAT_ENDPOINT = f"{VOLC_BASE}/chat/completions"  # 用于 key 测试

# 提示词优化默认走 CometAPI 的 deepseek-v4-pro
# WHY: 火山引擎也有 doubao-seedream-4-0 内置 optimize_prompt_options，
# 但用户可能只配了火山 key 没配 CometAPI；那时跳过我们的优化步，让 Seedream 自己优化。
PROMPT_MODEL = "deepseek-v4-pro"
PROMPT_TIMEOUT = 60
IMAGE_TIMEOUT = 600

# 本地自用版只暴露 OpenAI-compatible 异步图像通道。
IMAGE_MODELS = {
    "gpt-image-2": {"provider": "openai", "label": "GPT Image 2 (OpenAI Async)"},
}


def sse(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


# ===== Key 读取 helper =====
def get_openai_key():
    """从请求 header 读 OpenAI-compatible API key；缺失返回 None。"""
    return (request.headers.get('X-Openai-Key') or '').strip() or None


def get_openai_base_url():
    """从请求 header 读 OpenAI-compatible base_url；缺失时使用官方默认 v1。"""
    return (request.headers.get('X-Openai-Base-Url') or DEFAULT_OPENAI_BASE_URL).strip()


def get_cometapi_key():
    """从请求 header 读 CometAPI key；缺失返回 None。"""
    return (request.headers.get('X-Cometapi-Key') or '').strip() or None


def get_volc_key():
    """从请求 header 读火山引擎 key；缺失返回 None。"""
    return (request.headers.get('X-Volc-Key') or '').strip() or None


# ===== Prompt 优化 =====
def optimize_prompt(prompt, num_references=0, has_selection=False,
                    has_main_image=False, cometapi_key=None):
    """用 deepseek-v4-pro (CometAPI) 优化并翻译为英文 prompt。
    cometapi_key 缺失时抛 RuntimeError，调用方决定是否降级。"""
    if not cometapi_key:
        raise RuntimeError("未配置 CometAPI key，跳过 prompt 优化")

    hint = ""
    if has_main_image:
        hint += (
            "\nCRITICAL: This is an IMAGE-TO-IMAGE modification task. "
            "The user has provided an input image and wants it MODIFIED "
            "according to their instructions. Your optimized prompt MUST "
            "clearly state what specific changes to apply to the input image. "
            "Use imperative phrasing like 'Modify the input image: <changes>'. "
            "Preserve ALL elements the user did not ask to change.\n"
        )
    if num_references > 0:
        hint += (f"\nNote: {num_references} reference image(s) will be provided. "
                 f"When the user mentions 参考图1/参考图2/reference image N, "
                 f"they mean the N-th reference image.\n")
    if has_selection:
        hint += ("\nNote: A region is marked for modification. The user wants only "
                 "the content INSIDE that region to be modified; keep everything "
                 "outside unchanged.\n")
        if num_references > 0:
            hint += ("\nCRITICAL: A reference image has been pasted into the marked "
                     "region. Blend its edges with surrounding background; keep its "
                     "content visible. Do NOT replace or redraw it.\n")

    body = {
        "model": PROMPT_MODEL,
        "messages": [{
            "role": "user",
            "content": (
                "Optimize the following prompt for image generation. "
                "Translate to English if not already."
                + hint +
                "\nOutput must be only the optimized prompt.\n\n"
                f"Prompt: {prompt}"
            ),
        }],
        "max_tokens": 65536,
        "temperature": 0.4,
    }
    headers = {
        "Authorization": f"Bearer {cometapi_key}",
        "Content-Type": "application/json",
    }
    r = requests.post(CHAT_ENDPOINT, headers=headers, json=body, timeout=PROMPT_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"prompt 优化 HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    return data["choices"][0]["message"]["content"].strip()


# 分辨率对应表（仅用于校验）
RESOLUTION_DIMS = {"1k": ("1024", "1024"), "2k": ("2048", "2048"), "4k": ("4096", "4096")}


# ===== Gemini 路径 (CometAPI) =====
def generate_image_gemini(prompt, image_b64=None, mime_type="image/jpeg",
                          references=None, resolution="1k", cometapi_key=None):
    """调 gemini-3-pro-image 生成图片（fallback 路径）。"""
    res_hint = {
        "1k": "high detail",
        "2k": "very high detail, 2K resolution",
        "4k": "ultra high detail, 4K resolution",
    }.get(resolution, "high detail")
    prompt_with_res = f"{prompt} ({res_hint})"

    parts = []
    if references:
        for i, ref in enumerate(references, 1):
            parts.append({"text": f"Reference image {i}:"})
            parts.append({"inline_data": {"mime_type": ref["mime"], "data": ref["b64"]}})
    parts.append({"text": prompt_with_res})
    if image_b64 is not None:
        parts.append({"inline_data": {"mime_type": mime_type, "data": image_b64}})

    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    headers = {
        "Authorization": cometapi_key,    # v1beta 无 Bearer 前缀
        "Content-Type": "application/json",
    }
    r = requests.post(GEMINI_IMAGE_ENDPOINT, headers=headers, json=body, timeout=IMAGE_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"图像生成 HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    if not parts:
        raise RuntimeError(f"响应无 candidates/parts: {json.dumps(data, ensure_ascii=False)[:300]}")

    for part in parts:
        if part.get("inlineData", {}).get("data"):
            mime = part["inlineData"].get("mimeType", "image/png")
            return {"type": "base64", "mime": mime, "data": part["inlineData"]["data"]}
        if "text" in part:
            m = re.search(r'data:image/([a-zA-Z]+);base64,([A-Za-z0-9+/=]+)', part["text"])
            if m:
                return {"type": "base64", "mime": f"image/{m.group(1)}", "data": m.group(2)}
            u = re.search(r'!\[.*?\]\((https?://[^\)]+)\)', part["text"])
            if u:
                return {"type": "url", "data": u.group(1)}

    raise RuntimeError(f"响应未含图片数据或 URL: {json.dumps(data, ensure_ascii=False)[:300]}")


# ===== OpenAI-compatible 异步路径 =====
OPENAI_SIZE_MAP = {"1k": "1024x1024", "2k": "1536x1024", "4k": "1536x1024"}
ASYNC_DONE_STATUS = {"completed", "succeeded", "success", "done", "finished"}
ASYNC_FAILED_STATUS = {"failed", "error", "cancelled", "canceled", "timeout"}


def build_async_openai_url(base_url, path):
    """拼接 OpenAI-compatible base_url 和异步接口路径。"""
    clean_base = normalize_openai_base_url(base_url)
    clean_path = (path or "").strip().lstrip("/")
    return f"{clean_base}/{clean_path}"


def normalize_openai_base_url(base_url):
    """OpenAI-compatible 网关通常以 /v1 作为 API base，用户只填域名时自动补齐。"""
    clean_base = (base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
    parsed = urlparse(clean_base)
    if parsed.scheme and parsed.netloc and parsed.path in ("", "/"):
        return f"{clean_base}/v1"
    return clean_base


def format_openai_http_error(prefix, response):
    if response.status_code == 524:
        return (
            f"{prefix} HTTP 524: 网关 Cloudflare 超时。请求已到达 "
            f"{urlparse(response.url).netloc or '上游网关'}，但上游在超时时间内没有返回图像结果。"
            "通常原因是网关不支持图片异步，或同步图片生成耗时超过 Cloudflare 限制。"
        )
    text = response.text[:400]
    return f"{prefix} HTTP {response.status_code}: {text}"


def extract_task_id(data):
    """兼容常见异步网关的任务 id 字段。"""
    if not isinstance(data, dict):
        return None
    for key in ("task_id", "taskId", "id", "job_id", "jobId"):
        if data.get(key):
            return str(data[key])
    for parent_key in ("data", "task", "result"):
        nested = data.get(parent_key)
        if isinstance(nested, dict):
            task_id = extract_task_id(nested)
            if task_id:
                return task_id
    return None


def _first_image_item(data):
    if isinstance(data, list):
        return data[0] if data else None
    if not isinstance(data, dict):
        return None
    if data.get("b64_json") or data.get("url"):
        return data
    for key in ("data", "images"):
        items = data.get(key)
        if isinstance(items, list) and items:
            return items[0]
        if isinstance(items, dict):
            found = _first_image_item(items)
            if found:
                return found
    for key in ("output", "result", "response"):
        found = _first_image_item(data.get(key))
        if found:
            return found
    return None


def extract_async_image_result(data):
    """从异步任务响应中提取图片，返回 base64 或 url 结果。"""
    item = _first_image_item(data)
    if not item:
        raise RuntimeError(f"异步任务响应未包含图片数据: {json.dumps(data, ensure_ascii=False)[:300]}")
    if item.get("b64_json"):
        return {"type": "base64", "mime": "image/png", "data": item["b64_json"]}
    if item.get("url"):
        return {"type": "url", "data": item["url"]}
    raise RuntimeError(f"图片结果未包含 b64_json 或 url: {json.dumps(item, ensure_ascii=False)[:300]}")


def _async_status(data):
    if not isinstance(data, dict):
        return ""
    for key in ("status", "state"):
        if data.get(key):
            return str(data[key]).lower()
    for parent_key in ("data", "task", "result"):
        nested = data.get(parent_key)
        if isinstance(nested, dict):
            status = _async_status(nested)
            if status:
                return status
    return ""


def _openai_headers(openai_key):
    return {
        "Authorization": f"Bearer {openai_key}",
        "X-API-Key": openai_key,
        "X-OpenAI-API-Key": openai_key,
    }


def poll_openai_async_task(base_url, task_id, headers, timeout=IMAGE_TIMEOUT):
    """轮询常见异步任务查询路径，直到任务完成或超时。"""
    deadline = time.time() + timeout
    poll_paths = [f"task/{task_id}", f"tasks/{task_id}", f"jobs/{task_id}"]
    last_error = None

    while time.time() < deadline:
        for path in poll_paths:
            url = build_async_openai_url(base_url, path)
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code == 404:
                continue
            if r.status_code >= 400:
                last_error = f"轮询任务 HTTP {r.status_code}: {r.text[:300]}"
                continue

            data = r.json()
            status = _async_status(data)
            if status in ASYNC_FAILED_STATUS:
                raise RuntimeError(f"异步任务失败: {json.dumps(data, ensure_ascii=False)[:500]}")
            if status in ASYNC_DONE_STATUS:
                return extract_async_image_result(data)
            try:
                return extract_async_image_result(data)
            except RuntimeError:
                pass
        time.sleep(2)

    if last_error:
        raise RuntimeError(f"异步任务超时。最后错误: {last_error}")
    raise RuntimeError("异步任务超时，未获得图片结果")


def parse_openai_image_response(data):
    """解析同步或异步网关返回的 OpenAI 图像结果。"""
    return extract_async_image_result(data)


def submit_openai_sync_image(prompt, image_bytes=None, mime_type="image/png",
                             mask_bytes=None, references=None, resolution="1k",
                             model="gpt-image-2", openai_key=None,
                             openai_base_url=DEFAULT_OPENAI_BASE_URL):
    """标准 OpenAI-compatible 图像接口，用于不支持图片异步的网关。"""
    size = OPENAI_SIZE_MAP.get(resolution, "1024x1024")
    headers = _openai_headers(openai_key)

    if image_bytes is None:
        body = {"model": model, "prompt": prompt, "n": 1, "size": size}
        r = requests.post(build_async_openai_url(openai_base_url, "images/generations"),
                          headers={**headers, "Content-Type": "application/json"},
                          json=body, timeout=IMAGE_TIMEOUT)
    else:
        files = [("image", ("main.png", image_bytes, mime_type or "image/png"))]
        if references:
            for i, ref in enumerate(references, 1):
                files.append(("image", (f"ref{i}.png",
                                        base64.b64decode(ref["b64"]), ref["mime"])))
        data = {"model": model, "prompt": prompt, "n": "1", "size": size}
        if mask_bytes:
            files.append(("mask", ("mask.png", mask_bytes, "image/png")))
        r = requests.post(build_async_openai_url(openai_base_url, "images/edits"),
                          headers=headers, files=files, data=data, timeout=IMAGE_TIMEOUT)

    if r.status_code >= 400:
        raise RuntimeError(format_openai_http_error("图像生成", r))
    return parse_openai_image_response(r.json())


def generate_image_openai(prompt, image_bytes=None, mime_type="image/png",
                          mask_bytes=None, references=None, resolution="1k",
                          model="gpt-image-2", openai_key=None,
                          openai_base_url=DEFAULT_OPENAI_BASE_URL):
    """OpenAI-compatible 图像生成：优先异步，404 时回退标准同步接口。"""
    if model != "gpt-image-2":
        raise RuntimeError("本地自用版当前固定使用 gpt-image-2")
    if not openai_key:
        raise RuntimeError("未配置 OpenAI API key")

    size = OPENAI_SIZE_MAP.get(resolution, "1024x1024")
    headers = _openai_headers(openai_key)

    if image_bytes is None:
        body = {"model": model, "prompt": prompt, "n": 1, "size": size}
        r = requests.post(build_async_openai_url(openai_base_url, "images/generations/async"),
                          headers={**headers, "Content-Type": "application/json"},
                          json=body, timeout=IMAGE_TIMEOUT)
    else:
        files = [("image", ("main.png", image_bytes, mime_type or "image/png"))]
        if references:
            for i, ref in enumerate(references, 1):
                files.append(("image", (f"ref{i}.png",
                                        base64.b64decode(ref["b64"]), ref["mime"])))
        data = {"model": model, "prompt": prompt, "n": "1", "size": size}
        if mask_bytes:
            files.append(("mask", ("mask.png", mask_bytes, "image/png")))
        r = requests.post(build_async_openai_url(openai_base_url, "images/edits/async"), headers=headers,
                          files=files, data=data, timeout=IMAGE_TIMEOUT)

    if r.status_code == 404:
        return submit_openai_sync_image(
            prompt, image_bytes=image_bytes, mime_type=mime_type,
            mask_bytes=mask_bytes, references=references, resolution=resolution,
            model=model, openai_key=openai_key, openai_base_url=openai_base_url,
        )
    if r.status_code >= 400:
        raise RuntimeError(format_openai_http_error("提交异步图像任务", r))
    data = r.json()
    task_id = extract_task_id(data)
    if task_id:
        return poll_openai_async_task(openai_base_url, task_id, headers)
    return extract_async_image_result(data)


# ===== Seedream 路径 (火山方舟，国内可用) =====
SEEDREAM_SIZE_MAP = {"1k": "1K", "2k": "2K", "4k": "4K"}


def generate_image_seedream(prompt, image_b64=None, mime_type="image/png",
                            references=None, resolution="1k", model="doubao-seedream-4-0-250828",
                            volc_key=None):
    """调火山方舟 Seedream 模型。
    - image_b64 + references 全部以 data URL 放到 body.image 数组
    - 无原生 mask 支持，选区修改走前端硬合成
    - 用内置 optimize_prompt_options fast 模式加速
    - 原生支持 2K/4K（不像 gpt-image-2 上限 1536）"""
    if not volc_key:
        raise RuntimeError("未配置火山引擎 key")

    size = SEEDREAM_SIZE_MAP.get(resolution, "2K")
    image_array = []
    if image_b64 is not None:
        image_array.append(f"data:{mime_type};base64,{image_b64}")
    if references:
        for ref in references:
            image_array.append(f"data:{ref['mime']};base64,{ref['b64']}")

    body = {
        "model": model,
        "prompt": prompt,
        "size": size,
        "response_format": "b64_json",
        "watermark": False,
        "stream": False,
        "optimize_prompt_options": {"mode": "fast"},
        "output_format": "png",
    }
    if image_array:
        body["image"] = image_array

    headers = {
        "Authorization": f"Bearer {volc_key}",
        "Content-Type": "application/json",
    }
    r = requests.post(VOLC_IMAGE_ENDPOINT, headers=headers, json=body, timeout=IMAGE_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"图像生成 HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"响应无 data: {json.dumps(data, ensure_ascii=False)[:300]}")
    item = items[0]
    if item.get("b64_json"):
        return {"type": "base64", "mime": "image/png", "data": item["b64_json"]}
    if item.get("url"):
        return {"type": "url", "data": item["url"]}
    raise RuntimeError(f"响应未含 b64_json 或 url: {json.dumps(item, ensure_ascii=False)[:300]}")


def proxy_url_to_data_url(url):
    """服务端下载远程图片，转 data URL。避免 CORS。"""
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"下载远程图片失败 ({r.status_code})")
    if _PIL_AVAILABLE:
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"
    else:
        mime = r.headers.get('Content-Type', 'image/jpeg').split(';')[0].strip()
        b64 = base64.b64encode(r.content).decode()
        return f"data:{mime};base64,{b64}"


# ===== 路由 =====
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/models')
def list_models():
    """返回所有支持的模型 + provider 信息。
    前端按 localStorage 里有哪些 key 来决定哪些可选。"""
    return jsonify({"models": IMAGE_MODELS})


@app.route('/api/test-key', methods=['POST'])
def test_key():
    """测试 API key 是否有效。
    body: {provider: 'openai', key: 'xxx', base_url: 'https://.../v1'}
    返回 {ok: bool, msg: str, latency_ms: int}"""
    body = request.get_json() or {}
    provider = (body.get('provider') or '').strip()
    key = (body.get('key') or '').strip()
    base_url = (body.get('base_url') or DEFAULT_OPENAI_BASE_URL).strip()
    if not provider or not key:
        return jsonify({"ok": False, "msg": "缺少 provider 或 key"}), 400

    import time
    t0 = time.time()
    try:
        if provider == "openai":
            r = requests.get(build_async_openai_url(base_url, "models"),
                             headers=_openai_headers(key),
                             timeout=20)
        else:
            return jsonify({"ok": False, "msg": f"未知 provider: {provider}"}), 400

        latency = int((time.time() - t0) * 1000)
        if r.status_code == 200:
            return jsonify({"ok": True, "msg": "✅ base_url 和密钥可访问", "latency_ms": latency})
        elif r.status_code == 404:
            return jsonify({"ok": True, "msg": "⚠️ /models 不存在；已保存，生成时测试异步端点",
                            "latency_ms": latency})
        else:
            # 提取错误信息
            try:
                err = r.json().get('error', {}).get('message', r.text[:200])
            except Exception:
                err = r.text[:200]
            return jsonify({"ok": False, "msg": f"HTTP {r.status_code}: {err}",
                            "latency_ms": latency})
    except requests.exceptions.Timeout:
        return jsonify({"ok": False, "msg": "超时（>20s）"}), 200
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 200


@app.route('/api/generate', methods=['POST'])
def generate():
    """SSE 端点：上传图片 + prompt → 优化 prompt → 生成图片 → 返回 data URL。"""
    prompt = (request.form.get('prompt') or '').strip()
    if not prompt:
        return jsonify({'error': '请输入提示词'}), 400

    openai_key = get_openai_key()
    openai_base_url = get_openai_base_url()

    model = "gpt-image-2"
    route = "openai"
    if not openai_key:
        return jsonify({'error': '请在设置里配置 OpenAI API key'}), 401
    if not openai_base_url:
        return jsonify({'error': '请在设置里配置 OpenAI Base URL'}), 401

    raw_bytes = None
    mime = "image/jpeg"
    if 'image' in request.files and request.files['image'].filename:
        f = request.files['image']
        raw_bytes = f.read()
        mime = f.mimetype or "image/jpeg"
    elif request.form.get('prev_data_url'):
        m = re.match(r'data:([\w/]+);base64,(.+)', request.form['prev_data_url'], re.DOTALL)
        if not m:
            return jsonify({'error': 'prev_data_url 格式错误'}), 400
        mime = m.group(1)
        try:
            raw_bytes = base64.b64decode(m.group(2))
        except Exception:
            return jsonify({'error': 'prev_data_url base64 解码失败'}), 400

    image_b64 = None
    if raw_bytes is not None:
        if len(raw_bytes) > app.config['MAX_CONTENT_LENGTH']:
            return jsonify({'error': '图片过大 (>20MB)'}), 413
        image_b64 = base64.b64encode(raw_bytes).decode()

    mask_bytes = None
    if route == "openai" and 'mask' in request.files and request.files['mask'].filename:
        mask_bytes = request.files['mask'].read()

    references = []
    ref_files = request.files.getlist('refs')
    for rf in ref_files[:4]:
        if not rf or not rf.filename:
            continue
        ref_bytes = rf.read()
        if len(ref_bytes) > app.config['MAX_CONTENT_LENGTH']:
            return jsonify({'error': f'参考图过大: {rf.filename}'}), 413
        references.append({"mime": rf.mimetype or "image/jpeg",
                           "b64": base64.b64encode(ref_bytes).decode()})

    resolution = (request.form.get('resolution') or '1k').lower()
    if resolution not in RESOLUTION_DIMS:
        resolution = '1k'

    has_selection = request.form.get('has_selection') == '1'

    def run():
        try:
            optimized = prompt
            yield sse({'type': 'log', 'msg': 'ℹ️ 本地 OpenAI 异步模式跳过 prompt 优化，使用原文'})

            extra = [f"模型 {model}"]
            if references:
                extra.append(f"{len(references)} 张参考图")
            if has_selection:
                extra.append("含选区" + ("（原生 mask）" if route == "openai" and mask_bytes else
                                          "（前端硬合成）" if route != "openai" else ""))
            extra.append(f"分辨率 {resolution}")
            yield sse({'type': 'status', 'stage': 'generating',
                       'msg': f'生成图像中... ({", ".join(extra)})'})
            yield sse({'type': 'log',
                       'msg': f'📝 提示词（完整，{len(optimized)} 字符）:\n{optimized}'})

            result = generate_image_openai(
                optimized, image_bytes=raw_bytes, mime_type=mime,
                mask_bytes=mask_bytes, references=references or None,
                resolution=resolution, model=model, openai_key=openai_key,
                openai_base_url=openai_base_url,
            )

            if result['type'] == 'base64':
                data_url = f"data:{result.get('mime','image/png')};base64,{result['data']}"
            else:
                yield sse({'type': 'log', 'msg': '模型返回 URL，服务端代理下载中...'})
                data_url = proxy_url_to_data_url(result['data'])

            yield sse({'type': 'done', 'image': data_url, 'optimized_prompt': optimized})
        except requests.exceptions.Timeout:
            yield sse({'type': 'error', 'msg': 'API 超时，请重试'})
        except Exception as e:
            yield sse({'type': 'error', 'msg': str(e)})

    return Response(run(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    print("=" * 50)
    print("  AI 图片编辑 - Public 版")
    print("  http://localhost:5002")
    print("=" * 50)

    import threading, time, platform

    def open_browser():
        time.sleep(1.5)
        if platform.system() == 'Darwin':
            os.system('open http://localhost:5002')
        else:
            import webbrowser
            webbrowser.open('http://localhost:5002')

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='127.0.0.1', port=5002, debug=False)
