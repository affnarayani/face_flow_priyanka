import os
import sys
import json
import time
import random
import urllib.request
import urllib.error
from urllib.parse import urlencode
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from google import genai

from common.config_loader import get

load_dotenv()

GEMINI_MODEL = get("gemini_model", "gemini-3.5-flash-lite")

IMAGE_API_URL = "https://bing-works.onrender.com/generate"
ASPECT = "square"
MAX_PROMPT_CHARS = 1800
TARGET_PROMPT_CHARS = 1500
MAX_POLICY_RETRIES = 5

TOPICS_FILE = Path("json/priyanka_fb_topics.json")
POST_FILE = Path("json/post.json")
IMAGE_DIR = Path("image")
IMAGE_DIR.mkdir(exist_ok=True)
IMAGE_PATH = IMAGE_DIR / "image.png"


def load_env(path: str = ".env"):
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def count_chars(text: str) -> int:
    return len(text)


def custom_random_wait(min_sec: float, max_sec: float):
    seconds = random.uniform(min_sec, max_sec)
    print(f"[WAIT] Sleeping for {seconds:.2f} seconds...", flush=True)
    time.sleep(seconds)


def can_run_image_script():
    print("[STEP] Checking status in json/priyanka_fb_topics.json...", flush=True)
    topics_file = Path("json/priyanka_fb_topics.json")
    if not topics_file.exists():
        print("[INFO] 'json/priyanka_fb_topics.json' not found. Execution stopped.", flush=True)
        return False, None

    try:
        with topics_file.open("r", encoding="utf-8") as f:
            topics = json.load(f)
    except Exception as e:
        print(f"[ERROR] Error reading topics file: {e}.", flush=True)
        return False, None

    if not topics or not isinstance(topics, list):
        print("[INFO] Topics list is empty.", flush=True)
        return False, None

    last_processed_item = None
    for item in topics:
        if isinstance(item, dict) and "content_generated" in item:
            last_processed_item = item

    if last_processed_item is None:
        print("[INFO] No processed entry found.", flush=True)
        return False, None

    cg = last_processed_item.get("content_generated") is True
    ig = last_processed_item.get("image_generated") is True

    if cg and not ig:
        print(f"[OK] Last post '{last_processed_item.get('topic')}' validation clear! Running Image Generation.", flush=True)
        return True, last_processed_item.get("topic")
    else:
        print(f"[INFO] Script halted! Condition did not match: content_generated={cg}, image_generated={ig}.", flush=True)
        return False, None


def update_image_status_in_json(topic_text: str):
    print("[STEP] Updating image status in json/priyanka_fb_topics.json...", flush=True)
    topics_file = Path("json/priyanka_fb_topics.json")
    if not topics_file.exists():
        return

    with topics_file.open("r", encoding="utf-8") as f:
        topics = json.load(f)

    for item in topics:
        if item.get("topic") == topic_text:
            item["image_generated"] = True
            break

    with topics_file.open("w", encoding="utf-8") as f:
        json.dump(topics, f, indent=4, ensure_ascii=False)
    print("[OK] Image status successfully updated (image_generated=True) in json/priyanka_fb_topics.json", flush=True)


def build_image_prompt(post_data: Dict[str, Any], topic: str) -> str:
    post_title = post_data.get("title", topic)
    post_keywords = post_data.get("keywords", [])
    keywords_str = ", ".join(post_keywords) if isinstance(post_keywords, list) else str(post_keywords)
    return (
        f'Create image for a Facebook post with title: "{post_title}". Image must be in the ratio 1:1. '
        f"This will be a hero image for this Facebook post. Image must be engaging. "
        f"The core idea of the image must revolve around these keywords: {keywords_str}. "
        f"Output only the final image directly."
    )


def call_image_api(prompt: str, aspect: str, api_key: str):
    params = {"prompt": prompt, "aspect": aspect, "x_api_key": api_key}
    url = IMAGE_API_URL + "?" + urlencode(params)
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8")
            print(f"[API] Status: {resp.status}", flush=True)
            print(f"[API] Response: {body}", flush=True)
            return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"[API] Status: {e.code}", flush=True)
        print(f"[API] Response: {body}", flush=True)
        return e.code, body
    except urllib.error.URLError as e:
        print("URL error:", e, flush=True)
        return None, str(e)


def download_first_image(images: List[Dict[str, Any]]) -> bool:
    if not images:
        print("[WARNING] No images found in API response.", flush=True)
        return False
    first_url = images[0].get("url")
    if not first_url:
        print("[WARNING] First image has no url.", flush=True)
        return False
    try:
        req = urllib.request.Request(first_url)
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = resp.read()
        with open(IMAGE_PATH, "wb") as f:
            f.write(data)
        print(f"[OK] Image downloaded successfully: {IMAGE_PATH}", flush=True)
        return True
    except Exception as e:
        print(f"[WARNING] Could not download image: {e}", flush=True)
        return False


def strip_quotes(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
    if text.startswith("json"):
        text = text[4:].strip()
    return text.strip().strip('"').strip("'")


def rewrite_for_char_limit(client, prompt: str, target_chars: int) -> str:
    rewrite_prompt = (
        f"Rewrite the following prompt so it is under {target_chars} characters while preserving the core intent and visual idea.\n"
        f"Current prompt ({count_chars(prompt)} chars): {prompt}\n"
        f"Return ONLY the rewritten prompt text, no markdown, no explanation, no code block."
    )
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=[rewrite_prompt])
        return strip_quotes(response.text or "")
    except Exception as e:
        print(f"[WARNING] Gemini char-limit rewrite failed: {e}", flush=True)
        return prompt


def ensure_within_char_limit(client, prompt: str) -> str:
    while count_chars(prompt) > MAX_PROMPT_CHARS:
        print(f"[INFO] Prompt exceeds {MAX_PROMPT_CHARS} chars ({count_chars(prompt)}). Asking Gemini to rewrite within limit...", flush=True)
        prompt = rewrite_for_char_limit(client, prompt, TARGET_PROMPT_CHARS)
        print(f"[INFO] Rewritten prompt length: {count_chars(prompt)} chars", flush=True)
    return prompt


def rewrite_for_policy(client, prompt: str, failed_prompts: List[str]) -> str:
    failed_ref = ""
    if failed_prompts:
        failed_ref = (
            f"\n\nPreviously rejected prompts (do NOT reuse these or similar policy-violating phrasing):\n"
            + "\n".join(f"- {p}" for p in failed_prompts)
        )
    rewrite_prompt = (
        f"I am using the Bing image generation API at {IMAGE_API_URL}. A prompt was rejected for content policy.\n"
        f"Original prompt: {prompt}\n"
        f"Rewrite the prompt so it is compliant with Bing image generation policy while keeping the same core intent and visual idea.\n"
        f"{failed_ref}\n"
        f"Return ONLY the rewritten prompt text, no markdown, no explanation, no code block."
    )
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=[rewrite_prompt])
        return strip_quotes(response.text or "")
    except Exception as e:
        print(f"[WARNING] Gemini policy rewrite failed: {e}", flush=True)
        return prompt


def main():
    load_env()

    api_key = os.getenv("API_KEY")
    if not api_key:
        print("API_KEY not found in .env")
        return

    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        print("GEMINI_API_KEY not found in .env")
        return

    client = genai.Client(api_key=gemini_api_key)

    can_run, topic = can_run_image_script()
    if not can_run:
        print("[INFO] Pre-conditions not met. Exiting script gracefully...", flush=True)
        sys.exit(0)

    if not POST_FILE.exists():
        print("[ERROR] 'json/post.json' file not found.", flush=True)
        sys.exit(1)

    with POST_FILE.open("r", encoding="utf-8") as json_file:
        post_data = json.load(json_file)

    post_title = post_data.get("title", topic)
    print(f"[OK] Post Title extracted: {post_title}", flush=True)

    prompt = build_image_prompt(post_data, topic)
    print(f"[OK] Base image prompt extracted: '{prompt}'", flush=True)

    prompt = ensure_within_char_limit(client, prompt)

    failed_prompts: List[str] = []
    success = False

    for attempt in range(1, MAX_POLICY_RETRIES + 1):
        print(f"[STEP] Calling image generation API... Attempt {attempt}/{MAX_POLICY_RETRIES}", flush=True)
        status, body = call_image_api(prompt, ASPECT, api_key)

        if status == 200:
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                print("[WARNING] API returned 200 but invalid JSON.", flush=True)
                break
            images = data.get("images", [])
            if download_first_image(images):
                update_image_status_in_json(topic)
                success = True
                print("[DONE] Image generation successfully processed.", flush=True)
            break

        if status == 400 and "Prompt rejected for content policy" in body:
            failed_prompts.append(prompt)
            print(f"[INFO] Prompt rejected for content policy. Failed prompts count: {len(failed_prompts)}", flush=True)
            prompt = rewrite_for_policy(client, prompt, failed_prompts)
            prompt = ensure_within_char_limit(client, prompt)
            continue

        print(f"[ERROR] Image generation failed with status {status}: {body}", flush=True)
        break

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
