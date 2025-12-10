import os
import cv2
import time
import random
import base64
import common
import logging
from io import BytesIO
from PIL import Image
from mimetypes import guess_type
import openai
from openai import AzureOpenAI, OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from tenacity import retry

"""
client = OpenAI(
    api_key=common.api_key,
    max_retries=3,
    timeout=30.0,
)
"""
"""
client = OpenAI(
    base_url="http://43.159.131.233:3001/v1",
    api_key="sk-JqFyYgPzZfTP1TJ2MEiFM9DdoFZrQCSzEqNKqpY9rY8pdrgS",
    max_retries=3,
    timeout=30.0,
)

# qwenvl
client = OpenAI(
    base_url="http://10.200.99.220:30040/v1",
    api_key="EMPTY",
    max_retries=3,
    timeout=30.0,
)
"""


# ===============================
# 环境变量配置
# ===============================
VLM_BASE_URL = os.environ.get("VLM_BASE_URL", "http://10.200.49.15/geo_vlm/v1")
VLM_MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "Qwen3-VL-32B-Thinking")
VLM_API_KEY = os.environ.get("VLM_API_KEY", "EMPTY")   # 默认 EMPTY，不会校验

print(f"[INFO] Using VLM_BASE_URL = {VLM_BASE_URL}")
print(f"[INFO] Using VLM_MODEL_NAME = {VLM_MODEL_NAME}")

# qwenvl-online
client = OpenAI(
    base_url=VLM_BASE_URL,
    api_key=VLM_API_KEY,
    max_retries=3,
    timeout=30.0,
)

#@retry(stop=stop_after_attempt(5))
def answer_wrapper(messages, max_tks=2048, temperature=0.0, structured=False, tools=None):
    models = [common.model_name]
    max_trial = len(models)
    current = random.randint(0, len(models)-1)
    cur_id = random.randint(0, 100)
    answer = None
    for i in range(max_trial):
        try:
            response = None
            if tools is not None:
                response = client.chat.completions.create(
                    #model=models[current],
                    model=client.models.list().data[0].id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tks,
                    response_format={"type": "json_object" if structured else "text"},
                    tools = tools,
                    tool_choice = "auto",
                    extra_body={"request_id": f"space{cur_id}"}
                )
            else:
                response = client.chat.completions.create(
                    #model=models[current],
                    model=client.models.list().data[0].id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tks,
                    response_format={"type": "json_object" if structured else "text"},
                    extra_body={"request_id": f"space{cur_id}"}
                )
            answer = response.choices[0].message.content
        # https://github.com/openai/openai-python/blob/main/openai/error.py
        except openai.RateLimitError as e:
            logging.warning(f"RateLimitError: {e}. Retrying...")
            time.sleep(2)
        except openai.BadRequestError as e:
            if e.code == "content_filter":
                logging.warning(f"BadRequestError:content_filter: {e}. Skipping...")
                break
            elif e.code == "context_length_exceeded":
                logging.warning(f"BadRequestError:context_length_exceeded: {e}. Skipping...")
                break
            else:
                logging.warning(f"BadRequestError: {e}. Skipping...")
                break
        except openai.APITimeoutError as e:
            logging.warning(f"APITimeoutError: {e}. Retrying...")
            time.sleep(2)
        except openai.APIConnectionError as e:
            logging.warning(f"Connection aborted: {e}.")
            time.sleep(2)
        except Exception as e:
            if response is not None and response.choices[0].finish_reason == "content_filter":
                print(messages)
                print(response.choices[0].content_filter_results)
                logging.warning(f"{type(e).__name__}:content_filter: {e}. Skipping...")
                break
            else:
                logging.warning(f"{type(e).__name__}: {e}. Retrying...")
                time.sleep(2)
        if answer is not None:
            break
    return answer

def input_image_to_data_url(image_rgb_array, image_format="PNG", min_side_limit=30) :
    # Convert numpy array to PIL Image
    image = Image.fromarray(image_rgb_array)
    # 最短边放大到阈值（仅放大，不缩小）
    w, h = image.size
    min_side = min(w, h)
    if min_side < min_side_limit:
        scale = float(min_side_limit) / max(min_side, 1e-6)
        image = image.resize((int(w*scale), int(h*scale)), resample=Image.Resampling.BICUBIC)
        print(f"[INFO] 图片过小，自动放大至满足最短边≥{min_side_limit}px (scale={scale:.3f})")
    
    # Convert the image to a bytes object
    buffered = BytesIO()
    image.save(buffered, format=image_format)
    # Guess the MIME type from the image format
    mime_type, _ = guess_type(f"dummy.{image_format.lower()}")
    if mime_type is None:
        mime_type = "application/octet-stream"  # Default MIME type if none is found
    # Encode the image to base64
    base64_encoded_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
    # Construct the data URL
    return f"data:{mime_type};base64,{base64_encoded_data}"

def local_image_to_data_url(image_path, scale=1, min_side_limit=30):
    api_image_size_limit = 20 * 1024 * 1024# 20M
    if os.path.getsize(image_path) >= api_image_size_limit:
        scale *= 0.5
    
    # 读取图像
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"无法读取图片：{image_path}")
    h, w, _ = img_bgr.shape

    # ✅ 检查缩放后最短边是否小于 min_side_limit
    min_side = min(h, w)
    if min_side * scale < min_side_limit:
        enlarge_scale = min_side_limit / (min_side * scale)
        scale *= enlarge_scale
        print(f"[INFO] 图片过小，自动放大至满足最短边≥{min_side_limit}px (scale={scale:.3f})")

    if scale != 1:
        img_bgr = cv2.imread(image_path)
        h, w, _ = img_bgr.shape
        resized_img_bgr = cv2.resize(img_bgr, (int(w*scale), int(h*scale)))
        resized_img_rgb = cv2.cvtColor(resized_img_bgr, cv2.COLOR_BGR2RGB)
        return input_image_to_data_url(resized_img_rgb)
    else:
        # Guess the MIME type of the image based on the file extension
        mime_type, _ = guess_type(image_path)
        if mime_type is None:
            mime_type = "application/octet-stream"  # Default MIME type if none is found
        # Read and encode the image file
        with open(image_path, "rb") as image_file:
            base64_encoded_data = base64.b64encode(image_file.read()).decode("utf-8")
        # Construct the data URL
        return f"data:{mime_type};base64,{base64_encoded_data}"
