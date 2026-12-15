import asyncio
import copy
import json
import os
import time
from pathlib import Path
from typing import List
from urllib.parse import urlsplit

import cv2
import openai
import requests

from utils import converter, os_lib, configs
from workflows import exceptions, skeletons


class BaseClient(skeletons.RetryModule):
    model: str
    client_kwargs: dict = {}

    err_type = (
        ConnectionError,
        openai.APIConnectionError,
        openai.BadRequestError,
        openai.InternalServerError,
        exceptions.LLMParseException,
        requests.exceptions.ReadTimeout,
        requests.exceptions.ConnectionError
    )

    # auto: infer from base_url; may be explicitly set to "openai" or "qwen"
    multimodal_protocol = 'auto'

    @property
    def client(self):
        raise NotImplementedError

    def request(self, *args, **kwargs):
        raise NotImplementedError

    def make_post_kwargs(self, *args, **kwargs):
        raise NotImplementedError

    def run(self, *args, **kwargs):
        raise NotImplementedError

    def collect(self, *args, **kwargs):
        raise NotImplementedError

    @property
    def resolved_multimodal_protocol(self):
        if self.multimodal_protocol in {'openai', 'qwen'}:
            return self.multimodal_protocol
        if self.multimodal_protocol != 'auto':
            raise ValueError(
                'multimodal_protocol must be "auto", "openai", or "qwen"'
            )

        base_url = str(
            self.client_kwargs.get('base_url')
            or os.getenv('OPENAI_BASE_URL', '')
        ).lower()
        qwen_hosts = ('aliyuncs.com', 'aliyun.com', 'dashscope')
        vol_hosts = ('volces.com', 'vol.ai')
        if any(host in base_url for host in qwen_hosts):
            return 'qwen'
        elif any(host in base_url for host in vol_hosts):
            return 'vol'
        else:
            return 'openai'


class ChatClient(BaseClient):
    max_input_length = None
    disable_thinking = False

    @property
    def client(self):
        from openai import AsyncOpenAI  # pip install openai
        return AsyncOpenAI(**self.client_kwargs)

    def make_post_kwargs(
            self,
            sys=None, user=None,
            syses=None, users=None,
            messages=None, post_kwargs=dict()
    ):
        if messages is None:
            messages = []

        if syses is None:
            syses = []

        if sys is not None:
            syses = [sys] + syses

        for sys in syses:
            messages.append({"role": "system", "content": sys})

        if users is None:
            users = []

        if user is not None:
            users = [user] + users

        for user in users:
            if not isinstance(user, str):
                user = json.dumps(user, ensure_ascii=False, default=str)
            messages.append({"role": "user", "content": user})

        if self.max_input_length and len(str(messages)) > self.max_input_length:
            raise exceptions.LLMInputOutOfLengthException(len(str(messages)), self.max_input_length)

        post_kwargs.update(
            model=self.model,
            messages=messages,
        )

        if self.disable_thinking:
            if self.resolved_multimodal_protocol == 'openai':
                # openai model can't disable thinking, so we set it to low effort
                post_kwargs.setdefault(
                    'extra_body',
                    dict(
                        reasoning={"effort": "low"}
                    )
                )
            else:
                post_kwargs.setdefault(
                    'extra_body',
                    dict(
                        thinking={
                            "type": "disabled"
                        },
                        chat_template_kwargs={"enable_thinking": False},
                        enable_thinking=False
                    )
                )

        return post_kwargs

    async def run(self, **post_kwargs):
        # solve: RuntimeError: Event loop is closed
        async with self.client as client:
            post_result = await client.chat.completions.create(**post_kwargs)

        if post_result.choices[0].finish_reason == 'content_filter':
            raise exceptions.LLMBlockException()

        return post_result

    def collect(self, post_kwargs, post_result, t1, t2):
        message = post_result.choices[0].message
        content = message.content
        reasoning_content = message.model_extra.get('reasoning_content', '')

        usage = post_result.usage
        usages = configs.ConfigObjParse.collapse_dict(post_result.usage.dict()) if usage else {}

        return dict(
            model=self.model,
            inputs=post_kwargs['messages'],
            outputs=dict(
                content=content,
                reasoning_content=reasoning_content,
            ),
            usages=usages,
            duration=t2 - t1
        )

    def request(
            self,
            sys=None, user=None, messages=None,
            syses=None, users=None,
            **post_kwargs
    ):
        t1 = time.time()
        post_kwargs = self.make_post_kwargs(
            sys=sys, user=user,
            syses=syses, users=users,
            messages=messages, post_kwargs=post_kwargs
        )
        post_result = asyncio.run(self.run(**post_kwargs))
        t2 = time.time()

        collection = self.collect(post_kwargs, post_result, t1, t2)
        ret = dict(
            post_result=post_result,
            collection=collection,
            content=post_result.choices[0].message.content
        )

        return ret

    async def on_stream_request(self, sys=None, user=None, messages=None, **post_kwargs):
        post_kwargs = self.make_post_kwargs(sys=sys, user=user, messages=messages, post_kwargs=post_kwargs)

        async for chunk in await self.client.chat.completions.create(
                stream=True,
                **post_kwargs
        ):
            content = chunk.choices[0].delta.content
            if content:
                yield content


class ResponseClient(BaseClient):
    max_input_length = None

    # disable_thinking = False

    @property
    def client(self):
        from openai import AsyncOpenAI  # pip install openai
        return AsyncOpenAI(**self.client_kwargs)

    def make_post_kwargs(self, sys=None, user=None, messages=None, post_kwargs=dict()):
        if messages is None:
            messages = []

        messages = copy.deepcopy(messages)
        if sys is not None:
            messages.append({"role": "system", "content": sys})
        if user is not None:
            if not isinstance(user, str):
                user = json.dumps(user, ensure_ascii=False, default=str)
            messages.append({"role": "user", "content": user})

        for msg in messages:
            if 'role' in msg and not isinstance(msg['content'], str):
                msg['content'] = json.dumps(msg['content'], ensure_ascii=False, default=str)
            elif 'type' in msg and msg['type'] == 'function_call_output' and not isinstance(msg['output'], str):
                msg['output'] = json.dumps(msg['output'], ensure_ascii=False, default=str)

        if self.max_input_length and len(str(messages)) > self.max_input_length:
            raise exceptions.LLMInputOutOfLengthException(len(str(messages)), self.max_input_length)

        post_kwargs.update(
            model=self.model,
            input=messages,
        )

        return post_kwargs

    async def run(self, **post_kwargs):
        # solve: RuntimeError: Event loop is closed
        async with self.client as client:
            return await client.responses.create(**post_kwargs)

    def collect(self, post_kwargs, post_result, t1, t2):
        content = post_result.output_text or ''
        usage = post_result.usage
        if usage:
            usages = configs.ConfigObjParse.collapse_dict(post_result.usage.dict())
            usages['input_tokens_details.raw_tokens'] = usages['input_tokens'] - usages['input_tokens_details.cached_tokens'] - usages['input_tokens_details.cache_write_tokens']
        else:
            usages = {}

        return dict(
            model=self.model,
            inputs=post_kwargs['input'],
            outputs=dict(
                content=content,
            ),
            usages=usages,
            duration=t2 - t1
        )

    def request(
            self, sys=None, user=None, messages=None,
            **post_kwargs
    ):
        t1 = time.time()
        post_kwargs = self.make_post_kwargs(sys=sys, user=user, messages=messages, post_kwargs=post_kwargs)
        post_result = asyncio.run(self.run(**post_kwargs))
        t2 = time.time()

        collection = self.collect(post_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=post_result.output_text
        )

    async def on_stream_request(self, sys=None, user=None, messages=None, **post_kwargs):
        post_kwargs = self.make_post_kwargs(sys=sys, user=user, messages=messages, post_kwargs=post_kwargs)

        async for chunk in await self.client.responses.create(
                stream=True,
                **post_kwargs
        ):
            content = chunk.choices[0].delta.content
            if content:
                yield content


class MultimodalClient(BaseClient):
    max_image_size: int | List[int] = None  # (w, h)

    disable_thinking = False

    @property
    def client(self):
        from openai import AsyncOpenAI  # pip install openai
        return AsyncOpenAI(**self.client_kwargs)

    def make_post_kwargs(
            self,
            prompt=None, prompts=None,
            image_url=None, image_urls=None,
            image_path=None, image_paths=None,
            video_url=None, video_urls=None,
            video_path=None, video_paths=None,
            audio_url=None, audio_urls=None,
            audio_path=None, audio_paths=None,
            messages=None,
            force_convert_image_url=False,
            post_kwargs=dict()
    ):
        if messages is None:
            messages = []

        content = []

        if prompt is not None:
            content.append({"type": "input_text", "text": prompt})

        if prompts is not None:
            for prompt in prompts:
                content.append({"type": "input_text", "text": prompt})

        if image_url is not None:
            if force_convert_image_url:
                image_url = self.parse_image_url_input(image_url)
            content.append(
                {"type": "input_image", "image_url": image_url}
            )

        if image_urls is not None:
            for image_url in image_urls:
                if force_convert_image_url:
                    image_url = self.parse_image_url_input(image_url)
                content.append(
                    {"type": "input_image", "image_url": image_url}
                )

        if image_path is not None:
            base64_image = converter.DataConvert.bytes_to_base64(os_lib.loader.load_bytes(image_path))
            mime_type = Path(image_path).suffix[1:]
            content.append(
                {"type": "input_image", "image_url": f"data:image/{mime_type};base64,{base64_image}"}
            )

        if image_paths is not None:
            for image_path in image_paths:
                base64_image = converter.DataConvert.bytes_to_base64(os_lib.loader.load_bytes(image_path))
                mime_type = Path(image_path).suffix[1:]
                content.append(
                    {"type": "input_image", "image_url": f"data:image/{mime_type};base64,{base64_image}"}
                )

        has_video_input = any((video_url, video_urls, video_path, video_paths))
        if has_video_input and self.resolved_multimodal_protocol == 'openai':
            raise ValueError(
                'OpenAI Responses does not support Qwen input_video content. '
                'Use image frames or a provider-specific video workflow instead.'
            )

        if video_url is not None:
            content.append(
                {"type": "input_video", "video_url": video_url}
            )

        if video_urls is not None:
            for video_url in video_urls:
                content.append(
                    {"type": "input_video", "video_url": video_url}
                )

        if video_path is not None:
            base64 = converter.DataConvert.bytes_to_base64(os_lib.loader.load_bytes(video_path))
            content.append(
                {"type": "input_video", "video_url": f"data:;base64,{base64}"}
            )

        if video_paths is not None:
            for video_path in video_paths:
                base64 = converter.DataConvert.bytes_to_base64(os_lib.loader.load_bytes(video_path))
                content.append(
                    {"type": "input_video", "video_url": f"data:;base64,{base64}"}
                )

        if audio_url is not None:
            content.append(self.parse_audio_url_input(audio_url))

        if audio_urls is not None:
            for audio_url in audio_urls:
                content.append(self.parse_audio_url_input(audio_url))

        if audio_path is not None:
            content.append(self.parse_audio_path_input(audio_path))

        if audio_paths is not None:
            for audio_path in audio_paths:
                content.append(self.parse_audio_path_input(audio_path))

        if content:
            messages.append(
                {
                    "role": "user",
                    "content": content
                }
            )

        if self.disable_thinking:
            if self.resolved_multimodal_protocol == 'openai':
                # openai model can't disable thinking, so we set it to low effort
                post_kwargs.setdefault(
                    'extra_body',
                    dict(
                        reasoning={"effort": "low"}
                    )
                )
            else:
                post_kwargs.setdefault(
                    'extra_body',
                    dict(
                        thinking={
                            "type": "disabled"
                        },
                        chat_template_kwargs={"enable_thinking": False},
                        enable_thinking=False
                    )
                )

        post_kwargs.update(
            model=self.model,
            input=messages,
        )

        return post_kwargs

    @staticmethod
    def parse_audio_format(path_or_url):
        path = urlsplit(str(path_or_url)).path
        audio_format = Path(path).suffix.lower().lstrip('.')
        supported_formats = {'mp3', 'wav', 'amr', '3gp', '3gpp', 'aac'}
        if audio_format not in supported_formats:
            raise ValueError(
                f'Unsupported audio format: {Path(path).suffix or "<missing>"}. '
                f'Supported formats: {", ".join(sorted(supported_formats))}'
            )
        return audio_format

    def make_audio_input(self, base64_audio, audio_format):
        if self.resolved_multimodal_protocol == 'qwen':
            return {
                "type": "input_audio",
                "data": f'data:audio/{audio_format};base64,{base64_audio}',
                "format": audio_format,
            }

        if audio_format not in {'mp3', 'wav'}:
            raise ValueError(
                f'OpenAI input_audio only supports mp3 and wav, got: {audio_format}'
            )
        return {
            "type": "input_audio",
            "input_audio": {
                "data": base64_audio,
                "format": audio_format,
            },
        }

    def parse_audio_url_input(self, audio_url):
        if str(audio_url).startswith('data:audio/'):
            audio_format = str(audio_url).split('/', 1)[1].split(';', 1)[0]
            if audio_format == 'mpeg':
                audio_format = 'mp3'
            base64_audio = str(audio_url).split(',', 1)[1]
            return self.make_audio_input(base64_audio, audio_format)

        audio_format = self.parse_audio_format(audio_url)
        if self.resolved_multimodal_protocol == 'qwen':
            return {
                "type": "input_audio",
                "audio_url": audio_url,
                "format": audio_format,
            }

        response = requests.get(audio_url, timeout=30)
        response.raise_for_status()
        base64_audio = converter.DataConvert.bytes_to_base64(response.content)
        return self.make_audio_input(base64_audio, audio_format)

    def parse_audio_path_input(self, audio_path):
        audio_format = self.parse_audio_format(audio_path)
        base64_audio = converter.DataConvert.bytes_to_base64(
            os_lib.loader.load_bytes(audio_path)
        )
        return self.make_audio_input(base64_audio, audio_format)

    def parse_image_url_input(self, image_url):
        if self.max_image_size is not None:
            r = requests.get(image_url, timeout=30)
            r.raise_for_status()
            image = converter.DataConvert.bytes_to_image(r.content)

            max_image_size = (self.max_image_size, self.max_image_size) if isinstance(self.max_image_size, int) else self.max_image_size

            w, h = max_image_size
            img_h, img_w = image.shape[:2]

            if img_w > w or img_h > h:
                image = cv2.resize(image, None, fx=w / img_w, fy=w / img_w)

            base64_image = converter.DataConvert.image_to_base64(image)
            mime_type = 'png'
            image_url = f"data:image/{mime_type};base64,{base64_image}"

        return image_url

    async def run(self, **post_kwargs):
        # solve: RuntimeError: Event loop is closed
        async with self.client as client:
            post_result = await client.responses.create(**post_kwargs)

        return post_result

    def collect(self, post_kwargs, post_result, t1, t2):
        content = post_result.output_text or ''
        usage = post_result.usage
        if usage:
            usages = configs.ConfigObjParse.collapse_dict(post_result.usage.dict())

            if usages['input_tokens'] < 32000:
                usages['input_tokens_details.32k_token'] = usages['input_tokens']
                usages['output_tokens_details.32k_token'] = usages['output_tokens']
            elif usages['input_tokens'] < 256000:
                usages['input_tokens_details.256k_token'] = usages['input_tokens']
                usages['output_tokens_details.256k_token'] = usages['output_tokens']
            elif usages['input_tokens'] < 1_000_000:
                usages['input_tokens_details.1M_token'] = usages['input_tokens']
                usages['output_tokens_details.1M_token'] = usages['output_tokens']

        else:
            usages = {}


        return dict(
            model=post_result.model,
            inputs=post_kwargs['input'],
            outputs=dict(
                content=content,
            ),
            usages=usages,
            duration=t2 - t1
        )

    def request(
            self,
            prompt=None, prompts=None,
            image_url=None, image_urls=None,
            image_path=None, image_paths=None,
            video_url=None, video_urls=None,
            video_path=None, video_paths=None,
            audio_url=None, audio_urls=None,
            audio_path=None, audio_paths=None,
            messages=None,
            **post_kwargs
    ):
        t1 = time.time()
        try:
            post_kwargs = self.make_post_kwargs(
                prompt=prompt, prompts=prompts,
                image_url=image_url, image_urls=image_urls,
                image_path=image_path, image_paths=image_paths,
                video_url=video_url, video_urls=video_urls,
                video_path=video_path, video_paths=video_paths,
                audio_url=audio_url, audio_urls=audio_urls,
                audio_path=audio_path, audio_paths=audio_paths,
                messages=messages,
                post_kwargs=post_kwargs
            )
            post_result = asyncio.run(self.run(**post_kwargs))
        except openai.BadRequestError as e:
            if 'exceeding the limit of 30000' in e.message or 'timeout' in e.message:
                post_kwargs = self.make_post_kwargs(
                    prompt=prompt,
                    image_url=image_url, image_urls=image_urls,
                    image_path=image_path, image_paths=image_paths,
                    video_url=video_url, video_urls=video_urls,
                    video_path=video_path, video_paths=video_paths,
                    audio_url=audio_url, audio_urls=audio_urls,
                    audio_path=audio_path, audio_paths=audio_paths,
                    messages=messages,
                    force_convert_image_url=True,
                    post_kwargs=post_kwargs
                )
                post_result = asyncio.run(self.run(**post_kwargs))
            else:
                raise e
        t2 = time.time()

        collection = self.collect(post_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=post_result.output_text
        )


class Text2ImageClient(BaseClient):
    max_input_length = None

    @property
    def client(self):
        from openai import OpenAI  # pip install openai
        return OpenAI(**self.client_kwargs)

    def make_post_kwargs(self, prompt=None, post_kwargs=dict()):
        post_kwargs.update(
            model=self.model,
            prompt=prompt,
        )

        return post_kwargs

    def run(self, **post_kwargs):
        return self.client.images.generate(**post_kwargs)

    def collect(self, post_kwargs, post_result, t1, t2):
        usage = getattr(post_result, 'usage', None)
        usages = configs.ConfigObjParse.collapse_dict(post_result.usage.dict()) if usage else {}

        first = post_result.data[0] if getattr(post_result, 'data', None) else None
        content = (getattr(first, 'url', '') or '') if first else ''
        revised_prompt = getattr(first, 'revised_prompt', '') if first else ''

        return dict(
            model=self.model,
            inputs=dict(
                prompt=post_kwargs['prompt'],
            ),
            outputs=dict(
                content=content,
                revised_prompt=revised_prompt,
            ),
            usages=usages,
            duration=t2 - t1
        )

    def request(
            self, prompt=None,
            **post_kwargs
    ):
        t1 = time.time()
        post_kwargs = self.make_post_kwargs(prompt=prompt, post_kwargs=post_kwargs)
        post_result = self.run(**post_kwargs)
        t2 = time.time()

        collection = self.collect(post_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=post_result.data
        )


class Image2ImageClient(BaseClient):
    max_input_length = None

    @property
    def client(self):
        from openai import OpenAI  # pip install openai
        return OpenAI(**self.client_kwargs)

    def make_post_kwargs(
            self, prompt=None,
            image_url=None, image_urls=None,
            image_path=None, image_paths=None,
            post_kwargs=dict()
    ):
        _image_url = []
        _image_path = []

        if image_url is not None:
            _image_url.append(image_url)
        if image_urls is not None:
            _image_url.extend(image_urls)
        if image_path is not None:
            _image_path.append(image_path)
        if image_paths is not None:
            _image_path.extend(image_paths)

        images = []
        supported_mimes = {
            'image/jpeg': '.jpg',
            'image/png': '.png',
            'image/webp': '.webp',
        }

        for index, source in enumerate(_image_url, 1):
            response = requests.get(source, timeout=60)
            response.raise_for_status()

            mime = response.headers.get('Content-Type', '').split(';', 1)[0].lower()
            if mime not in supported_mimes:
                mime = 'image/jpeg'

            name = Path(urlsplit(source).path).name
            if not name or Path(name).suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
                name = f'image_{index}{supported_mimes[mime]}'
            images.append((name, response.content, mime))

        for source in _image_path:
            path = Path(source)
            mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                    '.png': 'image/png', '.webp': 'image/webp'}.get(path.suffix.lower())
            if mime is None:
                raise ValueError(f'Unsupported image format: {path.suffix}')
            # Explicit MIME prevents .webp being sent as application/octet-stream.
            images.append((path.name, path.read_bytes(), mime))

        post_kwargs.update(
            model=self.model,
            prompt=prompt,
            image=images,
        )

        return post_kwargs

    def run(self, **post_kwargs):
        return self.client.images.edit(**post_kwargs)

    def collect(self, post_kwargs, post_result, t1, t2):
        usage = getattr(post_result, 'usage', None)
        usages = configs.ConfigObjParse.collapse_dict(post_result.usage.dict()) if usage else {}

        first = post_result.data[0] if getattr(post_result, 'data', None) else None
        content = (getattr(first, 'url', '') or '') if first else ''
        revised_prompt = getattr(first, 'revised_prompt', '') if first else ''

        return dict(
            model=self.model,
            inputs=dict(
                prompt=post_kwargs['prompt'],
                images=[image[0] for image in post_kwargs['image']],
            ),
            outputs=dict(
                content=content,
                revised_prompt=revised_prompt,
            ),
            usages=usages,
            duration=t2 - t1
        )

    def request(
            self, prompt=None,
            image_url=None, image_urls=None,
            image_path=None, image_paths=None,
            **post_kwargs
    ):
        t1 = time.time()
        post_kwargs = self.make_post_kwargs(
            prompt=prompt,
            image_url=image_url, image_urls=image_urls,
            image_path=image_path, image_paths=image_paths,
            post_kwargs=post_kwargs
        )
        post_result = self.run(**post_kwargs)
        t2 = time.time()

        collection = self.collect(post_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=post_result.data
        )


class VolcengineClient(BaseClient):
    """
    Usages:
        class Model(ChatClient, VolcengineClient)
    """
    client_kwargs = dict(
        api_key=os.getenv('VOL_API_KEY'),
        base_url=os.getenv('VOL_BASE_URL', "https://ark.cn-beijing.volces.com/api/v3"),
    )

    multimodal_protocol = 'vol'


class BailianClient(BaseClient):
    """
    Usages:
        class Model(ChatClient, BailianClient)
    """
    client_kwargs = dict(
        api_key=os.getenv('ALI_API_KEY'),
        base_url=os.getenv('ALI_BASE_URL'),
    )

    multimodal_protocol = 'qwen'
