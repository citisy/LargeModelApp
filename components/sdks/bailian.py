from workflows import exceptions, skeletons, callbacks
from pathlib import Path
from utils import converter, os_lib, configs
import os
import requests
import time


class ImageGenerateClient(skeletons.RetryModule):
    model: str
    client_kwargs: dict = {}

    max_input_length = None

    err_type = (ConnectionError, exceptions.LLMParseException)

    @property
    def client(self):
        import dashscope  # pip install dashscope
        from dashscope import MultiModalConversation  # pip install dashscope

        dashscope.base_http_api_url = self.client_kwargs.get('base_url')
        return MultiModalConversation

    def make_post_kwargs(self, prompt=None, image_path=None, image_paths=None, post_kwargs=dict()):
        content = []

        if prompt is not None:
            content.append({"text": prompt})

        _image_path = []

        if image_path is not None:
            _image_path.append(image_path)
        if image_paths is not None:
            _image_path.extend(image_paths)

        for image_path in _image_path:
            base64_image = converter.DataConvert.bytes_to_base64(os_lib.loader.load_bytes(image_path))
            mime_type = Path(image_path).suffix[1:]
            content.append({"image": f"data:image/{mime_type};base64,{base64_image}"})

        messages = [
            {
                "role": "user",
                "content": content
            }
        ]

        post_kwargs.update(
            api_key=self.client_kwargs.get("api_key"),
            model=self.model,
            messages=messages,
        )

        return post_kwargs

    def run(self, **post_kwargs):
        post_result = self.client.call(**post_kwargs)
        if post_result.status_code != 200:
            raise exceptions.LLMProcessException(message=f"{post_result.status_code} - {post_result.message}")
        return post_result

    def collect(self, post_kwargs, post_result, t1, t2):
        usages = configs.ConfigObjParse.collapse_dict(post_result.usage)
        content = post_result.output.choices[0].message.content

        return dict(
            model=self.model,
            inputs=post_kwargs['messages'],
            outputs=dict(
                content=content,
            ),
            usages=usages,
            duration=t2 - t1
        )

    def request(
            self, prompt=None, image_path=None, image_paths=None,
            **post_kwargs
    ):
        t1 = time.time()
        post_kwargs = self.make_post_kwargs(prompt=prompt, image_path=image_path, image_paths=image_paths, post_kwargs=post_kwargs)
        post_result = self.run(**post_kwargs)
        t2 = time.time()

        collection = self.collect(post_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=collection['outputs']['content']
        )


class VideoGenerateClient(skeletons.RetryModule):
    """Client for Bailian/DashScope Wan video generation models.

    ``VideoSynthesis.call`` submits the asynchronous task and polls it until the
    task reaches a terminal state, so :meth:`request` returns the final video
    URL rather than a task handle.
    docs: https://docs.bailian.console.aliyun.com/zh/model-studio/wan3-video-generation-api-reference
    """

    model: str
    client_kwargs: dict = {}

    err_type = (ConnectionError, exceptions.LLMParseException)

    @property
    def client(self):
        from dashscope import VideoSynthesis  # pip install dashscope>=1.26.2.1
        return VideoSynthesis

    def make_post_kwargs(
            self, prompt=None,
            first_frame_url=None, first_frame_path=None,
            last_frame_url=None, last_frame_path=None,
            reference_image_url=None, reference_image_path=None,
            reference_image_urls=None, reference_image_paths=None,
            reference_video_url=None, reference_video_path=None,
            reference_video_urls=None, reference_video_paths=None,
            reference_audio_url=None, reference_audio_path=None,
            reference_audio_urls=None, reference_audio_paths=None,
            file_url=None, file_path=None,
            link_url=None,
            post_kwargs=None
    ):
        """Build arguments accepted by ``dashscope.VideoSynthesis.call``.

        Reference media accept single and multiple URL/path inputs. First/last
        frames and files accept one URL or local path; links accept one public
        URL. Local paths are validated here and uploaded by DashScope.
        """
        kwargs = dict(self.client_kwargs)
        if post_kwargs:
            kwargs.update(post_kwargs)

        media = []

        def as_list(value):
            if value is None:
                return []
            if isinstance(value, (str, Path)):
                return [value]
            return list(value)

        def add_media(media_type, url=None, path=None, urls=None, paths=None,
                      max_count=None):
            sources = [(value, False) for value in as_list(url)]
            sources += [(value, True) for value in as_list(path)]
            sources += [(value, False) for value in as_list(urls)]
            sources += [(value, True) for value in as_list(paths)]

            if max_count is not None and len(sources) > max_count:
                raise ValueError(
                    f'`{media_type}` accepts at most {max_count} input(s), '
                    f'got {len(sources)}.'
                )

            for source, is_path in sources:
                if is_path:
                    source = Path(source).expanduser()
                    if not source.is_file():
                        raise FileNotFoundError(f'Media file not found: {source}')
                    source = source.resolve()
                media.append({'type': media_type, 'url': str(source)})

        add_media('first_frame', first_frame_url, first_frame_path, max_count=1)
        add_media('last_frame', last_frame_url, last_frame_path, max_count=1)
        add_media('reference_image', reference_image_url, reference_image_path,
                  reference_image_urls, reference_image_paths, max_count=10)
        add_media('reference_video', reference_video_url, reference_video_path,
                  reference_video_urls, reference_video_paths, max_count=5)
        add_media('reference_audio', reference_audio_url, reference_audio_path,
                  reference_audio_urls, reference_audio_paths, max_count=5)
        add_media('file', file_url, file_path, max_count=1)
        add_media('link', link_url, max_count=1)

        media_types = {item['type'] for item in media}
        frame_types = {'first_frame', 'last_frame'}
        reference_types = {
            'reference_image', 'reference_video', 'reference_audio', 'file', 'link'
        }
        if media_types & frame_types and media_types & reference_types:
            raise ValueError(
                '`first_frame`/`last_frame` cannot be combined with reference '
                'media, `file`, or `link`.'
            )
        if 'last_frame' in media_types and 'first_frame' not in media_types:
            raise ValueError('`last_frame` requires `first_frame`.')
        if {'file', 'link'} <= media_types:
            raise ValueError('`file` and `link` cannot be used together.')
        if len(media) > 20:
            raise ValueError(f'Wan 3.0 accepts at most 20 media inputs, got {len(media)}.')

        if media_types & {'file', 'link'}:
            if kwargs.get('prompt_extend') is False:
                raise ValueError('`prompt_extend` must be true when using `file` or `link`.')
            kwargs.setdefault('prompt_extend', True)

        kwargs['model'] = self.model
        if prompt is not None:
            kwargs['prompt'] = prompt
        if media:
            kwargs['media'] = media

        if prompt is None and not media:
            raise ValueError('At least one of `prompt` or a media argument is required.')
        return kwargs

    def run(self, **post_kwargs):
        post_result = self.client.call(**post_kwargs)
        status_code = getattr(post_result, 'status_code', None)
        if status_code != 200:
            code = getattr(post_result, 'code', None)
            message = getattr(post_result, 'message', None)
            raise exceptions.LLMProcessException(
                message=f'Bailian video generation failed ({status_code}, {code}): {message}'
            )
        if post_result.output.task_status == 'FAILED':
            raise exceptions.LLMProcessException(
                message=f'Bailian video generation failed: {post_result.output.message}'
            )
        return post_result

    @staticmethod
    def _get(value, key, default=None):
        if value is None:
            return default
        if isinstance(value, dict):
            return value.get(key, default)
        return getattr(value, key, default)

    def collect(self, post_kwargs, post_result, t1, t2):
        output = self._get(post_result, 'output', {})
        video_url = self._get(output, 'video_url', '')
        usage = post_result.usage
        usages = {
            usage['SR']: {
                'video_count': usage['video_count'],
                'duration': usage['duration'],
                'output_video_duration': usage['output_video_duration'],
                'input_video_duration': usage['input_video_duration'],
            }
        }
        usages = configs.ConfigObjParse.collapse_dict(usages)

        return dict(
            model=self.model,
            inputs=dict(
                prompt=post_kwargs.get('prompt'),
                media=post_kwargs.get('media', []),
            ),
            outputs=dict(
                content=video_url,
            ),
            usages=usages,
            duration=t2 - t1,
        )

    def request(
            self, prompt=None,
            first_frame_url=None, first_frame_path=None,
            last_frame_url=None, last_frame_path=None,
            reference_image_url=None, reference_image_path=None,
            reference_image_urls=None, reference_image_paths=None,
            reference_video_url=None, reference_video_path=None,
            reference_video_urls=None, reference_video_paths=None,
            reference_audio_url=None, reference_audio_path=None,
            reference_audio_urls=None, reference_audio_paths=None,
            file_url=None, file_path=None,
            link_url=None,
            **post_kwargs
    ):
        t1 = time.time()
        request_kwargs = self.make_post_kwargs(
            prompt=prompt,
            first_frame_url=first_frame_url, first_frame_path=first_frame_path,
            last_frame_url=last_frame_url, last_frame_path=last_frame_path,
            reference_image_url=reference_image_url, reference_image_path=reference_image_path,
            reference_image_urls=reference_image_urls, reference_image_paths=reference_image_paths,
            reference_video_url=reference_video_url, reference_video_path=reference_video_path,
            reference_video_urls=reference_video_urls, reference_video_paths=reference_video_paths,
            reference_audio_url=reference_audio_url, reference_audio_path=reference_audio_path,
            reference_audio_urls=reference_audio_urls, reference_audio_paths=reference_audio_paths,
            file_url=file_url, file_path=file_path,
            link_url=link_url,
            post_kwargs=post_kwargs,
        )
        post_result = self.run(**request_kwargs)
        t2 = time.time()

        collection = self.collect(request_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=collection['outputs']['content'],
        )


class AudioGenerateClient(skeletons.RetryModule):
    """
    docs: https://docs.bailian.console.aliyun.com/zh/model-studio/audio-generation-api
    """

    model: str
    client_kwargs: dict = {}

    err_type = (
        ConnectionError,
        requests.ConnectionError,
        requests.Timeout,
        exceptions.LLMParseException,
    )

    @property
    def client(self):
        return requests

    @staticmethod
    def _as_list(value):
        if value is None:
            return []
        if isinstance(value, (str, Path)):
            return [value]
        return list(value)

    @staticmethod
    def _audio_data(path):
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'Reference audio file not found: {path}')

        mime_type = {
            '.wav': 'audio/wav',
            '.mp3': 'audio/mpeg',
            '.ogg': 'audio/ogg',
            '.opus': 'audio/ogg',
        }.get(path.suffix.lower())
        if mime_type is None:
            raise ValueError(f'Unsupported reference audio format: {path.suffix}')

        base64_audio = converter.DataConvert.bytes_to_base64(
            os_lib.loader.load_bytes(path)
        )
        return f'data:{mime_type};base64,{base64_audio}'

    def make_post_kwargs(
            self, text_prompt=None,
            reference_audio_url=None, reference_audio_path=None,
            reference_audio_urls=None, reference_audio_paths=None,
            post_kwargs=None
    ):
        if not isinstance(text_prompt, str) or not text_prompt.strip():
            raise ValueError('`text_prompt` must be a non-empty string.')
        if len(text_prompt) > 3000:
            raise ValueError('`text_prompt` must not exceed 3000 characters.')

        references = []
        urls = self._as_list(reference_audio_url)
        urls += self._as_list(reference_audio_urls)
        paths = self._as_list(reference_audio_path)
        paths += self._as_list(reference_audio_paths)

        references.extend({'audio_url': str(url)} for url in urls)
        references.extend({'audio_data': self._audio_data(path)} for path in paths)
        if len(references) > 3:
            raise ValueError(f'At most 3 reference audio clips are supported, got {len(references)}.')

        input_data = dict(post_kwargs or {})
        input_data['text_prompt'] = text_prompt
        if references:
            input_data['references'] = references

        return {'model': self.model, 'input': input_data}

    def _endpoint(self):
        endpoint = self.client_kwargs.get('endpoint')
        if endpoint:
            return endpoint

        base_url = self.client_kwargs.get('base_url')
        if base_url:
            base_url = base_url.rstrip('/')
            endpoint_path = '/api/v1/services/audio/tts/SpeechSynthesizer'
            if base_url.endswith(endpoint_path):
                return base_url
            for suffix in ('/compatible-mode/v1', '/api/v1'):
                if base_url.endswith(suffix):
                    base_url = base_url[:-len(suffix)]
                    break
            return f'{base_url}{endpoint_path}'

        workspace_id = (
                self.client_kwargs.get('workspace_id')
                or self.client_kwargs.get('workspace')
                or os.getenv('SFM_WORKSPACE_ID')
        )
        if not workspace_id:
            raise ValueError(
                'Configure `endpoint`, `base_url`, `workspace_id`, or the '
                '`SFM_WORKSPACE_ID` environment variable.'
            )

        region = self.client_kwargs.get('region', 'cn-beijing')
        return (
            f'https://{workspace_id}.{region}.maas.aliyuncs.com'
            '/api/v1/services/audio/tts/SpeechSynthesizer'
        )

    def run(self, **post_kwargs):
        api_key = self.client_kwargs.get('api_key') or os.getenv('DASHSCOPE_API_KEY')
        if not api_key:
            raise ValueError(
                'Configure `api_key` or the `DASHSCOPE_API_KEY` environment variable.'
            )

        response = self.client.post(
            self._endpoint(),
            headers={
                'Authorization': f'Bearer {api_key}',
                'Content-Type': 'application/json',
            },
            json=post_kwargs,
            timeout=self.client_kwargs.get('timeout', 300),
        )
        try:
            result = response.json()
        except ValueError as e:
            raise exceptions.LLMParseException(
                llm_result=response.text,
                reason='Bailian audio generation returned invalid JSON.'
            ) from e

        if not response.ok or result.get('code'):
            raise exceptions.LLMProcessException(
                message=(
                    f'Bailian audio generation failed '
                    f'({response.status_code}, {result.get("code")}): '
                    f'{result.get("message")}'
                )
            )
        return result

    def collect(self, post_kwargs, post_result, t1, t2):
        output = post_result.get('output') or {}
        audio = output.get('audio') or {}
        usages = configs.ConfigObjParse.collapse_dict(post_result['usage'])

        return dict(
            model=self.model,
            inputs=dict(
                text_prompt=post_kwargs['input']['text_prompt'],
                references=post_kwargs['input'].get('references', []),
            ),
            outputs=dict(
                content=audio.get('url', ''),
                audio=audio,
                finish_reason=output.get('finish_reason'),
                request_id=post_result.get('request_id'),
            ),
            usages=usages,
            duration=t2 - t1,
        )

    def request(
            self, text_prompt=None,
            reference_audio_url=None, reference_audio_path=None,
            reference_audio_urls=None, reference_audio_paths=None,
            **post_kwargs
    ):
        t1 = time.time()
        request_kwargs = self.make_post_kwargs(
            text_prompt=text_prompt,
            reference_audio_url=reference_audio_url,
            reference_audio_path=reference_audio_path,
            reference_audio_urls=reference_audio_urls,
            reference_audio_paths=reference_audio_paths,
            post_kwargs=post_kwargs,
        )
        post_result = self.run(**request_kwargs)
        t2 = time.time()

        collection = self.collect(request_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=collection['outputs']['content'],
        )


class DecisionClient(skeletons.RetryModule):
    """Client for Bailian's TypeSafe System One decision model."""

    model: str
    client_kwargs: dict = {}

    err_type = (ConnectionError, exceptions.LLMParseException)

    @property
    def client(self):
        from dashscope import Client  # pip install dashscope>=2.0.1
        return Client(
            **self.client_kwargs
        )

    @staticmethod
    def _dump(value):
        if hasattr(value, 'model_dump'):
            return value.model_dump(exclude_none=True)
        return value

    def make_post_kwargs(self, state=None, questions=None, post_kwargs=None):
        if not isinstance(state, (str, dict, list)):
            raise TypeError('`state` must be a string, dict, or list.')
        if not isinstance(questions, dict) or not questions:
            raise ValueError('`questions` must be a non-empty dict.')
        if len(questions) > 16:
            raise ValueError(f'At most 16 questions are supported, got {len(questions)}.')

        for question_id, raw_question in questions.items():
            if not isinstance(question_id, str) or not question_id:
                raise ValueError('Every question id must be a non-empty string.')

            question = self._dump(raw_question)
            if not isinstance(question, dict):
                raise TypeError(f'Question `{question_id}` must be a dict or question model.')

            question_type = question.get('type')
            if question_type not in {'choice', 'noul', 'score'}:
                raise ValueError(
                    f'Question `{question_id}` has unsupported type: {question_type!r}.'
                )

            instructions = question.get('instructions')
            if instructions is not None and not isinstance(instructions, str):
                raise TypeError(f'Question `{question_id}` instructions must be a string.')

            criteria = question.get('criteria')
            if question_type == 'choice':
                if not isinstance(criteria, dict) or not 1 <= len(criteria) <= 255:
                    raise ValueError(
                        f'Choice question `{question_id}` requires 1 to 255 criteria.'
                    )
            elif question_type == 'score':
                if not isinstance(criteria, (list, tuple)) or not 2 <= len(criteria) <= 255:
                    raise ValueError(
                        f'Score question `{question_id}` requires 2 to 255 levels.'
                    )
            elif criteria is not None and not isinstance(criteria, dict):
                raise TypeError(f'Noul question `{question_id}` criteria must be a dict.')

        kwargs = dict(post_kwargs or {})
        kwargs.update(model=self.model, state=state, questions=questions)
        return kwargs

    def run(self, **post_kwargs):
        post_result = self.client.decision.create(**post_kwargs)
        if getattr(post_result, 'is_error', False):
            status_code = getattr(post_result, 'status_code', None)
            code = getattr(post_result, 'code', None)
            message = getattr(post_result, 'message', None)
            raise exceptions.LLMProcessException(
                message=f'Bailian decision failed ({status_code}, {code}): {message}'
            )
        return post_result

    def collect(self, post_kwargs, post_result, t1, t2):
        answers = {
            question_id: self._dump(answer)
            for question_id, answer in (getattr(post_result, 'answers', {}) or {}).items()
        }
        usages = configs.ConfigObjParse.collapse_dict(post_result.usage)

        return dict(
            model=getattr(post_result, 'model', None) or self.model,
            inputs=dict(
                state=post_kwargs['state'],
                questions={
                    question_id: self._dump(question)
                    for question_id, question in post_kwargs['questions'].items()
                },
            ),
            outputs=dict(
                content=answers,
                answers=answers,
                latency_ms=getattr(post_result, 'latency_ms', None),
                request_id=getattr(post_result, 'request_id', None),
            ),
            usages=usages,
            duration=t2 - t1,
        )

    def request(self, state=None, questions=None, **post_kwargs):
        t1 = time.time()
        request_kwargs = self.make_post_kwargs(
            state=state,
            questions=questions,
            post_kwargs=post_kwargs,
        )
        post_result = self.run(**request_kwargs)
        t2 = time.time()

        collection = self.collect(request_kwargs, post_result, t1, t2)
        return dict(
            post_result=post_result,
            collection=collection,
            content=collection['outputs']['content'],
        )
