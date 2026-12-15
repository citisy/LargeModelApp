from pydantic import BaseModel, ConfigDict, Field

from components import base, template
from workflows import skeletons


class Req(BaseModel):
    model_config = ConfigDict(extra='forbid')

    text: str = Field(min_length=1, strict=True)


class Request(template.BaseRequest):
    kwargs: Req


class Res(BaseModel):
    text: str
    length: int


class Response(template.BaseSuccessResponse):
    data: Res


class SubmitRes(BaseModel):
    state: str
    wait_queue: int


class AsyncResponse(template.BaseSuccessResponse):
    data: SubmitRes


class ProcessText(skeletons.Module):
    def on_process(self, obj, **kwargs):
        text = obj['text']

        # Example rule: collapse consecutive whitespace and count the resulting characters.
        text = ' '.join(text.split())
        length = len(text)

        obj.update(text=text, length=length)
        return obj


class Model(base.BaseModelWithoutDb):
    name = 'Text normalization'

    def __init__(self, cfgs=None, **kwargs):
        super().__init__(ProcessText(), **kwargs)
