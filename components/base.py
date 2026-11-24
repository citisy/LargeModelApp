import json

from workflows import exceptions, skeletons
from . import db, _callbacks, template


class BaseLogPipeline(skeletons.Pipeline):
    err_response = template.BaseErrResponse

    def __init__(self, *modules, **kwargs):
        super().__init__(
            *modules,
            **kwargs
        )
        self.ignore_errors = True
        self.callback_wrapper.register_success_callback(_callbacks.TimeLoggerCallback())
        self.callback_wrapper.register_failure_callback(_callbacks.StdErrCallback())
        self.callback_wrapper.parse_exception = self.parse_exception

    def parse_exception(self, e, obj, *args, task_id=None, **kwargs) -> dict:
        if isinstance(e, exceptions._BaseException):
            ret = self.err_response(
                task_id=task_id,
                code=e.code,
                message=e.message,
            ).dict()
        else:
            ret = self.err_response(
                task_id=task_id,
                code=500,
                message=f'{type(e).__name__}: {e}',
            ).dict()
        return ret


class BaseTaskPipeline(skeletons.Pipeline):
    def gen_kwargs(self, obj, **kwargs):
        kwargs.update({k: v for k, v in obj.items() if k != 'kwargs'})
        return kwargs

    def on_process_start(self, obj, task_id=None, **kwargs):
        self.logger.info(f'{self.name}[{task_id}] receive request!')
        return obj['kwargs']

    def on_process_end(self, obj, task_id=None, **kwargs):
        return dict(
            task_id=task_id,
            data=obj
        )


class BaseModelWithoutDb(BaseLogPipeline, BaseTaskPipeline):
    pass


class BaseModelWithMysqlDb(BaseLogPipeline, BaseTaskPipeline, db.MysqlDbModule):
    """
    Attention:
        there is no error db callback module, if required, pls register by yourself or register in the module of the pipeline
    """
    query_data_first = True

    def on_process_start(self, obj, task_id=None, **kwargs):
        self.logger.info(f'{self.name}[{task_id}] receive request!')
        if self.query_data_first:
            ret = self.cacher.get_one(task_id=task_id, convert_to_json=True)
            if ret:
                pass
            else:
                _id = self.cacher.cache_one(dict(task_id=task_id))
                ret['id'] = _id

        else:
            ret = {}

        ret['task_id'] = task_id
        ret.update(obj['kwargs'])
        obj['kwargs'] = ret
        return ret


class AsyncBaseLogSequential(skeletons.AsyncIterSequential):
    err_response = template.BaseErrResponse

    def __init__(self, *modules, **kwargs):
        super().__init__(
            *modules,
            iter_success_callbacks=[_callbacks.TimeLoggerCallback()],
            iter_failure_callbacks=[_callbacks.StdErrCallback()],
            **kwargs
        )
        self.ignore_iter_errors = True
        self.iter_callback_wrapper.parse_exception = self.parse_exception

    def parse_exception(self, e, obj, *args, task_id=None, **kwargs) -> str:
        if isinstance(e, exceptions._BaseException):
            ret = self.err_response(
                task_id=task_id,
                code=e.code,
                message=e.message,
            ).dict()
        else:
            ret = self.err_response(
                task_id=task_id,
                code=500,
                message=f'{type(e).__name__}: {e}',
            ).dict()
        ret = json.dumps(ret, ensure_ascii=False)
        return ret


class AsyncBaseTaskSequential(skeletons.AsyncIterSequential):
    def gen_kwargs(self, obj, **kwargs):
        kwargs.update({k: v for k, v in obj.items() if k != 'kwargs'})
        return kwargs

    def on_process_start(self, obj, task_id=None, **kwargs):
        self.logger.info(f'{self.name}[{task_id}] receive request!')
        return obj['kwargs']


class AsyncBaseModel(AsyncBaseLogSequential, AsyncBaseTaskSequential):
    pass
