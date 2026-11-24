import os
import time

import requests

from workflows import skeletons, callbacks, exceptions
from . import db, template
from utils import op_utils, os_lib

make_function_fn = op_utils.RegisterTables()


@make_function_fn.add_register()
class TimeLoggerCallback(callbacks.TimeLoggerCallback):
    def __init__(self, **kwargs):
        fmt = '{module_name}[{task_id}] takes {time:.2f} s!'
        super().__init__(fmt=fmt, **kwargs)


@make_function_fn.add_register()
class TimeDbCacheCallback(callbacks.TimeLoggerCallback):
    cache_key: str
    db_filter_mapping = {'id': 'id'}  # (mysql_key, obj_key)

    def __init__(self, mysql_table, **kwargs):
        fmt = '{module_name}[{task_id}] takes {time:.2f} s!'
        super().__init__(fmt=fmt, **kwargs)
        self.cacher = db.MysqlDbModule(
            mysql_table=mysql_table
        ).cacher

    def on_process_end(self, obj, callback_status={}, **kwargs) -> None:
        st = callback_status[self.name]
        et = time.time()
        t = et - st
        update_obj = {
            self.cache_key: t
        }

        cacher_kwargs = dict(
            allow_duplicates=False
        )
        for k, v in self.db_filter_mapping.items():
            if v in obj:
                cacher_kwargs[k] = obj[v]
            elif 'data' in obj and v in obj['data']:
                cacher_kwargs[k] = obj['data'][v]

        self.cacher.cache_one(update_obj, **cacher_kwargs)


@make_function_fn.add_register()
class StdErrCallback(callbacks.StdErrCallback):
    def __init__(self, **kwargs):
        fmt = '{module_name}[{task_id}] encounters errors:\n{tb_info}'
        super().__init__(fmt=fmt, **kwargs)


class ProcessCallback(callbacks.Module):
    status_code_key: str = ''
    status_msg_key: str = ''

    global_cacher_keys: list = []

    @staticmethod
    def add_data(data: dict, keys: list, obj: dict):
        for k in keys:
            if k in obj and obj[k] is not None:
                data[k] = obj[k]


class ProcessSuccessCallback(ProcessCallback):
    start_cacher_keys: list = []
    end_cacher_keys: list = []

    processing_code: int = 100
    success_code: int = 200

    add_start_cacher = True
    add_end_cacher = True


class ProcessErrCallback(ProcessCallback):
    error_code: int = 500

    err_cacher_keys: list = []


class ProcessCallbackModule(skeletons.Module):
    add_success_callback = True
    add_err_callback = True

    status_code_key: str = ''
    status_msg_key: str = ''

    start_cacher_keys: list = []
    end_cacher_keys: list = []
    err_cacher_keys: list = []
    global_cacher_keys: list = []

    processing_code: int = 100
    success_code: int = 200
    error_code: int = 500

    add_start_cacher = True
    add_end_cacher = True

    success_callback_type: str
    err_callback_type: str

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        general_kwargs = dict(
            status_code_key=self.status_code_key,
            status_msg_key=self.status_msg_key,
            global_cacher_keys=self.global_cacher_keys,
        )
        general_kwargs.update(self.make_general_kwargs())

        if self.add_success_callback:
            self.callback_wrapper.register_success_callback(make_function_fn.get(self.success_callback_type)(
                start_cacher_keys=self.start_cacher_keys,
                end_cacher_keys=self.end_cacher_keys,
                processing_code=self.processing_code,
                success_code=self.success_code,
                add_start_cacher=self.add_start_cacher,
                add_end_cacher=self.add_end_cacher,
                **general_kwargs,
            ))
        if self.add_err_callback:
            self.callback_wrapper.register_failure_callback(make_function_fn.get(self.err_callback_type)(
                err_cacher_keys=self.err_cacher_keys,
                error_code=self.error_code,
            ))

    def make_general_kwargs(self) -> dict:
        raise NotImplementedError


@make_function_fn.add_register()
class UrlSuccessCallback(ProcessSuccessCallback):
    success_template = template.BaseSuccessResponse

    def on_process_start(
            self, obj,
            callback_url=None,
            **kwargs
    ) -> None:
        if not self.add_start_cacher:
            return

        if not callback_url:
            return

        data = dict()
        self.add_data(data, self.start_cacher_keys, obj)
        global_kwargs = dict()
        self.add_data(global_kwargs, self.global_cacher_keys, self.__dict__)
        self.add_data(global_kwargs, self.global_cacher_keys, kwargs)

        if self.status_code_key:
            data[self.status_code_key] = self.processing_code

        if self.status_msg_key:
            data[self.status_msg_key] = ''

        ret = self.success_template(
            data=data,
            **global_kwargs
        ).dict()

        r = requests.post(callback_url, json=ret)
        r.raise_for_status()

    def on_process_end(
            self, obj,
            callback_url=None,
            **kwargs
    ) -> None:
        if not self.add_end_cacher:
            return

        if not callback_url:
            return

        data = dict()
        self.add_data(data, self.end_cacher_keys, obj)
        global_kwargs = dict()
        self.add_data(global_kwargs, self.global_cacher_keys, self.__dict__)
        self.add_data(global_kwargs, self.global_cacher_keys, kwargs)

        if self.status_code_key:
            data[self.status_code_key] = self.success_code

        if self.status_msg_key:
            data[self.status_msg_key] = ''

        ret = self.success_template(
            data=data,
            **global_kwargs
        ).dict()

        r = requests.post(callback_url, json=ret)
        r.raise_for_status()


@make_function_fn.add_register()
class UrlErrCallback(ProcessErrCallback):
    err_response = template.BaseErrResponse

    def on_process(
            self, obj,
            e=None,
            callback_url=None,
            **kwargs
    ):
        if not callback_url:
            return

        data = dict()
        self.add_data(data, self.err_cacher_keys, obj)

        if isinstance(e, exceptions._BaseException):
            global_kwargs = {
                self.status_code_key: e.code,
                self.status_msg_key: e.message,
            }
        else:
            global_kwargs = {
                self.status_code_key: self.error_code,
                self.status_msg_key: '',
            }
        self.add_data(global_kwargs, self.global_cacher_keys, self.__dict__)
        self.add_data(global_kwargs, self.global_cacher_keys, kwargs)

        req = self.err_response(
            data=data,
            **global_kwargs
        ).dict()
        r = requests.post(callback_url, json=req)
        r.raise_for_status()
        return r


class UrlCallbackModule(ProcessCallbackModule):
    success_callback_type = 'UrlSuccessCallback'
    err_callback_type = 'UrlErrCallback'

    def make_general_kwargs(self):
        return dict(
            status_code_key=self.status_code_key,
            status_msg_key=self.status_msg_key,
            global_cacher_keys=self.global_cacher_keys,
        )


class UrlCallbackPipeline(skeletons.Pipeline, UrlCallbackModule):
    pass


@make_function_fn.add_register()
class SqlCallback(ProcessCallback):
    cacher_type: str = 'MySqlCacher'

    cacher_kwargs = dict(
        host=os.getenv('MYSQL_HOST', '127.0.0.1'),
        port=int(os.getenv('MYSQL_PORT', '3306')),
        user=os.getenv('MYSQL_USER', ''),
        pwd=os.getenv('MYSQL_PWD', ''),
        db=os.getenv('MYSQL_DB', ''),
    )
    sql_table: str = ''

    filter_mapping: dict = {'id': 'id'}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cacher = os_lib.make_function_fn.get(self.cacher_type, 'FakeCacher')(
            table=self.sql_table,
            **self.cacher_kwargs
        )


@make_function_fn.add_register()
class SqlSuccessCallback(SqlCallback, ProcessSuccessCallback):
    allow_duplicates = False

    def on_process_start(self, obj, callback_status={}, **kwargs) -> None:
        if not self.add_start_cacher:
            return
        data = dict()

        if self.status_code_key:
            data[self.status_code_key] = self.processing_code

        if self.status_msg_key:
            data[self.status_msg_key] = ''

        self.add_data(data, self.start_cacher_keys, obj)
        self.add_data(data, self.global_cacher_keys, self.__dict__)
        self.add_data(data, self.global_cacher_keys, kwargs)

        cache_kwargs = dict(
            allow_duplicates=self.allow_duplicates
        )
        for database_key, obj_key in self.filter_mapping.items():
            if obj_key in obj:
                cache_kwargs[database_key] = obj[obj_key]

        if data:
            last_id = self.cacher.cache_one(data, **cache_kwargs)

            if not self.allow_duplicates:
                for database_key, obj_key in self.filter_mapping.items():
                    if obj_key not in obj:
                        assert len(self.filter_mapping) == 1, 'filter_mapping must have only one key-value pair when allow_duplicates=False and filter_key not in obj'
                        # let filter_key be the pri_key, and set to last_id
                        callback_status.setdefault(self.name, {})[obj_key] = last_id

    def on_process_end(self, obj, callback_status={}, **kwargs) -> None:
        if not self.add_end_cacher:
            return

        data = dict()

        if self.status_code_key:
            data[self.status_code_key] = self.success_code

        self.add_data(data, self.end_cacher_keys, obj)
        if self.allow_duplicates:
            self.add_data(data, self.global_cacher_keys, self.__dict__)
            self.add_data(data, self.global_cacher_keys, kwargs)

        cache_kwargs = dict(
            allow_duplicates=self.allow_duplicates
        )
        for database_key, obj_key in self.filter_mapping.items():
            if obj_key in obj:
                cache_kwargs[database_key] = obj[obj_key]
            elif obj_key in callback_status.get(self.name, {}):
                cache_kwargs[database_key] = callback_status[self.name][obj_key]
            elif obj_key in kwargs:
                cache_kwargs[database_key] = kwargs[obj_key]

        if data:
            self.cacher.cache_one(data, **cache_kwargs)


@make_function_fn.add_register()
class SqlErrCallback(SqlCallback, ProcessErrCallback):
    def on_process(
            self,
            obj, parse_obj=None, e=None,
            callback_status={},
            **kwargs
    ) -> None:
        data = {}

        if self.status_msg_key:
            if isinstance(parse_obj, dict):
                error_msg = parse_obj.get('message', str(e))
            elif hasattr(parse_obj, 'message'):
                error_msg = parse_obj.message
            else:
                error_msg = f'{type(e).__name__}: {e}'

            data[self.status_msg_key] = error_msg

        if self.status_code_key:
            if isinstance(parse_obj, exceptions._BaseException):
                data[self.status_code_key] = parse_obj.code
            else:
                data[self.status_code_key] = self.error_code

        self.add_data(data, self.err_cacher_keys, obj)
        self.add_data(data, self.global_cacher_keys, self.__dict__)
        self.add_data(data, self.global_cacher_keys, kwargs)

        cache_kwargs = dict(
            allow_duplicates=False
        )
        for database_key, obj_key in self.filter_mapping.items():
            if obj_key in obj:
                cache_kwargs[database_key] = obj[obj_key]
            elif obj_key in callback_status.get(self.name, {}):
                cache_kwargs[database_key] = callback_status[self.name][obj_key]
            elif obj_key in kwargs:
                cache_kwargs[database_key] = kwargs[obj_key]

        if data:
            self.cacher.cache_one(data, **cache_kwargs)


class SqlCallbackModule(ProcessCallbackModule):
    success_callback_type = 'SqlSuccessCallback'
    err_callback_type = 'SqlErrCallback'

    cacher_type: str = 'MySqlCacher'

    cacher_kwargs = dict()
    sql_table: str = ''

    filter_mapping: dict = {'id': 'id'}

    allow_duplicates = False

    def make_general_kwargs(self) -> dict:
        return dict(
            cacher_type=self.cacher_type,
            sql_table=self.sql_table,
            filter_mapping=self.filter_mapping,
            allow_duplicates=self.allow_duplicates,
            cacher_kwargs=self.cacher_kwargs
        )

    def gen_kwargs(self, obj, **kwargs):
        kwargs = super().gen_kwargs(obj, **kwargs)
        kwargs['callback_status']['SqlErrCallback'] = kwargs['callback_status']['SqlSuccessCallback']
        return kwargs


class SqlCallbackPipeline(skeletons.Pipeline, SqlCallbackModule):
    pass
