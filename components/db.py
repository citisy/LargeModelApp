from utils import cacher, op_utils
from workflows import skeletons


class SqlDbModule(skeletons.Module):
    cacher_type: str = 'MySqlCacher'
    cacher_kwargs = {}
    sql_table: str = ''

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        import pymysql

        self.cacher: cacher.MySqlCacher = cacher.make_function_fn.get(self.cacher_type, 'FakeCacher')(
            table=self.sql_table,
            **self.cacher_kwargs
        )
        self.retry = op_utils.Retry(stdout_method=self.logger.info, count=3, wait=5)
        self.cacher.get_one = self.retry.add_try(err_type=pymysql.err.OperationalError)(self.cacher.get_one)
        self.cacher.cache_one = self.retry.add_try(err_type=pymysql.err.OperationalError)(self.cacher.cache_one)


class DoubleSqlDbModule(skeletons.Module):
    cacher_type: str = 'MySqlCacher'
    cacher_kwargs = {}
    sql_table1: str = ''
    sql_table2: str = ''

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        import pymysql

        self.cacher = cacher.DoubleMySqlCacher(
            cacher1_kwargs=dict(
                table=self.sql_table1
            ),
            cacher2_kwargs=dict(
                table=self.sql_table2
            )
        )
        self.retry = op_utils.Retry(stdout_method=self.logger.info, count=3, wait=5)
        self.cacher.get_one = self.retry.add_try(err_type=pymysql.err.OperationalError)(self.cacher.get_one)
        # self.cacher.cache_one = self.retry.add_try(err_type=pymysql.err.OperationalError)(self.cacher.cache_one)
