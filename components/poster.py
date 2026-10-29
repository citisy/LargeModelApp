import os

import oss2

from utils import os_lib, converter
from workflows import skeletons


class CacheImageToFile(skeletons.Module):
    """保存图片到本地"""
    save_dir: str

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cacher = os_lib.FileCacher(cache_dir=self.save_dir, verbose=False)

    def on_process(self, obj, task_id=None, counter=0, **kwargs):
        batch_rets = obj['batch_rets']
        images_str = batch_rets['images_str']
        images = [converter.DataConvert.base64_to_image(image) for image in images_str]
        file_names = [f'{task_id}/{i + counter}.png' for i in range(len(images))]
        file_paths = self.cacher.cache_batch(images, file_names=file_names)
        file_paths = [f'{self.save_dir}/{fp}' for fp in file_paths]
        batch_rets.update(file_paths=file_paths)
        return obj


class CacheToOss(skeletons.RetryModule):
    retry_wait = 5

    access_key_id = os.getenv('OSS_ACCESS_KEY_ID', '')
    access_key_secret = os.getenv('OSS_ACCESS_KEY_SECRET', '')

    endpoint = os.getenv('OSS_ENDPOINT', '')
    bucket_name = os.getenv('OSS_BUCKET_NAME', '')

    expires = 60 * 60 * 24 * 10000

    @property
    def bucket(self):
        auth = oss2.Auth(
            self.access_key_id,
            self.access_key_secret,
        )
        bucket = oss2.Bucket(
            auth,
            self.endpoint,
            self.bucket_name,
        )
        return bucket


    def upload_file(self, oss_path, local_file_path):
        bucket = self.bucket
        r = bucket.put_object_from_file(
            oss_path, local_file_path
        )

        file_url = bucket.sign_url(
            "GET", oss_path, self.expires, slash_safe=True
        )

        return {
            "request_id": r.request_id,
            "file_url": file_url,
        }

    def upload_bytes(self, oss_path, buffer):
        bucket = self.bucket
        r = bucket.put_object(
            oss_path,
            buffer,
        )

        file_url = bucket.sign_url(
            "GET", oss_path, self.expires, slash_safe=True
        )

        return {
            "request_id": r.request_id,
            "file_url": file_url,
        }
