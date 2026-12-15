import unittest
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from components.api import create_app


class ServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = Path(__file__).resolve().parents[1] / 'configs' / 'example.yml'
        with config_path.open(encoding='utf-8') as config_file:
            config = yaml.safe_load(config_file)
        # Test the synchronous contract offline without starting unnecessary background threads.
        config['Api']['/example']['/process']['add_async'] = False
        cls.client = TestClient(create_app(config))

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_process(self):
        response = self.client.post('/example/process/sync', json={
            'task_id': 'demo-001',
            'kwargs': {'text': '  sample   text  '},
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            'task_id': 'demo-001',
            'code': 200,
            'message': 'success',
            'data': {'text': 'sample text', 'length': 11},
        })

    def test_invalid_input(self):
        for business_input in ({}, {'text': 123}, {'text': ''}, {'text': 'ok', 'extra': 1}):
            with self.subTest(business_input=business_input):
                response = self.client.post('/example/process/sync', json={'kwargs': business_input})
                self.assertEqual(response.status_code, 422)

    def test_route_suffix(self):
        response = self.client.post('/example/process', json={'kwargs': {'text': 'ok'}})
        self.assertEqual(response.status_code, 404)


if __name__ == '__main__':
    unittest.main()
