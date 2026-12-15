import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv


parser = argparse.ArgumentParser()
parser.add_argument('-c', '--config', default='example.yml')
parser.add_argument('-e', '--env', default='.env')
args = parser.parse_args()

config_path = Path(args.config)
if not config_path.exists():
    config_path = Path('configs') / config_path
with config_path.open(encoding='utf-8') as config_file:
    config = yaml.safe_load(config_file)
global_config = config['Global']

for key, value in global_config.items():
    os.environ[key] = str(value)

env_path = Path(args.env)
if not env_path.exists():
    env_path = Path('configs') / env_path
load_dotenv(env_path)

# Some framework settings read the environment at import time, so load it first.
from components.api import create_app


app = create_app(config)

if __name__ == '__main__':
    import uvicorn

    uvicorn.run(app, host=global_config['host'], port=global_config['port'])
