if __name__ == '__main__':
    import argparse
    from pathlib import Path

    import uvicorn
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', default='example.yml')
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        config_path = Path('configs') / config_path
    with config_path.open(encoding='utf-8') as config_file:
        global_config = yaml.safe_load(config_file)['Global']

    uvicorn.run(
        'api_app:app',
        host=global_config['host'],
        port=global_config['port'],
        workers=global_config.get('num_process', 1),
    )
