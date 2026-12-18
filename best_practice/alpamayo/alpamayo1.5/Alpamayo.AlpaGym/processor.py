"""Fetch or check the eight public Qwen3-VL processor files used by the 1.5 adapter."""
import argparse
import hashlib
from pathlib import Path
import subprocess

REPO = 'Qwen/Qwen3-VL-8B-Instruct'
REV = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
HASHES = {
    'chat_template.json': '5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce',
    'config.json': '5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661',
    'merges.txt': '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3',
    'preprocessor_config.json': '27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516',
    'tokenizer.json': 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7',
    'tokenizer_config.json': 'c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399',
    'video_preprocessor_config.json': '7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13',
    'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
}


def prepare(root, download=False):
    if download:
        root.mkdir(parents=True, exist_ok=True)
    for name, sha in HASHES.items():
        file = root / name
        if download and not file.exists():
            data = subprocess.check_output(['curl', '--fail', '--silent', '--show-error',
                '--location', '--retry', '3', '--max-time', '300',
                f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'])
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f'Unexpected download for {name}')
            with file.open('xb') as f:
                f.write(data)
        if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
            raise ValueError(f'Processor hash mismatch for {name}')
    print('Verified Qwen3-VL-8B processor', REV)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    prepare(args.directory, download=not args.check_only)
