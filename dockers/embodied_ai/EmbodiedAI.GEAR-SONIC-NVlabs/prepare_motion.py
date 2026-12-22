#!/usr/bin/env python3
"""Run the pinned official BONES-SEED converter/filter with strict completeness checks."""
import argparse
import ast
import importlib.util
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

from setup_runtime import digest, exclusive_json, real_directory


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def filter_defaults(path):
    matches = []
    for call in ast.walk(ast.parse(path.read_text())):
        if isinstance(call, ast.Call) and call.args and isinstance(call.args[0], ast.Constant):
            if call.args[0].value == '--filter-keywords':
                matches.extend(ast.literal_eval(k.value) for k in call.keywords if k.arg == 'default')
    if len(matches) != 1 or not isinstance(matches[0], list) or not all(isinstance(v, str) for v in matches[0]):
        raise RuntimeError('Unknown pinned upstream default filter declaration')
    return matches[0]


def manifest(root, suffix):
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise RuntimeError(f'Linked motion input/output is not accepted: {path}')
        if path.is_file() and (suffix is None or path.suffix == suffix):
            result[str(path.relative_to(root))] = digest(path)
    if not result:
        raise RuntimeError(f'No {suffix} files below {root}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--fps-source', required=True, type=int)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    root = real_directory(args.root)
    data = real_directory(args.data_dir, Path('/cpfs/datasets'))
    if args.fps_source != 120 or args.workers < 1:
        raise RuntimeError('This recipe uses the documented BONES-SEED 120-to-30 FPS conversion')
    assets = json.loads((data / 'assets.json').read_text())
    actual = {folder + '/' + name: value for folder in ('raw', 'smpl')
              for name, value in manifest(data / folder, None).items()}
    if actual != assets['extracted_sha256']:
        raise RuntimeError('Extracted asset contents or complete file sets changed')
    csv = data / 'raw/g1/csv'
    inputs = manifest(csv, '.csv')
    converted = data / 'motion_lib_bones_seed/robot'
    filtered = data / 'motion_lib_bones_seed/robot_filtered'
    if converted.exists() or filtered.exists() or (data / 'motion-status.json').exists():
        raise RuntimeError('Motion outputs must be new; never skip old converted files')
    source = root / 'runtime/sources/gr00t_wbc'
    sys.path.insert(0, str(source))
    os.chdir(source)  # The official converter resolves robot assets relative to the checkout.
    scripts = source / 'gear_sonic/data_process'
    converter_path = scripts / 'convert_soma_csv_to_motion_lib.py'
    filter_path = scripts / 'filter_and_copy_bones_data.py'
    converter = load('recipe_motion_converter', converter_path)
    filtering = load('recipe_motion_filter', filter_path)
    sessions = sorted({(csv / name).parent for name in inputs})
    if any(path.parent != csv for path in sessions):
        raise RuntimeError('Expected one flat CSV directory per session')
    converted.mkdir(parents=True)
    tasks = [(str(path), path.name, str(converted), 30, args.fps_source) for path in sessions]
    with Pool(processes=args.workers) as pool:
        results = list(pool.imap(converter.process_session_csvs, tasks))
    expected = len(inputs)
    if sum(row[2] for row in results) != 0 or sum(row[1] for row in results) != expected or sum(row[3] for row in results) != expected:
        raise RuntimeError(f'Incomplete motion conversion: {results}')
    converted_files = manifest(converted, '.pkl')
    if len(converted_files) != expected:
        raise RuntimeError('Converted file count mismatch')
    keywords = filter_defaults(filter_path)
    selected = {}
    for relative in converted_files:
        path = converted / relative
        check_name = path.parent.name + '/' + path.name
        if path.name != 'metadata.pkl' and filtering.should_filter_out(check_name, keywords):
            continue
        destination = path.relative_to(converted).parts[0] + '/' + path.name
        if destination in selected:
            raise RuntimeError(f'Upstream flattening would overwrite {destination}')
        selected[destination] = converted_files[relative]
    if not selected:
        raise RuntimeError('Default filter selected no motions')
    if not filtering.copy_filtered_bones_data(converted, filtered, keywords, workers=args.workers):
        raise RuntimeError('Official motion filter failed')
    output = manifest(filtered, '.pkl')
    if output != selected:
        raise RuntimeError('Filtered motion identities differ from the default-rule selection')
    exclusive_json(data / 'motion-status.json', {'ready': True, 'fps_source': 120, 'fps_target': 30,
        'historical_fps_equivalence_verified': False, 'asset_lock_sha256': assets['lock_sha256'],
        'converter_sha256': digest(converter_path), 'filter_sha256': digest(filter_path),
        'filter_keywords': keywords, 'input_csv_sha256': inputs, 'converted_sha256': converted_files,
        'filtered_sha256': output, 'smpl_sha256': {k: v for k, v in assets['extracted_sha256'].items() if k.startswith('smpl/')},
        'sessions': results})
    print('MOTION_CONVERSION_AND_DEFAULT_FILTER_COMPLETE')


if __name__ == '__main__':
    main()
