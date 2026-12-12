"""Prepare the verified Docker build contexts without changing analysis inputs.

Only Python's standard library is required. Dependencies are downloaded from
locked URLs, or copied from an existing verified cache, and checked with SHA256.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import stat
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f'SHA256 mismatch: {path}')


def extract_locked(archive: Path, workflow: str, lock: dict) -> None:
    check(archive, lock['sha256'])
    target = ROOT / workflow / 'package'
    expected = lock['files']
    found: set[str] = set()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or len(parts) < 2:
                continue
            relative = PurePosixPath(*parts[1:])
            name = str(relative)
            if name not in expected:
                continue
            if '..' in parts or relative.is_absolute() or name in found:
                raise ValueError(f'Unsafe or duplicate archive member: {name}')
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'Symbolic links are not accepted: {name}')
            destination = target.joinpath(*relative.parts)
            if not destination.resolve().is_relative_to(ROOT):
                raise ValueError(f'Destination escapes this build directory: {name}')
            if destination.exists():
                check(destination, expected[name])
            else:
                data = bundle.read(member)
                if hashlib.sha256(data).hexdigest() != expected[name]:
                    raise ValueError(f'Archive content differs: {name}')
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            found.add(name)
    if found != set(expected):
        raise ValueError(f'Missing archive members: {sorted(set(expected) - found)}')
    print(f'{workflow}: verified {len(found)} archive files', flush=True)


def obtain(relative: str, url: str, digest: str, cache: Path | None, offline: bool) -> None:
    destination = ROOT / relative
    if destination.exists():
        check(destination, digest)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.partial')
    try:
        cached = cache / relative if cache is not None else None
        if cached is not None and cached.is_file():
            check(cached, digest)
            shutil.copyfile(cached, temporary)
        elif offline:
            raise FileNotFoundError(f'Unavailable in offline cache: {relative}')
        else:
            request = urllib.request.Request(url, headers={'User-Agent': 'BRAID-Docker-reproduction/1.0'})
            with urllib.request.urlopen(request, timeout=120) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output)
        check(temporary, digest)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Verified {relative}', flush=True)


def stage_ridge() -> None:
    """Reuse the root script and the frozen inputs already tracked in Git."""
    source = ROOT.parent / 'mlp'
    target = ROOT / 'python' / 'ridge'
    manifest = json.loads((source / 'manifest.json').read_text())
    # The shared manifest includes MLP comparison weights. Ridge only uses the
    # VAE inputs and the three paper references, never the fitted MLPs.
    references = {'reference/paper_gene_entries.csv', 'reference/paper_gene_lists.csv',
                  'reference/paper_mean_abs_ig.npy'}
    needed = [item for item in manifest
              if item['file'].startswith('inputs/') or item['file'] in references]
    files = {item['file'] for item in needed}
    if len(files) != len(needed) or not references <= files:
        raise ValueError('Incomplete or duplicate Ridge manifest entries')
    for item in needed:
        relative = PurePosixPath(item['file'])
        if '..' in relative.parts or relative.is_absolute():
            raise ValueError(f'Invalid manifest path: {relative}')
        check(source / relative, item['sha256'])
    target.mkdir(parents=True, exist_ok=True)
    for item in needed:
        path = target / item['file']
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / item['file'], path)
        check(path, item['sha256'])
    shutil.copyfile(ROOT.parents[1] / 'reproduce.py', target / 'reproduce.py')
    (target / 'manifest.json').write_text(json.dumps(needed, indent=2) + '\n')
    print(f'1-SE Ridge: staged root reproduce.py and {len(needed)} verified files')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latent-archive', type=Path, help='Also stage the archived Informer workflow.')
    parser.add_argument('--deseq-archive', type=Path, help='Also prepare the separate historical R analysis.')
    parser.add_argument('--cache', type=Path, help='Existing directory with python/wheelhouse, r/sources and r/system.')
    parser.add_argument('--offline', action='store_true', help='Use local files/cache only; fail if any dependency is missing.')
    args = parser.parse_args()
    assets = json.loads((ROOT / 'assets.lock.json').read_text())
    stage_ridge()
    if args.latent_archive:
        extract_locked(args.latent_archive, 'python', assets['python'])
    wheels = json.loads((ROOT / 'python/wheel-downloads.lock.json').read_text())
    for wheel in wheels:
        obtain('python/wheelhouse/' + wheel['filename'], wheel['url'], wheel['sha256'], args.cache, args.offline)
    print('The 1-SE Ridge Docker build context is ready.')
    if not args.deseq_archive:
        return
    extract_locked(args.deseq_archive, 'r', assets['r'])
    with (ROOT / 'r/sources.lock.csv').open() as stream:
        packages = list(csv.DictReader(stream))
    for package in packages:
        obtain('r/sources/' + package['filename'], package['url'], package['sha256'], args.cache, args.offline)
    (ROOT / 'r/sources/SHA256SUMS').write_text(''.join(f"{p['sha256']}  {p['filename']}\n" for p in packages))
    system = json.loads((ROOT / 'r/system/source.json').read_text())
    name = system['url'].rsplit('/', 1)[1]
    obtain('r/system/' + name, system['url'], system['sha256'], args.cache, args.offline)
    print('Both Docker build contexts are ready. Analysis scripts and input files are unchanged.')


if __name__ == '__main__':
    main()
