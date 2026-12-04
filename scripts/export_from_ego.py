"""Generate a fresh release checkout from the authoritative source tree and a reviewed recipe."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath

MAX_BYTES = 50_000_000
VIEWER = ('outputs', 'toporetarget-human-pilot-20261026', 'viewer')
FORBIDDEN_PARTS = {'.git', '__pycache__', '.ipynb_checkpoints', 'cache', 'logs', 'backups',
                   'exports', 'experiments', 'local-data', 'tmp', 'computed', 'sessions', 'runtime'}
TEXT_SUFFIXES = {'.py', '.js', '.mjs', '.cjs', '.html', '.css', '.md', '.txt', '.json', '.jsonl',
                 '.yaml', '.yml', '.toml', '.ini', '.sh', '.ps1', '.cmd', '.svg', '.example'}
CRLF_SUFFIXES = {'.ps1', '.cmd'}
FORBIDDEN_SUFFIXES = {'.pth', '.pt', '.onnx', '.ckpt', '.safetensors', '.engine', '.npz', '.log',
                      '.pyc', '.bak', '.key', '.pem', '.p12', '.pfx', '.use'}


def clean_name(name):
    rel = PurePosixPath(name)
    if (rel.is_absolute() or str(rel) in ('', '.') or '\\' in name or ':' in name
            or any(part in ('..', '.') for part in rel.parts)):
        raise ValueError(f'Unsafe relative file path: {name}')
    return rel


def excluded(rel):
    lower = tuple(part.lower() for part in rel.parts)
    if set(lower) & FORBIDDEN_PARTS:
        return 'runtime, generated data or local state'
    if lower[0] == 'data' or lower[:2] == ('docs', 'handoff') or rel.name.lower() == 'capture_config.json':
        return 'private data or handoff'
    code_landing = (VIEWER[0], VIEWER[1], 'index.html')
    if lower[0] == 'outputs' and lower[:3] != VIEWER and lower != code_landing:
        return 'unapproved output location'
    if rel.suffix.lower() in FORBIDDEN_SUFFIXES or any(
        part.startswith(('.env', 'id_' + 'ed25519', 'id_' + 'rsa')) for part in lower
    ) or rel.name.lower() in ('token.txt', 'gpu-leases.json'):
        return 'excluded file type'
    return None


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_plan(source, destination, rows, overlays):
    source = source.resolve()
    destination = destination.resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('The release directory must be separate from the source tree.')
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f'The release directory must be empty: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    rejected = []
    for row in sorted(rows, key=lambda entry: entry['dest']):
        dest = clean_name(row['dest'])
        raw = clean_name(row['source']) if row.get('source') else None
        overlay = overlays.get(dest.as_posix())
        if row.get('overlay') and not overlay:
            rejected.append(dict(source=row.get('source'), path=dest.as_posix(), reason='reviewed template absent', optional=False))
            continue
        original = (source / raw).resolve() if raw else None
        if original and not original.is_relative_to(source):
            raise ValueError(f'Source escapes the checkout: {raw}')
        origin = overlay or original
        reason = excluded(dest) or (excluded(raw) if raw and not overlay else None)
        if not reason and (not origin or not origin.is_file()):
            reason = 'source file absent'
        if not reason and origin.stat().st_size > MAX_BYTES:
            reason = 'file exceeds the size limit'
        if reason:
            rejected.append(dict(source=row.get('source'), path=dest.as_posix(), reason=reason,
                                 optional=bool(row.get('optional'))))
            continue
        original_hash = digest(original) if original and original.is_file() and not overlay else None
        if overlay and row.get('sourceSha256') and (
            not original or not original.is_file() or digest(original) != row['sourceSha256']
        ):
            raise ValueError(f'Review the export adaptation for changed source file: {raw}')
        out = destination / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, out)
        checksum = digest(out)
        if original_hash is not None and original_hash != checksum:
            raise ValueError(f'Source changed during copy: {raw}')
        if out.suffix.lower() in TEXT_SUFFIXES:
            before = out.read_bytes()
            if b'\0' not in before:
                normalized = before.replace(b'\r\n', b'\n')
                if out.suffix.lower() in CRLF_SUFFIXES:
                    normalized = normalized.replace(b'\n', b'\r\n')
                if before != normalized:
                    out.write_bytes(normalized)
                    checksum = digest(out)
        manifest.append(dict(source=row.get('source'), path=dest.as_posix(), owner=row['owner'],
                             bytes=out.stat().st_size, sha256=checksum, importClosure=bool(row.get('closure')),
                             adapted=bool(overlay)))
    return manifest, rejected


def read_rows(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def run(source, destination, recipe, report, template):
    rows = read_rows(recipe)
    overlays = {row['dest']: (template / clean_name(row['dest'])) for row in rows if row.get('overlay')}
    manifest, excluded_rows = copy_plan(source, destination, rows, overlays)
    report.write_text(json.dumps(dict(files=manifest, excluded=excluded_rows), ensure_ascii=False, indent=2)
                      + '\n', encoding='utf-8')
    print(f'{len(manifest)} files copied. {len(excluded_rows)} excluded.')
    return int(any(not row['optional'] for row in excluded_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Integration source checkout')
    parser.add_argument('--profile', choices=('capture','remote'), default='capture')
    parser.add_argument('--release', type=Path, help='Integration reference manifest for dependency analysis')
    parser.add_argument('--observed', type=Path, help='JSON map of node to local import-probe receipt')
    parser.add_argument('--frozen-portable', type=Path, help='Integration-frozen worker manifest for local staging')
    parser.add_argument('--destination', type=Path, help='New empty directory')
    parser.add_argument('--manifest', type=Path, required=True, help='Output manifest outside the checkout')
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    output = args.manifest.resolve()
    if output.is_relative_to(args.source.resolve()) or (args.destination and output.is_relative_to(args.destination.resolve())):
        parser.error('Write the report outside both the input and the export directory.')
    if any(p and output == p.resolve() for p in (args.release,args.observed,args.frozen_portable)):
        parser.error('The report path matches an input.')
    if args.profile == 'remote':
        from portable_worker import consume_frozen, inventory
        release = read_rows(args.release or (args.source / 'configs/remote-release.json'))
        report = inventory(args.source, release, read_rows(args.observed) if args.observed else None)
        if args.destination or args.frozen_portable:
            if not (args.destination and args.frozen_portable):
                parser.error('Staging requires both --destination and --frozen-portable.')
            consume_frozen(args.source, args.destination, read_rows(args.frozen_portable))
        args.manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(f"{len(report['files'])} inventoried files")
        return 0
    if not args.destination or args.frozen_portable or args.observed or args.release:
        parser.error('Capture export requires --destination and accepts no worker manifest.')
    return run(args.source, args.destination, package / 'scripts/export_recipe.json', args.manifest, package)


if __name__ == '__main__':
    raise SystemExit(main())
