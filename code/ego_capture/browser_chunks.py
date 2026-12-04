"""Reassemble browser v2 storage chunks without changing the sampling grid."""
import csv
import json
from contextlib import ExitStack
from pathlib import Path

STEMS = {'left': 'glove', 'right': 'glove_right'}
READ_FIELDS = ('host_ns', 'host_mono_ns', 'elapsed_s', 'offset', 'length')


def check(ok, part):
    if not ok:
        raise ValueError(f'浏览器分块 {part} 的序号、字节数或采样索引不一致')


def append_glove(folder, part, side, binary, index, previous_time, origin):
    stem = STEMS[side]
    base = binary.tell()
    check(base == part['session_byte_offsets'].get(side, 0), folder.name)
    file = folder/(stem + '.bin')
    reads = folder/(stem + '-reads.csv')
    expected_bytes = part['bytes'].get(side, 0)
    expected_rows = part['read_counts'].get(side, 0)
    if not file.exists() and not reads.exists() and expected_rows == expected_bytes == 0:
        return previous_time, 0
    chunk = file.read_bytes()
    check(len(chunk) == expected_bytes, folder.name)
    binary.write(chunk)
    count = offset = 0
    with reads.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            timestamp, length = int(row['host_mono_ns']), int(row['length'])
            check(int(row['offset']) == offset and timestamp >= previous_time and length >= 0, folder.name)
            index.writerow((row['host_ns'], timestamp, f'{(timestamp-origin)/1e9:.9f}', base+offset, length))
            previous_time = timestamp
            offset += length
            count += 1
    check(offset == expected_bytes and count == expected_rows, folder.name)
    return previous_time, count


def lines(path):
    return path.read_text(encoding='utf-8-sig').splitlines() if path.is_file() else []


def normalize(browser, stage, meta):
    parts = sorted((browser/'segments').glob('*/complete.json'))
    check(len(parts) == meta['committed_segments'], 'manifest')
    read_counts = dict.fromkeys(STEMS, 0)
    last_time = dict.fromkeys(STEMS, 0)
    qr_count = preview_count = chunks = 0
    with ExitStack() as files:
        binaries, indices = {}, {}
        for side, stem in STEMS.items():
            binaries[side] = files.enter_context((stage/(stem+'.bin')).open('xb'))
            out = files.enter_context((stage/(stem+'-reads.csv')).open('x', encoding='utf8', newline=''))
            indices[side] = csv.writer(out)
            indices[side].writerow(READ_FIELDS)
        video = files.enter_context((stage/'exo-browser.webm').open('xb'))
        chunk_index = files.enter_context((stage/'exo-chunks.jsonl').open('x', encoding='utf8'))
        previews = files.enter_context((stage/'exo-preview-frames.jsonl').open('x', encoding='utf8'))
        qr_file = files.enter_context((stage/'qr-display.csv').open('x', encoding='utf8', newline=''))
        qr_writer = None
        for seq, path in enumerate(parts, 1):
            part = json.loads(path.read_text(encoding='utf-8-sig'))
            folder = path.parent
            check(seq == part['segment'] and meta['session_id'] == part['session_id'], folder.name)
            for side in STEMS:
                last_time[side], count = append_glove(folder, part, side, binaries[side],
                    indices[side], last_time[side], meta['start_host_mono_ns'])
                read_counts[side] += count
            start_bytes = video.tell()
            video_rows = lines(folder/'exo-chunks.jsonl')
            check(len(video_rows) == part['exo_chunks'], folder.name)
            for line in video_rows:
                item = json.loads(line)
                chunks += 1
                check(item['chunk'] == chunks and Path(item['file']).name == item['file'], folder.name)
                payload = (folder/item['file']).read_bytes()
                check(len(payload) == item['bytes'], folder.name)
                video.write(payload)
                chunk_index.write(line+'\n')
            check(video.tell()-start_bytes == part['exo_bytes'], folder.name)
            preview_rows = lines(folder/'exo-preview-frames.jsonl')
            check(len(preview_rows) == part['exo_preview_frames'], folder.name)
            preview_count += len(preview_rows)
            for line in preview_rows:
                previews.write(line+'\n')
            count = 0
            if (folder/'qr-display.csv').is_file():
                with (folder/'qr-display.csv').open(encoding='utf-8-sig', newline='') as stream:
                    source = csv.DictReader(stream)
                    if qr_writer is None:
                        qr_writer = csv.DictWriter(qr_file, fieldnames=source.fieldnames)
                        qr_writer.writeheader()
                    for row in source:
                        qr_writer.writerow(row)
                        count += 1
            check(count == part['qr_count'], folder.name)
            qr_count += count
        glove_bytes = {side: stream.tell() for side, stream in binaries.items()}
        exo_bytes = video.tell()
    check(sum(glove_bytes.values()) + exo_bytes == meta['committed_bytes'], 'manifest')
    return dict(storageChunks=len(parts), gloveReadRows=read_counts, gloveBytes=glove_bytes,
                exoBytes=exo_bytes, exoChunks=chunks, qrRows=qr_count, previewRows=preview_count)
