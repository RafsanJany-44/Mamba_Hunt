"""Read-only full-recording audit of the production face-box cropper.

Run from Mamba_Hunt: python -u audit_all_recordings_production.py
Numerical flags and snapshots require visual review; they are not accuracy labels.
"""
from __future__ import annotations
import csv
import hashlib
import json
import traceback
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

import audit_conditional_face_box as reader
from Data_Preprocessing import common
from Data_Preprocessing.dataset_registry import get_adapter
from Data_Preprocessing.settings import DATASET_SETTINGS, TRANSFORM

DATASETS = ('PURE', 'UBFC', 'BH', 'UBFC_PHYS', 'COHFACE', 'TOKYOTECH')
OUTPUT_PARENT = Path('results/all_recordings_production_audit')


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def sample(frame, box, title):
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    x, y, w, h = map(int, box)
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 220, 0), 2)
    scale = min(400/image.shape[1], 265/image.shape[0])
    image = cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))))
    tile = np.zeros((300, 400, 3), dtype=np.uint8)
    tile[:image.shape[0], :image.shape[1]] = image
    cv2.putText(tile, title[:58], (4, 288), cv2.FONT_HERSHEY_SIMPLEX, .40, (255,255,255), 1)
    return tile


def run_recording(dataset, recording, output, event_writer):
    detector = common._new_face_detector()
    tiles = []
    transitions = 0
    with reader._open_rgb_frames(recording) as (frames, fps):
        iterator = iter(frames)
        startup = []
        for _ in range(TRANSFORM.conditional_initialization_window_frames):
            try:
                startup.append(np.asarray(next(iterator)))
            except StopIteration:
                break
        if not startup:
            raise RuntimeError('No decoded frames')
        detections = [common._detect_largest_raw_face(detector, f) for f in startup]
        face, selected, length, mode = common._select_trusted_initial_face(detections, startup[0].shape[1])
        cropper = common._ConditionalFaceBoxCropper(startup[0], detector, face, selected, length, mode)

        def stream():
            for i, (f, d) in enumerate(zip(startup, detections)):
                yield i, f, d
            for i, f in enumerate(iterator, start=len(startup)):
                f = np.asarray(f)
                yield i, f, common._detect_largest_raw_face(detector, f)

        last_frame = None
        last_box = None
        last_index = -1
        for i, frame, detection in tqdm(stream(), desc=f'{dataset}/{recording.source_id}', leave=False):
            before_box = cropper.active_region.copy()
            before = (cropper.stats.initial_recovery_count, cropper.stats.reset_count,
                      cropper.stats.confirmed_reset_count, cropper.stats.rollback_count)
            cropper.crop_and_resize(frame, i, detection)
            after = (cropper.stats.initial_recovery_count, cropper.stats.reset_count,
                     cropper.stats.confirmed_reset_count, cropper.stats.rollback_count)
            if i == 0 or i == len(startup)-1:
                tiles.append(sample(frame, before_box, f'{dataset}/{recording.source_id} frame {i}: USED'))
            if before != after:
                changes = [name for name, a, b in zip(('recovery','reset','confirmation','rollback'), before, after) if a != b]
                event_writer.writerow(dict(dataset=dataset, source_id=recording.source_id,
                    candidate_frame=i, next_frame=i+1, event='+'.join(changes),
                    detection_count=detection[1], used_box=json.dumps(before_box.tolist()),
                    next_box=json.dumps(cropper.active_region.tolist())))
                # Bound image memory while retaining all numerical events.
                if transitions < 8:
                    tiles.append(sample(frame, before_box, f'frame {i}: USED before {"+".join(changes)}'))
                    tiles.append(sample(frame, cropper.active_region, f'frame {i}: NEXT box preview'))
                transitions += 1
            last_frame, last_box, last_index = frame, before_box, i
        tiles.append(sample(last_frame, last_box, f'{dataset}/{recording.source_id} final {last_index}: USED'))
        stats = cropper.stats
        flags = []
        if not cropper.initial_detection_found:
            flags.append('never_recovered_full_frame')
        if cropper.provisional_previous_region is not None:
            flags.append('unresolved_provisional_box')
        if stats.reset_count:
            flags.append('reset_events_visual_review')
        if stats.rollback_count:
            flags.append('rollback_events_visual_review')
        if mode == 'official_full_frame_fallback':
            flags.append('startup_fallback_visual_review')
        row = dict(dataset=dataset, source_id=recording.source_id, frame_source=recording.frame_source,
                   execution='COMPLETED', decoded_frames=last_index+1, source_fps=fps,
                   review_flags=';'.join(flags), transition_events=transitions,
                   snapshots_cover_all_events=int(transitions <= 8), **dict(stats.as_quality_fields()))
        assert stats.total_frames == last_index+1
        assert stats.detected_frames + stats.missing_detection_frames == stats.total_frames
        # These rates are descriptive and do not classify face-crop accuracy.
        row['missing_fraction'] = stats.missing_detection_frames / stats.total_frames
        row['multiple_fraction'] = stats.multiple_face_frames / stats.total_frames
        row['implausible_fraction'] = stats.implausible_size_frames / stats.total_frames

    safe_id = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(recording.source_id))
    for start in range(0, len(tiles), 6):
        batch = tiles[start:start+6]
        batch += [np.zeros((300,400,3), np.uint8)] * (6-len(batch))
        page = np.concatenate([np.concatenate(batch[k:k+2], axis=1) for k in (0,2,4)], axis=0)
        path = output / f'{dataset}_{safe_id}_CONTACT_{start//6+1:02d}.jpg'
        if not cv2.imwrite(str(path), page):
            raise RuntimeError(f'Cannot write {path}')
    return row


def main():
    common._validate_conditional_settings()
    # Discover all datasets before starting the expensive frame scan.
    discovered = {}
    for name in DATASETS:
        root = DATASET_SETTINGS[name].raw_root
        if not root.is_dir():
            raise FileNotFoundError(root)
        records = get_adapter(name).discover(root)
        if not records or len({str(r.source_id) for r in records}) != len(records):
            raise RuntimeError(f'{name}: empty or duplicate recording inventory')
        discovered[name] = records
    output = OUTPUT_PARENT / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    paths = [Path(common.__file__), Path(reader.__file__), Path(__file__), Path(common.__file__).with_name('settings.py')]
    provenance = dict(settings=asdict(TRANSFORM), discovered={k:len(v) for k,v in discovered.items()},
                      source_hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (output/'PROVENANCE.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print('ALL-RECORDING AUDIT: EXACT PRODUCTION CROPPER', flush=True)
    print('Inventory:', provenance['discovered'], flush=True)
    print('Output:', output.resolve(), flush=True)
    print('Cache writing DISABLED. COMPLETED denotes execution, not visual correctness.', flush=True)
    rows = []
    with (output/'EVENTS.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['dataset','source_id','candidate_frame','next_frame','event','detection_count','used_box','next_box'])
        writer.writeheader()
        for dataset, records in discovered.items():
            for record in records:
                try:
                    row = run_recording(dataset, record, output, writer)
                except Exception:
                    detail = traceback.format_exc()
                    row = dict(dataset=dataset, source_id=record.source_id, execution='ERROR', error=detail)
                    print(detail, flush=True)
                rows.append(row)
                handle.flush()
                write_csv(output/'SUMMARY.csv', rows)
                print(f'{dataset}/{record.source_id}: {row["execution"]} {row.get("review_flags", "")}', flush=True)
    counts = dict(Counter(r['execution'] for r in rows))
    (output/'COMPLETION.json').write_text(json.dumps(dict(attempted=len(rows), expected=sum(map(len,discovered.values())), counts=counts), indent=2))
    print('FINISHED', counts, 'Output:', output.resolve(), flush=True)
    if counts.get('ERROR', 0):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
