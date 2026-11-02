#!/usr/bin/env python3
"""Full original evaluation outputs for the two selected conditional face-box checkpoints."""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

PROJECT = Path(__file__).resolve().parent
SOURCES = ('PURE', 'UBFC')
SELECTED_MODELS = {'PURE': 'PURE_A4_L0_SEED101', 'UBFC': 'UBFC_A4_L0_SEED103'}
TARGETS = ('PURE', 'UBFC', 'BH', 'UBFC_PHYS', 'COHFACE', 'TOKYOTECH')
PROTOCOLS = ('official_mamba', 'old', 'prism')
EXPECTED_RECORDINGS = dict(PURE=59, UBFC=42, BH=105, UBFC_PHYS=60, COHFACE=160, TOKYOTECH=9)
ARTIFACTS = ('summary.json', 'summary.txt', 'ALL_MEASUREMENT_RESULTS.csv',
             'ALL_RECORDING_RESULTS.csv', 'FAILURE_TYPE_SUMMARY.csv', 'ERRORS.csv')


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(tmp, path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def model_names(source):
    return [SELECTED_MODELS[source]]


def locations():
    import settings
    root = Path(settings.OUTPUT_ROOT).resolve()
    return root / 'models/conditional_l0_overnight', root / 'evaluation_protocols_conditional_l0_selected_full'


def verify_checkpoint(name):
    model_root, _ = locations()
    directory = model_root / name
    checkpoint = directory / f'{name}_RhythmMamba_Best.pth'
    completion = directory / f'{name}_completion.json'
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(f'Missing or empty checkpoint: {checkpoint}')
    d = json.loads(completion.read_text())
    source, mode, _, seed = name.split('_')
    expected = {'status':'PASSED', 'experiment':name, 'source_dataset':source,
                'augmentation':mode, 'seed':int(seed.removeprefix('SEED')),
                'loss_variant':'L0', 'pearson_weight':0.2, 'ce_weight':1.0,
                'concentration_weight':0.0, 'harmonic_weight':0.0,
                'official_augmentation':False, 'validation_augmentation':False,
                'training_split':[0.0,0.8], 'validation_split':[0.8,1.0]}
    wrong = {k:(d.get(k),v) for k,v in expected.items() if d.get(k)!=v}
    if wrong:
        raise RuntimeError(f'{name}: completion metadata mismatch: {wrong}')
    return checkpoint


def manifest_for(source, target):
    import settings
    import eval_protocols as core
    from dataset import find_file_list
    from Data_Preprocessing.settings import FULL_CACHE_ROOT
    ex = replace(getattr(settings, target), cache_parent=FULL_CACHE_ROOT / target)
    begin, end = (0.8,1.0) if source == target else (0.0,1.0)
    manifest = find_file_list(ex, begin, end)
    recordings = core.read_manifest(manifest)
    expected = ({'PURE':12,'UBFC':9}[source] if source == target else EXPECTED_RECORDINGS[target])
    if len(recordings) != expected:
        raise RuntimeError(f'{source}->{target}: {len(recordings)} recordings, expected {expected}')
    all_paths = []
    for recording, clips in recordings.items():
        ids = [chunk for chunk,_ in clips]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f'Duplicate clip IDs: {recording}')
        for _, path in clips:
            label = Path(str(path).replace('input', 'label'))
            for item in (path,label):
                if not item.resolve().is_relative_to((FULL_CACHE_ROOT / target).resolve()):
                    raise RuntimeError(f'Wrong cache root: {item}')
                if not item.is_file():
                    raise FileNotFoundError(item)
            all_paths.append(str(path.resolve()))
    if len(all_paths) != len(set(all_paths)):
        raise RuntimeError(f'Duplicate manifest entries: {manifest}')
    return ex, begin, end, manifest, recordings


def identity(checkpoint_hash, manifest, protocol, recordings):
    # Stat signatures detect changed cached arrays without reading hundreds of GB.
    stamp = hashlib.sha256()
    for recording in sorted(recordings):
        for _, item in recordings[recording]:
            for path in (item, Path(str(item).replace('input','label'))):
                st = path.stat()
                stamp.update(f'{path.resolve()}:{st.st_size}:{st.st_mtime_ns}\n'.encode())
    return {'checkpoint_sha256':checkpoint_hash, 'manifest_sha256':sha(manifest),
            'cache_stat_sha256':stamp.hexdigest(), 'protocol':asdict(protocol),
            'output_policy':{'signal_plots':True,'psd_diagnostics':True,'signal_tables':True,'summary_plots':True},
            'source_hashes':{p:sha(PROJECT / p) for p in
                ('eval_protocols.py','model.py','metrics.py','dataset.py',Path(__file__).name)}}


def validate_tables(tables, run, protocol, expected_recordings):
    for filename in ARTIFACTS:
        if not (tables / filename).is_file():
            raise ValueError(f'Missing artifact: {tables / filename}')
    d = json.loads((tables / 'summary.json').read_text())
    wanted = {'run_name':run.name, 'protocol':protocol.name, 'dataset':run.experiment.name,
              'completion_status':'PASSED', 'split_begin':run.split_begin,
              'split_end':run.split_end, 'number_of_recordings':len(expected_recordings),
              'number_of_expected_recordings':len(expected_recordings), 'number_of_failed_recordings':0}
    # Experiment.name can be a custom alias; cache target is encoded in run name.
    wanted['dataset'] = run.name.rsplit('Eval_On_',1)[1]
    for key,value in wanted.items():
        if d.get(key) != value:
            raise ValueError(f'{tables}: {key} {d.get(key)!r} != {value!r}')
    if Path(d['checkpoint']).resolve() != run.checkpoint.resolve():
        raise ValueError('Checkpoint path mismatch')
    if not math.isfinite(float(d['primary_recording_macro_mae_bpm'])):
        raise ValueError('Nonfinite MAE')
    def rows(filename):
        with (tables/filename).open(newline='') as h:
            return list(csv.DictReader(h))
    recording_rows = rows('ALL_RECORDING_RESULTS.csv')
    if len(recording_rows)!=len(expected_recordings) or {r['recording_id'] for r in recording_rows}!=set(expected_recordings):
        raise ValueError('Recording IDs/count mismatch')
    measurements = rows('ALL_MEASUREMENT_RESULTS.csv')
    if len(measurements)!=d['number_of_measurements'] or not measurements:
        raise ValueError('Measurement count mismatch')
    if {r['recording_id'] for r in measurements} != set(expected_recordings):
        raise ValueError('Some recordings have no measurements')
    if any(not math.isfinite(float(r['absolute_error_bpm'])) for r in measurements):
        raise ValueError('Nonfinite measurement errors')
    counts = rows('FAILURE_TYPE_SUMMARY.csv')
    if sum(int(r['count']) for r in counts)!=len(measurements):
        raise ValueError('Failure category total mismatch')
    if rows('ERRORS.csv'):
        raise ValueError('Evaluation contains errors')
    return d



SUMMARY_PLOTS = ('recording_mae.html', 'predicted_vs_gt_hr.html',
                 'absolute_error_distribution.html', 'bland_altman.html', 'failure_categories.html')
TABLE_FILES = ('summary.json','summary.txt','ALL_MEASUREMENT_RESULTS.csv','ALL_RECORDING_RESULTS.csv',
               'WORST_100_MEASUREMENTS.csv','NON_CORRECT_MEASUREMENTS.csv','PSD_TOP_PEAKS_SUMMARY.csv',
               'FAILURE_TYPE_SUMMARY.csv','GROUPED_RECORDING_SUMMARY.csv',
               'IMAGE_QUALITY_ERROR_CORRELATION.csv','ERRORS.csv','EXTENDED_METRICS.csv')


def complete_html(path):
    if not path.is_file() or path.stat().st_size < 100:
        raise ValueError(f'Missing/empty plot: {path}')
    with path.open('rb') as h:
        start = h.read(512).lower()
        h.seek(max(0,path.stat().st_size-1024))
        end = h.read().lower()
    if b'<html' not in start or b'</html>' not in end:
        raise ValueError(f'Incomplete HTML plot: {path}')


def validate_full_outputs(tables, recordings, core):
    base=tables.parent
    for folder in ('diagnostics','plots','signal_comparisons','signal_tables','tables'):
        if not (base/folder).is_dir():
            raise ValueError(f'Missing required folder: {base/folder}')
    stems=[core.safe_name(r) for r in recordings]
    if len(set(stems)) != len(stems):
        raise ValueError('Recording filenames collide after safe_name conversion')
    for file in TABLE_FILES:
        if not (tables/file).is_file():
            raise ValueError(f'Missing evaluation table: {tables/file}')
    for file in SUMMARY_PLOTS:
        complete_html(base/'plots'/file)
    for stem in stems:
        complete_html(base/'diagnostics'/f'{stem}_psd_diagnostic.html')
        complete_html(base/'signal_comparisons'/f'{stem}_signal_comparison.html')
        file=base/'signal_tables'/f'{stem}_signals.csv'
        if not file.is_file():
            raise ValueError(f'Missing signal samples: {file}')
        with file.open(newline='') as h:
            reader=csv.DictReader(h)
            required={'recording_id','measurement_id','sample_index','time_seconds','gt_signal','predicted_signal'}
            if not required.issubset(reader.fieldnames or []) or next(reader,None) is None:
                raise ValueError(f'Invalid/empty signal samples: {file}')
        with file.open('rb') as h:
            h.seek(-1,os.SEEK_END)
            if h.read()!=b'\n':
                raise ValueError(f'Truncated signal samples: {file}')
    return True


def output_inventory(base):
    # Save output sizes/mtimes to detect missing or changed outputs on restart.
    return {str(p.relative_to(base)):[p.stat().st_size,p.stat().st_mtime_ns]
            for folder in ('diagnostics','plots','signal_comparisons','signal_tables','tables')
            for p in sorted((base/folder).glob('*'))
            if p.is_file() and p.name not in ('reevaluation_verified.json','reevaluation_verified.json.tmp')}


def build_protocol_comparison(core,run):
    _,output=locations()
    summaries=[]
    for p in PROTOCOLS:
        tables=output/run.name/p/'tables'
        marker=json.loads((tables/'reevaluation_verified.json').read_text())
        if marker.get('status')!='PASSED':
            raise ValueError(f'Protocol not complete: {tables}')
        summaries.append(json.loads((tables/'summary.json').read_text()))
    directory=output/run.name/'protocol_comparison'
    directory.mkdir(parents=True,exist_ok=True)
    core.write_csv(directory/'PROTOCOL_COMPARISON.csv',summaries)
    core.make_protocol_comparison_plot(summaries,directory/'protocol_comparison.html',
                                      f'Protocol comparison — {run.name}')
    core.write_protocol_comparison_note(directory/'INTERPRETATION.txt')
    complete_html(directory/'protocol_comparison.html')


def configure_core():
    import eval_protocols as core
    _, output = locations()
    core.OUTPUT_ROOT = output
    core.DEVICE = 'cuda:0'  # Each process sees just its assigned physical GPU.
    core.WINDOW_BATCH_SIZE = 2
    core.GENERATE_SIGNAL_PLOTS = True
    core.GENERATE_PSD_DIAGNOSTICS = True
    core.SAVE_SIGNAL_SAMPLE_TABLES = True
    core.GENERATE_SUMMARY_PLOTS = True
    return core


def preflight():
    import torch
    core = configure_core()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError('Preflight needs both GPUs visible; unset CUDA_VISIBLE_DEVICES before launching')
    for file in ('generate_mae_analysis.py','generate_harmonic_error_tables.py'):
        if not (PROJECT/file).is_file():
            raise FileNotFoundError(PROJECT/file)
    for source in SOURCES:
        for name in model_names(source):
            verify_checkpoint(name)
        for target in TARGETS:
            _,_,_,manifest,recordings = manifest_for(source,target)
            print(f'{source} -> {target}: {len(recordings)} recordings | {manifest}', flush=True)
    for p in PROTOCOLS:
        print(p,asdict(core.PROTOCOLS[p]),flush=True)
    print('PREFLIGHT PASSED: 2 selected checkpoints; 6 clean datasets; 36 planned evaluations',flush=True)


def evaluate_source(source):
    import torch
    core = configure_core()
    model_root, output = locations()
    manifests = {target:manifest_for(source,target) for target in TARGETS}
    failures = []
    complete = 0
    for name in model_names(source):
        model = None
        try:
            checkpoint = verify_checkpoint(name)
            checkpoint_hash = sha(checkpoint)
        except Exception:
            failures.append({'model':name,'error':traceback.format_exc()})
            traceback.print_exc()
            continue
        for target in TARGETS:
            ex,begin,end,manifest,recordings = manifests[target]
            run = core.EvaluationRun(name=f'{name}/Eval_On_{target}',checkpoint=checkpoint,
                experiment=ex,split_begin=begin,split_end=end,
                description='Conditional face-box L0; clean held-out source validation or full external dataset')
            for protocol_name in PROTOCOLS:
                protocol = core.PROTOCOLS[protocol_name]
                tables = output / run.name / protocol_name / 'tables'
                marker = tables / 'reevaluation_verified.json'
                try:
                    wanted = identity(checkpoint_hash,manifest,protocol,recordings)
                    try:
                        saved = json.loads(marker.read_text())
                        if saved.get('identity') != wanted or saved.get('status')!='PASSED':
                            raise ValueError('Changed evaluation inputs')
                        validate_tables(tables,run,protocol,recordings)
                        validate_full_outputs(tables,recordings,core)
                        if saved.get('output_files') != output_inventory(tables.parent):
                            raise ValueError('Output files changed since completion')
                        print(f'REUSING VERIFIED: {run.name}/{protocol_name}',flush=True)
                        complete += 1
                        continue
                    except (OSError,ValueError,KeyError,TypeError):
                        pass
                    marker.unlink(missing_ok=True)
                    if model is None:
                        model = core.load_model(checkpoint)
                    core.run_protocol(model,run,protocol,manifest,recordings)
                    summary = validate_tables(tables,run,protocol,recordings)
                    validate_full_outputs(tables,recordings,core)
                    atomic_json(marker,{'status':'PASSED','verified_utc':now(),'identity':wanted,
                                        'output_files':output_inventory(tables.parent)})
                    complete += 1
                    print(f'VERIFIED {source}: {complete}/18 | {run.name}/{protocol_name}',flush=True)
                except Exception:
                    failures.append({'model':name,'target':target,'protocol':protocol_name,
                                     'error':traceback.format_exc()})
                    traceback.print_exc()
                    torch.cuda.empty_cache()
            try:
                build_protocol_comparison(core,run)
            except Exception:
                failures.append({'model':name,'target':target,'stage':'protocol_comparison',
                                 'error':traceback.format_exc()})
                traceback.print_exc()
        del model
        torch.cuda.empty_cache()
    summary = {'source':source,'status':'PASSED' if not failures and complete==18 else 'FAILED',
               'expected':18,'verified':complete,'failures':failures,'finished_utc':now()}
    atomic_json(output/f'{source}_reevaluation_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary['status']=='PASSED' else 1


def audit():
    core = configure_core()
    _, output = locations()
    count = 0
    for source in SOURCES:
        for name in model_names(source):
            checkpoint = verify_checkpoint(name)
            checksum = sha(checkpoint)
            for target in TARGETS:
                ex,begin,end,manifest,recordings = manifest_for(source,target)
                run = core.EvaluationRun(f'{name}/Eval_On_{target}',checkpoint,ex,begin,end,'Audit')
                for p in PROTOCOLS:
                    tables=output/run.name/p/'tables'
                    mark=json.loads((tables/'reevaluation_verified.json').read_text())
                    if mark.get('status')!='PASSED' or mark.get('identity')!=identity(checksum,manifest,core.PROTOCOLS[p],recordings):
                        raise RuntimeError(f'Invalid verification marker: {tables}')
                    validate_tables(tables,run,core.PROTOCOLS[p],recordings)
                    validate_full_outputs(tables,recordings,core)
                    if mark.get('output_files') != output_inventory(tables.parent):
                        raise RuntimeError(f'Output files changed: {tables}')
                    count += 1
                build_protocol_comparison(core,run)
    combined = [json.loads((output / f'{name}/Eval_On_{target}' / p / 'tables/summary.json').read_text())
                for source in SOURCES for name in model_names(source) for target in TARGETS for p in PROTOCOLS]
    core.write_csv(output/'all_results_summary.csv', combined)
    core.write_output_guide(output/'README.txt')
    atomic_json(output/'ALL_PROTOCOLS_COMPLETE.json',{'status':'PASSED','verified_evaluations':count,'finished_utc':now()})
    print(f'ALL PROTOCOLS PASSED: {count}/36',flush=True)


def orchestrate():
    os.chdir(PROJECT)
    logs=PROJECT/'logs/conditional_l0_selected_full'
    logs.mkdir(parents=True,exist_ok=True)
    with (logs/'supervisor.lock').open('w') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Reevaluation supervisor is already running')
        # Everything below runs under this lock; no training entry point is called.
        preflight()
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
        children=[]
        for gpu,source in enumerate(SOURCES):
            path=logs/f'{source}_{stamp}.log'
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            with path.open('w') as handle:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--source',source],
                    cwd=PROJECT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
            children.append((source,child,path))
            print(f'{source}: GPU {gpu}; PID {child.pid}; LOG {path}',flush=True)
        codes={source:child.wait() for source,child,path in children}
        if any(codes.values()):
            raise RuntimeError(f'One or both queues failed: {codes}. Inspect logs and rerun to retry incomplete evaluations.')
        audit()
        # Unmodified original tools run only after all results have passed.
        hashes={name:sha(PROJECT/name) for name in ('generate_mae_analysis.py','generate_harmonic_error_tables.py')}
        for name in hashes:
            subprocess.run([sys.executable,'-u',str(PROJECT/name)],cwd=PROJECT,check=True)
        assert all(sha(PROJECT/name)==digest for name,digest in hashes.items())
        _,output=locations()
        atomic_json(output/'PRESENTATION_GENERATION_COMPLETE.json',{'status':'PASSED','scripts_sha256':hashes,'finished_utc':now()})
        print('DONE: 36 evaluations verified; original presentation scripts executed unchanged.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--source',choices=SOURCES)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--audit',action='store_true')
    group.add_argument('--orchestrate',action='store_true')
    args=parser.parse_args()
    if args.source:
        logs=PROJECT/'logs/conditional_l0_selected_full'
        logs.mkdir(parents=True,exist_ok=True)
        with (logs/f'{args.source}.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise SystemExit(evaluate_source(args.source))
    elif args.preflight:
        preflight()
    elif args.audit:
        audit()
    else:
        orchestrate()

if __name__=='__main__':
    main()
