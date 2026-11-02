"""Check caches and splits without training or modifying cache files."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import settings
from Data_Preprocessing.settings import FULL_CACHE_ROOT
from dataset import CachedClipDataset, find_file_list
from dataset_a4_conditional_face_box import ConditionalFaceBoxA4TrainingDataset


def identities(paths, source):
    recordings = {Path(p).name.rsplit('_input', 1)[0] for p in paths}
    return {r.split('-')[0] for r in recordings} if source == 'PURE' else recordings


def check_source(source):
    base = replace(getattr(settings, source), cache_parent=FULL_CACHE_ROOT / source)
    train = CachedClipDataset(find_file_list(base, 0., .8))
    valid = CachedClipDataset(find_file_list(base, .8, 1.))
    assert not identities(train.inputs, source) & identities(valid.inputs, source), 'Subject overlap'
    expected = (596,154) if source == 'PURE' else (378,105)
    assert (len(train),len(valid)) == expected, 'Unexpected source clip counts'
    a4 = ConditionalFaceBoxA4TrainingDataset(source, find_file_list(base,0.,.8))
    assert a4.inputs == train.inputs
    for ds in (train, valid, a4):
        for path in ds.inputs:
            assert Path(path).resolve().is_relative_to(FULL_CACHE_ROOT.resolve())
        sample = ds[0]
        assert sample[0].shape == (160,3,128,128)
        assert sample[1].shape == (160,)
        assert np.isfinite(sample[0]).all() and np.isfinite(sample[1]).all()
    for target in ('PURE','UBFC','BH','UBFC_PHYS','COHFACE','TOKYOTECH'):
        ex = replace(getattr(settings,target), cache_parent=FULL_CACHE_ROOT / target)
        begin,end = (.8,1.) if source == target else (0.,1.)
        ds = CachedClipDataset(find_file_list(ex,begin,end))
        assert all(Path(p).resolve().is_relative_to((FULL_CACHE_ROOT/target).resolve()) for p in ds.inputs)
        print(source, 'evaluation', target, 'clips',len(ds), flush=True)
    print(source, 'PREFLIGHT PASSED', expected, flush=True)

if __name__ == '__main__':
    import eval_protocols
    from loss import HybridLoss
    t = torch.arange(160)/30
    x = torch.sin(2*torch.pi*1.2*t).requires_grad_()
    loss = HybridLoss()(x, x.detach(), 0, 30, False)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError('Both GPUs must be visible for initial preflight')
    assert settings.NUM_GPUS == 1 and settings.DEVICE == 'cuda:0'
    check_source('PURE')
    check_source('UBFC')
    print('ALL PREFLIGHT CHECKS PASSED')
