import config, csv, json, torch, sys, math
from pathlib import Path
root=Path(config.CKPT_PATH)
history=[json.loads(x) for x in (root/'metrics.jsonl').read_text().splitlines()]
assert [r['epoch'] for r in history]==list(range(1,51))
assert all(r['val_images']==250 and all(math.isfinite(v) for v in r.values()) for r in history)
for name,r in [('Best',max(history,key=lambda r:r['sm'])),('Last',history[-1])]:
    ck=torch.load(root/f'Model_{name}.pth',map_location='cpu',weights_only=True,mmap=True)
    assert ck['exp_name']==config.EXP_NAME
    assert ck['epoch']==r['epoch'] and ck['metrics']==r
    if name=='Last':
        assert ck['history']==history and ck['opt']['state'] and ck['amp']
    print(name,r)
if '--results' in sys.argv:
    rows=list(csv.DictReader(open(Path(config.EVAL_ROOT)/'summary.csv')))
    for mode in ('soft','binary'):
        full=[r for r in rows if r['Prediction']==mode and r['Subset']=='full']
        assert len(full)==4 and {r['Dataset']:int(r['N']) for r in full}==config.SPLIT_COUNTS
        for r in full:
            ds=r['Dataset']
            assert all(math.isfinite(float(r[k])) for k in ('S','meanF','meanE','wF','MAE'))
            folder=Path(config.RESULTS_ROOT)/config.EXP_NAME/('binary' if mode=='binary' else '')/ds
            assert {p.name for p in folder.glob('*.png')}=={p.name for p in (Path(config.test_root)/ds/'GT').glob('*.png')}
            if mode=='soft' and ds=='CAMO':
                assert abs(float(r['S'])-history[-1]['sm'])<1e-5
    print('All four datasets and both output formats verified.')
