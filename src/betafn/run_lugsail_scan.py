"""Stream selected ensemble files into a bounded, normalized-history Lugsail scan.

Run as python -m betafn.run_lugsail_scan --inventory DIAGNOSTICS.csv --data-dir DATA --output OUTPUT.
The inventory explicitly identifies ensembles. The notebook provides the same
scan directly from bf.data, including its selected normalization convention.
"""
from pathlib import Path
import argparse
import json
import pandas as pd
from .setup import SetupBetaFunction
from .processing.lugsail_scan import scan_prepared_histories, DEFAULT_R, DEFAULT_C, DEFAULT_SCALES
from .base.catalog import EnsembleKey


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--times', type=float, nargs='+', default=[3.,4.5,6.])
    parser.add_argument('--r', type=float, nargs='+', default=DEFAULT_R)
    parser.add_argument('--c', type=float, nargs='+', default=DEFAULT_C)
    parser.add_argument('--bandwidth-scales', type=float, nargs='+', default=DEFAULT_SCALES)
    parser.add_argument('--correction', choices=['tln','finite-volume','none'], default='tln')
    parser.add_argument('--flow', default='wilson')
    args=parser.parse_args()
    inventory=pd.read_csv(args.inventory)[['coupling','volume','mass']].drop_duplicates()
    root=args.output
    root.mkdir(parents=True, exist_ok=True)
    (root/'scan_settings.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v
        for k,v in vars(args).items()}, indent=2)+'\n')
    bf=SetupBetaFunction(nf=4)
    bf._configure_processing(args.correction, {'s':{'p':5/3,'s':-2/3}}, min(args.times)-.1,
                            max(args.times)+.1, float('-inf'), float('inf'))
    hooks=bf._build_process_hooks()
    completed=[]
    for number, record in enumerate(inventory.to_dict('records'),1):
        key=EnsembleKey(**record)
        print(f'[READ {number}/{len(inventory)}] {key}', flush=True)
        raw=bf._load_ensemble_raw_data(key,[args.flow],hooks,str(args.data_dir))
        print('[NORMALIZE] using the production channel and derivative functions', flush=True)
        rearranged=bf._precombine_rearranged(bf._rearrange(raw))
        measured=bf._build_unaveraged_output([args.flow],raw,rearranged)
        bf.data={key.coupling:{key.volume:{key.mass:measured}}}
        del raw,rearranged
        frame=scan_prepared_histories(bf,root,times=tuple(args.times),r_values=tuple(args.r),
            c_values=tuple(args.c),bandwidth_scales=tuple(args.bandwidth_scales))
        completed.append(frame)
        bf.data={}
        del measured,frame
    combined=pd.concat(completed,ignore_index=True)
    combined.to_csv(root/'lugsail_scan.csv',index=False)
    (root/'SCAN_COMPLETE.json').write_text(json.dumps(dict(ensembles=len(inventory),
        candidates=len(combined),normalization=args.correction,flow=args.flow),indent=2)+'\n')
    print(f'Saved {len(combined)} candidate records for {len(inventory)} ensembles in {root}',flush=True)


if __name__=='__main__':
    main()
