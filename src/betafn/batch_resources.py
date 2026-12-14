"""Resource checks shared by the configurable notebook batch entry point."""
import os


def resolve_workers(requested=None, environ=None):
    env = os.environ if environ is None else environ
    allocated = env.get('SLURM_CPUS_PER_TASK')
    budget = int(allocated) if allocated is not None else (os.cpu_count() or 1)
    if budget < 1:
        raise ValueError('SLURM_CPUS_PER_TASK must be positive')
    workers = int(requested) if requested is not None else (budget if allocated else 1)
    if workers < 1 or workers > budget:
        raise ValueError(f'Workers must lie in [1,{budget}] for this allocation')
    if int(env.get('SLURM_NTASKS', '1')) != 1:
        raise ValueError('This process-pool pipeline requires one SLURM task; MPI is not implemented')
    if int(env.get('SLURM_JOB_NUM_NODES', '1')) != 1:
        raise ValueError('This pipeline supports one node, not distributed workers')
    return workers, budget


def apply_worker_budget(namespace, workers, budget):
    """Set all connected pools unless their counts were explicitly overridden."""
    overrides = namespace['_RUN_OVERRIDES']
    for name in ('HYBRID_MAX_WORKERS', 'HYBRID_CONTINUUM_WORKERS', 'CHIRAL_SCALE_WORKERS'):
        value = overrides.get(name, workers)
        if type(value) is not int or not 1 <= value <= budget:
            raise ValueError(f'{name} must be a positive integer <= allocated CPUs ({budget})')
        namespace[name] = value
    options = dict(namespace['COMPACTIFIED_OPTIONS'])
    explicit = overrides.get('COMPACTIFIED_OPTIONS', {})
    options['workers'] = explicit.get('workers', workers)
    if type(options['workers']) is not int or not 1 <= options['workers'] <= budget:
        raise ValueError('Toolkit workers exceed the allocation or are invalid')
    namespace['COMPACTIFIED_OPTIONS'] = options
    # Configuration consumes this before the run stage.
    if namespace['ANALYSIS_METHOD'] == 'compactified':
        from .toolkit_analysis import make_joint_configuration
        namespace['toolkit_configuration'] = make_joint_configuration(
            namespace['toolkit'], windows=namespace['COMPACTIFIED_FLOW_WINDOWS'],
            flow=namespace['FLOW'], operators=namespace['OBSERVABLES'], **options)


def require_batch_threads(environ=None):
    env = os.environ if environ is None else environ
    if 'SLURM_JOB_ID' not in env:
        return
    names = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'NUMBA_NUM_THREADS')
    bad = [name for name in names if env.get(name) != '1']
    if bad:
        raise ValueError('Set numerical thread limits before Python starts: ' + ', '.join(bad))
