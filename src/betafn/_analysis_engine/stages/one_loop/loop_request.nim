## Shared input and numerical evidence for the finite-volume divisor.
import std/tables

type
  LoopNumericalError* = object of CatchableError

  EnergyOperator* = enum
    energyPlaquette, energySymanzik, energyClover

  SeaSpecies* = object
    mass*: float64
    twists*: array[4, float64]
    multiplicity*: int

  LoopRequest* = object
    extents*: array[4, int]
    gaugeC1*, flowC1*, aMu*, coefficientAtol*: float64
    times*: seq[float64]
    observables*: seq[EnergyOperator]
    sea*: seq[SeaSpecies]
    stratifiedCubics*, useGpu*: bool
    workers*: int

  AngularWork* = object
    level*, radialCheckLevel*: int
    radialOrders*: array[2, int]
    replicates*, boundedRemainder*, absoluteReplicates*: seq[seq[float64]]
    levelChange*, radialIndicator*, indicator*: seq[float64]
    residual*: ref AngularWork

  CompactRows* = object
    logSquared*, logarithmic*, constant*: seq[float64]
    constantIndicator*, logarithmicIndicator*, partitionScale*: seq[float64]
    partition*, insertion*: AngularWork

  OrdinaryRows* = object
    raw*, constantIndicator*, change*: seq[float64]
    bosonicReplicates*, seaReplicates*: seq[seq[float64]]
    level*: int
    stratumCounts*: seq[int]
    timeMeanBound*, timeIndicatorBound*: seq[float64]
    localTimeBound*, seaTimeBound*, actionSquareTimeBound*: seq[float64]
    source*: string

  CenterRows* = object
    a3*, z1*, inner*: Table[string, seq[float64]]
    innerConstant*, constantIndicator*: seq[float64]
    logSquared*, logarithmic*: seq[float64]
    order*: int
