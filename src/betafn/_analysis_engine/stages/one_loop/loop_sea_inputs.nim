## A sea species resolved in lattice units, with seam phases in turns.
import std/math

type
  SeaTwist* = array[4, float64]
  NativeSeaSpecies* = object
    mass*, epsilon*: float64
    power*: int64
    twist*: SeaTwist

proc nearbyint(x: float64): float64 {.importc, header: "<math.h>", noSideEffect.}

func centeredSeaTwist*(theta: float64): float64 {.inline.} = theta-nearbyint(theta)

func seaSheetTwist*(species: NativeSeaSpecies; sheet: int): SeaTwist =
  const phases = [0.0, 1.0/3, -1.0/3]
  var label = sheet
  for axis in countdown(3, 0):
    result[axis] = centeredSeaTwist(species.twist[axis]+phases[label mod 3])
    label = label div 3

func seaDispersion*(k, z: float64): float64 {.inline.} =
  let s = sin(k)
  s*(1+z*s*s)

func wrapSeaIndex*(index, n: int): int {.inline.} =
  let rem = index mod n
  if rem < 0: rem+n else: rem
