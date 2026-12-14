## Sobol directions for dimensions 1–11 from Joe and Kuo, SIAM J. Sci.
## Comput. 30 (2008), 2635–2654, doi:10.1137/070709359, new-joe-kuo-6.21201.
## The request-local rule uses a binary lower-triangular linear scramble
## and digital shift. SplitMix64 (Steele, Lea and Flood, OOPSLA 2014)
## supplies reproducible scramble bits. No global random state is used.
import std/bitops

const
  SobolBits* = 52
  SobolDimensions* = 11
  polynomials = [1'u64, 3, 7, 11, 13, 19, 25, 37, 41, 47, 55]
  numerators = [
    [0'u64, 0, 0, 0, 0], [1'u64, 0, 0, 0, 0], [1'u64, 3, 0, 0, 0],
    [1'u64, 3, 1, 0, 0], [1'u64, 1, 1, 0, 0], [1'u64, 1, 3, 3, 0],
    [1'u64, 3, 5, 13, 0], [1'u64, 1, 5, 5, 17], [1'u64, 1, 5, 5, 5],
    [1'u64, 1, 7, 11, 19], [1'u64, 1, 5, 1, 1]
  ]
  digitMask = (1'u64 shl SobolBits) - 1

type SobolStream* = object
  dimensions: int
  cursor: uint64
  point: array[SobolDimensions, uint64]
  directions: array[SobolDimensions, array[SobolBits, uint64]]

func mix(value: uint64): uint64 {.inline.} =
  let a = (value xor (value shr 30)) * 0xbf58476d1ce4e5b9'u64
  let b = (a xor (a shr 27)) * 0x94d049bb133111eb'u64
  b xor (b shr 31)

proc nextBits(state: var uint64): uint64 {.inline.} =
  state += 0x9e3779b97f4a7c15'u64
  mix(state)

func scramble(value: uint64; rows: array[SobolBits, uint64]): uint64 =
  for i, row in rows:
    result = result or (uint64(countSetBits(value and row) and 1) shl i)

proc initSobol*(dimensions: int; seed: uint64; scrambled = true): SobolStream =
  if dimensions < 1 or dimensions > SobolDimensions:
    raise newException(ValueError, "unsupported Sobol dimension")
  result.dimensions = dimensions
  var state = seed
  for d in 0 ..< dimensions:
    var direction: array[SobolBits, uint64]
    if d == 0:
      for j in 0 ..< SobolBits:
        direction[j] = 1'u64 shl (SobolBits - 1 - j)
    else:
      let polynomial = polynomials[d]
      let degree = 63 - countLeadingZeroBits(polynomial)
      for j in 0 ..< degree:
        direction[j] = numerators[d][j] shl (SobolBits - 1 - j)
      for j in degree ..< SobolBits:
        var v = direction[j-degree] xor (direction[j-degree] shr degree)
        for k in 1 ..< degree:
          if ((polynomial shr (degree-k)) and 1'u64) != 0:
            v = v xor direction[j-k]
        direction[j] = v
    if scrambled:
      result.point[d] = nextBits(state) and digitMask
      var rows: array[SobolBits, uint64]
      for bit in 0 ..< SobolBits:
        let leading = digitMask xor ((2'u64 shl bit) - 1)
        rows[bit] = (nextBits(state) and leading) or (1'u64 shl bit)
      for j, v in direction:
        result.directions[d][j] = scramble(v, rows)
    else:
      result.directions[d] = direction

func sobolDirectionWord*(plain: SobolStream; dimension, bit: int): uint64 =
  plain.directions[dimension][bit]
