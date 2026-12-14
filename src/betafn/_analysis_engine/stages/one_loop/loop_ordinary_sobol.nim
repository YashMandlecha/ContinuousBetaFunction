## Historical SciPy Sobol scrambles with NumPy's SeedSequence and PCG64.
## Joe–Kuo directions are shared with loop_sobol. The legacy 30-bit ordinary
## and 52-bit compact coordinates are exact binary fractions.
##
## Algorithm sources:
##   NumPy Developers, numpy/random/bit_generator.pyx and pcg64.h
##   https://github.com/numpy/numpy/tree/main/numpy/random (BSD-3-Clause)
##   Melissa O'Neill, PCG XSL RR 128/64 (MIT), https://www.pcg-random.org/
##   SciPy Developers, scipy/stats/_sobol.pyx (BSD-3-Clause)
##   https://github.com/scipy/scipy/blob/main/scipy/stats/_sobol.pyx
import std/bitops
import loop_sobol

const
  OrdinaryBits = 30
  integerMask = 0xffffffff'u64
  multiplierHigh = 0x2360ed051fc65da4'u64
  multiplierLow = 0x4385df649fccf645'u64

type
  DoubleWord = tuple[high,low:uint64]
  ScrambleGenerator = object
    state, increment: DoubleWord
    cached: uint32
    useCache: bool
  LegacySobol* = object
    dimensions, bits: int
    used: uint64
    inversePeriod: float64
    values: array[SobolDimensions,uint64]
    directions: array[SobolDimensions,array[SobolBits,uint64]]

func plus(a,b: DoubleWord): DoubleWord =
  result.low = a.low+b.low
  result.high = a.high+b.high+uint64(result.low < a.low)

func multiply(a,b: DoubleWord): DoubleWord =
  let lower = (a.low and integerMask)*(b.low and integerMask)
  let left = (a.low shr 32)*(b.low and integerMask)
  let right = (a.low and integerMask)*(b.low shr 32)
  let carry = (lower shr 32)+(left and integerMask)+(right and integerMask)
  result.low = (carry shl 32) or (lower and integerMask)
  result.high = (a.low shr 32)*(b.low shr 32)+(left shr 32)+(right shr 32)+
                (carry shr 32)+a.high*b.low+a.low*b.high

proc mixSeedWord(value: uint32; state: var uint32; constant: uint32): uint32 =
  let mixed = value xor state
  state *= constant
  let product = mixed*state
  product xor (product shr 16)

func diffuse(left,right: uint32): uint32 =
  let difference = 0xca01f9dd'u32*left-0x4973f715'u32*right
  difference xor (difference shr 16)

proc seedWords(seed: uint64; stratum: int64; spawn: openArray[uint32]): array[4,uint64] =
  var entropy: seq[uint32]
  entropy.add uint32(seed and integerMask)
  if seed > integerMask: entropy.add uint32(seed shr 32)
  if stratum >= 0:
    let group = uint64(stratum)
    entropy.add uint32(group and integerMask)
    if group > integerMask: entropy.add uint32(group shr 32)
  if spawn.len != 0:
    if entropy.len < 4: entropy.setLen(4)
    entropy.add spawn
  var pool: array[4,uint32]
  var state = 0x43b0d7e5'u32
  for i in 0..3:
    let word = if i < entropy.len: entropy[i] else: 0'u32
    pool[i] = mixSeedWord(word,state,0x931e8875'u32)
  for i in 0..3:
    for j in 0..3:
      if i != j:
        pool[j] = diffuse(pool[j],mixSeedWord(pool[i],state,0x931e8875'u32))
  for i in 4..<entropy.len:
    for j in 0..3:
      pool[j] = diffuse(pool[j],mixSeedWord(entropy[i],state,0x931e8875'u32))
  state = 0x8b51f9dd'u32
  for i in 0..7:
    let word = mixSeedWord(pool[i mod 4],state,0x58f38ded'u32)
    result[i div 2] = result[i div 2] or (uint64(word) shl (32*(i mod 2)))

proc advance(engine: var ScrambleGenerator) =
  engine.state = plus(multiply(engine.state,(multiplierHigh,multiplierLow)),engine.increment)

proc scrambleGenerator(seed: uint64; stratum: int64; spawn: openArray[uint32]): ScrambleGenerator =
  let words = seedWords(seed,stratum,spawn)
  result.increment.high = (words[2] shl 1) or (words[3] shr 63)
  result.increment.low = (words[3] shl 1) or 1'u64
  result.state = plus(result.increment,(words[0],words[1]))
  advance(result)

proc nextBit(generator: var ScrambleGenerator): uint32 =
  # Uniform integer selection below 2 is a high-bit multiply-and-shift.
  # PCG64 exposes the lower 32-bit word before the upper word.
  if generator.useCache:
    generator.useCache = false
    return generator.cached shr 31
  generator.advance()
  let high = generator.state.high
  let mixed = high xor generator.state.low
  let rotation = int(high shr 58)
  let value = rotateRightBits(mixed,rotation)
  generator.useCache = true
  generator.cached = uint32(value shr 32)
  uint32((value shr 31) and 1'u64)

proc legacySobol(dimensions, bits: int; seed: uint64; stratum: int64;
                 spawn: openArray[uint32]; scrambled: bool): LegacySobol =
  result.dimensions = dimensions
  result.bits = bits
  result.inversePeriod = 1.0/float64(1'u64 shl bits)
  let plain = initSobol(dimensions,0,scrambled=false)
  if not scrambled:
    for dimension in 0..<dimensions:
      for j in 0..<bits: result.directions[dimension][j] =
        plain.sobolDirectionWord(dimension,j) shr (SobolBits-bits)
    return
  var random = scrambleGenerator(seed,stratum,spawn)
  for dimension in 0..<dimensions:
    for j in 0..<bits:
      result.values[dimension] = result.values[dimension] or (uint64(random.nextBit()) shl j)
  for dimension in 0..<dimensions:
    var matrix: array[SobolBits,uint64]
    for row in 0..<bits:
      for column in 0..<bits:
        # NumPy's uint64 bounded fill also uses the 32-bit generator for
        # an inclusive range of one, so both widths consume these bits.
        let bit = random.nextBit()
        if column <= row:
          let keep = if column == row: 1'u32 else: bit
          matrix[row] = matrix[row] or (uint64(keep) shl (bits-1-column))
    for j in 0..<bits:
      let word = plain.sobolDirectionWord(dimension,j) shr (SobolBits-bits)
      var value = 0'u64
      for row in 0..<bits:
        let digit = uint64(countSetBits(word and matrix[row]) and 1)
        value = value or (digit shl (bits-1-row))
      result.directions[dimension][j] = value

proc residualSobol*(dimension: int; seed: uint64; stratum = -1'i64): LegacySobol =
  if stratum < 0: legacySobol(dimension,OrdinaryBits,seed,stratum,[],true)
  else: legacySobol(dimension,OrdinaryBits,seed,stratum,[0'u32],true)

proc compactRaySobol*(seed: uint64): LegacySobol =
  legacySobol(7,52,seed,-1,[],true)

proc fv_loop_residual_sobol_draw*(stream: ptr LegacySobol; count: int64;
                                  output: ptr UncheckedArray[float64]): cint =
  if count < 0 or count > int64(1'u64 shl stream.bits)-int64(stream.used): return 1
  let shape = stream.dimensions
  for row in 0..<int(count):
    for j in 0..<shape: output[row*shape+j] = float64(stream.values[j])*stream.inversePeriod
    inc stream.used
    let change = countTrailingZeroBits(stream.used)
    if change < stream.bits:
      for j in 0..<shape:
        stream.values[j] = stream.values[j] xor stream.directions[j][change]
