## CPU folded HISQ Fourier fields and signed half-link transforms.
## The reconstruction and phase conventions follow _sea_orbits.py and
## docs/research/finite-volume-ordinary-hisq-2026-11-24.md.
import std/[complex, math]
import loop_ordinary_fft_cpu
when defined(gfrgHip):
  import fv_sea_axis_gpu

proc transformSeaField*(shape: array[4, int]; field: var openArray[Complex64];
                        inverse, useGpu: bool) =
  ## Full complex FFT with the same forward and inverse normalization as
  ## NumPy. HIP only holds one bounded batch of lines at a time.
  when defined(gfrgHip):
    if useGpu and field.len >= 65536:
      var inside = 1
      for a in countdown(3, 0):
        let extent = shape[a]
        if extent == 1: continue
        let lines = field.len div extent
        var device = prepareSeaAxis(extent, lines)
        defer: closeSeaAxis(device)
        var axisShape = [1, 1, 1, extent]
        let cpu = ordinaryFourier(axisShape)
        let batch = max(1, device.capacity)
        let useDevice = device.capacity != 0
        let multiplier = if inverse == useDevice: 1.0/float64(extent) else: 1.0
        let scale = if not inverse and not useDevice: float64(extent) else: multiplier
        var tile = newSeq[Complex64](batch*extent)
        for first in countup(0, lines-1, batch):
          let count = min(batch, lines-first)
          for i in 0..<count:
            let j = first+i
            let base = j div inside*inside*extent+j mod inside
            for k in 0..<extent:
              let z = field[base+k*inside]
              tile[i*extent+k] = if inverse: z else: conjugate(z)
          if useDevice: transformSeaAxis(device, tile)
          else: inverseFourier(cpu, tile)
          for i in 0..<count:
            let j = first+i
            let base = j div inside*inside*extent+j mod inside
            for k in 0..<extent:
              let z = tile[i*extent+k]
              field[base+k*inside] = scale*(if inverse: z else: conjugate(z))
        inside *= extent
      return
  let plan = ordinaryFourier(shape)
  if inverse:
    inverseFourier(plan, field)
  else:
    for z in field.mitems: z = conjugate(z)
    inverseFourier(plan, field)
    let scale = float64(field.len)
    for z in field.mitems: z = scale*conjugate(z)
