## Bounded HIP inverse transforms and periodic products for Wilson cubics.
## The kernels apply the same finite sums as loop_ordinary_fft_cpu.nim and
## fv_position.nim, with no external FFT workspace.
import std/[complex, math]
import gfrg_hip, loop_ordinary_grid, loop_request

const
  lanes = 128
  tileColumns = 4
  maximumWorkspace = 64*1024*1024

type
  DeviceData[T] = ptr UncheckedArray[T]
  ComplexNumber {.bycopy.} = object
    re, im: float64
  DeviceGrid {.bycopy.} = object
    periods, strides: array[4, cint]
    volume: cint
  Buffer[T] = object
    data: DeviceData[T]
    count: int
  CubicDevice* = object
    grid: DeviceGrid
    phaseStart: array[4, int]
    stream: HipStream
    bytes: int
    first, second, roots: Buffer[ComplexNumber]
    left, right, products, coefficient: Buffer[float64]
    outer, inner, offsets: Buffer[int64]

template gpuIndex: untyped =
  (blockIdx.x*blockDim.x+threadIdx.x).int

proc FourierAxis(source, dest, roots: DeviceData[ComplexNumber];
                 length, period, stride, firstRoot: cint) {.hippoGlobal.} =
  let cell = gpuIndex
  if cell >= length: return
  let k = cell div stride mod period
  let base = cell-k*stride
  var totalRe, totalIm = 0.0
  for j in 0..<period:
    let input = source[base+j*stride]
    let weight = roots[firstRoot+(j*k) mod period]
    totalRe = totalRe+input.re*weight.re-input.im*weight.im
    totalIm = totalIm+input.re*weight.im+input.im*weight.re
  dest[cell].re = totalRe/float64(period)
  dest[cell].im = totalIm/float64(period)

proc periodicAddress(grid: DeviceGrid; coordinates: array[4,int];
                     lines: DeviceData[int64]; row: int): int {.hippoDeviceInline.} =
  result = int(lines[5*row])*int(grid.volume)
  for axis in 0..3:
    let n = int(grid.periods[axis])
    let x = coordinates[axis]+int(lines[5*row+axis+1])
    result = result+(if x < n: x else: x-n)*int(grid.strides[axis])

proc positionProducts(grid: DeviceGrid; left, right: DeviceData[float64];
                      groups: cint; outer, offsets, inner: DeviceData[int64];
                      coefficients, output: DeviceData[float64]) {.hippoGlobal.} =
  let cell = gpuIndex
  if cell >= grid.volume: return
  var x {.noinit.}: array[4,int]
  for axis in 0..3: x[axis] = cell div grid.strides[axis] mod grid.periods[axis]
  var total = 0.0
  for group in 0..<groups:
    var work = 0.0
    for row in int(offsets[group])..<int(offsets[group+1]):
      work = work+coefficients[row]*left[periodicAddress(grid,x,inner,row)]
    total = total+work*right[periodicAddress(grid,x,outer,group)]
  output[cell] = total

template checked(call: untyped) =
  block:
    let status = call
    if status != hipSuccess:
      raise newException(LoopNumericalError, "ordinary Wilson cubic HIP failure (" & $status & ")")

proc reserve[T](device: ptr CubicDevice; buf: var Buffer[T]; count: int) =
  if count <= buf.count: return
  let bytes = count*sizeof(T)
  if bytes > maximumWorkspace-device.bytes+buf.count*sizeof(T):
    raise newException(LoopNumericalError, "ordinary Wilson cubic HIP workspace exceeds 64 MiB")
  if buf.data != nil:
    checked hipFree(buf.data)
    device.bytes -= buf.count*sizeof(T)
    buf.data = nil
    buf.count = 0
  checked hipMalloc(cast[ptr pointer](addr buf.data), csize_t(bytes))
  buf.count = count
  device.bytes += bytes

proc upload[T](device: ptr CubicDevice; buf: var Buffer[T]; data: pointer; count: int) =
  reserve(device,buf,count)
  checked hipMemcpyAsync(buf.data,data,csize_t(count*sizeof(T)),hipMemcpyHostToDevice,device.stream)

proc destroyCubicDevice*(device: ptr CubicDevice) =
  if device == nil: return
  if device.stream != nil: discard hipStreamSynchronize(device.stream)
  for _, buf in fieldPairs(device[]):
    when compiles(buf.data):
      if buf.data != nil: discard hipFree(buf.data)
  if device.stream != nil: discard hipStreamDestroy(device.stream)
  dealloc(device)

proc createCubicDevice*(shape: MomentumIndex): ptr CubicDevice =
  let device = create(CubicDevice)
  if device == nil:
    raise newException(LoopNumericalError, "cannot allocate the ordinary Wilson cubic HIP request")
  var ready = false
  defer:
    if not ready: destroyCubicDevice(device)
  var stride = 1
  for axis in countdown(3,0):
    if stride > high(cint).int div shape[axis] div tileColumns:
      raise newException(LoopNumericalError, "ordinary Wilson cubic HIP grid exceeds native index range")
    device.grid.periods[axis] = cint(shape[axis])
    device.grid.strides[axis] = cint(stride)
    stride *= shape[axis]
  device.grid.volume = cint(stride)
  var roots: seq[ComplexNumber]
  for axis, period in shape:
    device.phaseStart[axis] = roots.len
    for k in 0..<period:
      let angle = (2*PI/float64(period))*float64(k)
      roots.add ComplexNumber(re: cos(angle), im: sin(angle))
  checked hipStreamCreateWithFlags(addr device.stream, hipStreamNonBlocking)
  device.upload(device.roots,ptrData(roots),roots.len)
  checked hipStreamSynchronize(device.stream)
  ready = true
  result = device

proc blocks(count: int): uint32 =
  uint32((count+lanes-1) div lanes)

proc inverseCubicDevice*(device: ptr CubicDevice; field: var openArray[Complex64]; columns: int) =
  static: doAssert sizeof(Complex64) == sizeof(ComplexNumber)
  let volume = int(device.grid.volume)
  for first in countup(0,columns-1,tileColumns):
    let length = min(tileColumns,columns-first)*volume
    let count = cint(length)
    let host = addr field[first*volume]
    device.upload(device.first,host,length)
    device.reserve(device.second,length)
    var source = device.first.data
    var destination = device.second.data
    for axis in countdown(3,0):
      let n = device.grid.periods[axis]
      let stride = device.grid.strides[axis]
      let base = cint(device.phaseStart[axis])
      checked hippoLaunchKernel(FourierAxis,newDim3(blocks(length)),newDim3(lanes),
        0,device.stream,hippoArgs(source,destination,device.roots.data,count,n,stride,base))
      swap(source,destination)
    checked hipMemcpyAsync(host,source,csize_t(length*sizeof(Complex64)),hipMemcpyDeviceToHost,device.stream)
    checked hipStreamSynchronize(device.stream)

proc productCubicDevice*(device: ptr CubicDevice; left, right: openArray[float64];
                         outer, starts, inner: openArray[int64];
                         weights: openArray[float64]; output: var openArray[float64]) =
  device.upload(device.left,ptrData(left),left.len)
  device.upload(device.right,ptrData(right),right.len)
  device.upload(device.outer,ptrData(outer),outer.len)
  device.upload(device.offsets,ptrData(starts),starts.len)
  device.upload(device.inner,ptrData(inner),inner.len)
  device.upload(device.coefficient,ptrData(weights),weights.len)
  device.reserve(device.products,output.len)
  let groups = cint(starts.len-1)
  checked hippoLaunchKernel(positionProducts,newDim3(blocks(output.len)),newDim3(lanes),
    0,device.stream,hippoArgs(device.grid,device.left.data,device.right.data,
      groups,device.outer.data,device.offsets.data,device.inner.data,
      device.coefficient.data,device.products.data))
  checked hipMemcpyAsync(ptrData(output),device.products.data,csize_t(output.len*sizeof(float64)),
                        hipMemcpyDeviceToHost,device.stream)
  checked hipStreamSynchronize(device.stream)
