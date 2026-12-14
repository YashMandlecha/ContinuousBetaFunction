## HIP-only adaptation of Hippo's device pragmas, launch arguments and
## runtime bindings (Andrew Brower, https://github.com/monofuel/hippo,
## fb44097a2890a9fe929315a84b81547f42890392, MIT; see HIPPO-LICENSE.txt).
## Kernel launches return HIP status so C ABI callers can release resources.
import std/macros

const hipHeader = "<hip/hip_runtime.h>"

type
  HipStream* {.importcpp: "hipStream_t", header: hipHeader.} = pointer
  HipError* = cint
  HipMemcpyKind* {.importcpp: "hipMemcpyKind", header: hipHeader, size: sizeof(cint).} = enum
    hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice
  Dim3* {.importcpp: "dim3", header: hipHeader, bycopy.} = object
    x*, y*, z*: uint32

const
  hipSuccess* = 0.cint
  hipErrorInvalidValue* = 1.cint
  hipErrorOutOfMemory* = 2.cint
  hipStreamNonBlocking* = 1.cuint

proc newDim3*(x: uint32 = 1; y: uint32 = 1; z: uint32 = 1): Dim3 {.importcpp: "dim3(@)", header: hipHeader.}
var
  blockIdx* {.importc, nodecl, header: hipHeader.}: Dim3
  blockDim* {.importc, nodecl, header: hipHeader.}: Dim3
  gridDim* {.importc, nodecl, header: hipHeader.}: Dim3
  threadIdx* {.importc, nodecl, header: hipHeader.}: Dim3

proc hipSyncthreads*() {.importcpp: "__syncthreads()", header: hipHeader.}
proc hipMalloc*(p: ptr pointer; size: csize_t): cint {.importcpp: "hipMalloc(@)", header: hipHeader.}
proc hipFree*(p: pointer): cint {.importcpp: "hipFree(@)", header: hipHeader.}
proc hipGetLastError*(): cint {.importcpp: "hipGetLastError()", header: hipHeader.}
proc hipGetDeviceCount*(p: ptr cint): cint {.importcpp: "hipGetDeviceCount(@)", header: hipHeader.}
proc hipGetDevice*(p: ptr cint): cint {.importcpp: "hipGetDevice(@)", header: hipHeader.}
proc hipSetDevice*(n: cint): cint {.importcpp: "hipSetDevice(@)", header: hipHeader.}
proc hipDeviceSynchronize*(): cint {.importcpp: "hipDeviceSynchronize()", header: hipHeader.}
proc hipStreamCreate*(s: ptr HipStream): cint {.importcpp: "hipStreamCreate(@)", header: hipHeader.}
proc hipStreamCreateWithFlags*(s: ptr HipStream; flags: cuint): cint {.importcpp: "hipStreamCreateWithFlags(@)", header: hipHeader.}
proc hipStreamDestroy*(s: HipStream): cint {.importcpp: "hipStreamDestroy(@)", header: hipHeader.}
proc hipStreamSynchronize*(s: HipStream): cint {.importcpp: "hipStreamSynchronize(@)", header: hipHeader.}
proc hipMemcpy*(dst, src: pointer; size: csize_t; kind: HipMemcpyKind): cint {.importcpp: "hipMemcpy(@)", header: hipHeader.}
proc hipMemcpyAsync*(dst, src: pointer; size: csize_t; kind: HipMemcpyKind; s: HipStream): cint {.importcpp: "hipMemcpyAsync(@)", header: hipHeader.}
proc hipMemsetAsync*(dst: pointer; value: cint; size: csize_t; s: HipStream): cint {.importcpp: "hipMemsetAsync(@)", header: hipHeader.}
proc hipLaunchKernel(fn: pointer; grid, threads: Dim3; args: ptr pointer;
                     sharedBytes: csize_t; stream: HipStream): cint {.importcpp: "hipLaunchKernel(@)", header: hipHeader.}

proc deviceDecl(fn: NimNode; declaration: string; inlined: bool): NimNode =
  expectKind(fn, nnkProcDef)
  if inlined: fn.addPragma(ident"inline")
  fn.addPragma(newColonExpr(ident"codegenDecl", newLit(declaration)))
  result = quote do:
    {.push stackTrace: off, checks: off.}
    `fn`
    {.pop.}

macro hippoGlobal*(fn: untyped): untyped =
  deviceDecl(fn, "__global__ $# $#$#", false)

macro hippoDeviceInline*(fn: untyped): untyped =
  deviceDecl(fn, "__device__ static inline $# $#$#", true)

macro hippoHostDeviceInline*(fn: untyped): untyped =
  deviceDecl(fn, "__host__ __device__ static inline $# $#$#", true)

macro hippoShared*(v: untyped): untyped =
  result = quote do:
    {.push noinit, codegenDecl: "__shared__ $# $#".}
    `v`
    {.pop.}

proc dynamicSharedPtr(): pointer {.importcpp: "({ extern __shared__ __align__(16) char __hippo_dyn_smem[]; (void*)__hippo_dyn_smem; })", header: hipHeader, nodecl.}
template hippoDynamicShared*(T: typedesc): ptr UncheckedArray[T] =
  cast[ptr UncheckedArray[T]](dynamicSharedPtr())

macro hippoArgs*(args: varargs[untyped]): untyped =
  ## Pass addressable values of the kernel parameter types, valid through launch.
  result = newNimNode(nnkBracket)
  for arg in args:
    result.add(quote do: cast[pointer](unsafeAddr `arg`))

template hippoLaunchKernel*(kernel: untyped; gridDim, blockDim: Dim3;
                            sharedMemBytes: csize_t; stream: HipStream; args: untyped): cint =
  block:
    var kernelArgs = args
    hipLaunchKernel(cast[pointer](kernel), gridDim, blockDim,
                    cast[ptr pointer](addr kernelArgs[0]), sharedMemBytes, stream)
