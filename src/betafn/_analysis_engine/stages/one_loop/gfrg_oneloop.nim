## Shared C ABI for the toolkit's binary64 finite-volume normalization.
## The Python caller owns all input and output buffers.
when not defined(useMalloc):
  {.error: "Compile the Python-callable one-loop library with -d:useMalloc for foreign worker threads".}
when not defined(gcAtomicArc):
  {.error: "Compile the one-loop library with --mm:atomicArc. Its worker threads share the request plans".}
import loop_normalization_run

proc fv_native_abi*(): cint {.exportc, dynlib, cdecl, raises: [].} = 3

when defined(gfrgHip):
  import device_probe

proc fv_gpu_devices*(): cint {.exportc, dynlib, cdecl, raises: [].} =
  when defined(gfrgHip):
    return gfrgHipDeviceCount()
  else:
    return 0
