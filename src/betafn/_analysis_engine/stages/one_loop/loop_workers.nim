## Share independent lattice jobs among the worker threads of a request.
## Every job writes only to its own output. The caller reduces the outputs
## in job order, so the result does not depend on the number of workers.
import std/[atomics, locks]
import loop_request

type
  JobBody* = proc (index: int) {.closure.}
  Shared = object
    body: ptr JobBody
    count: int
    next: Atomic[int]
    failed: Atomic[bool]
    lock: Lock
    failure: string

proc work(shared: ptr Shared) {.thread.} =
  while not shared.failed.load:
    let index = shared.next.fetchAdd(1)
    if index >= shared.count: break
    try:
      {.cast(gcsafe).}:
        shared.body[](index)
    except Exception as exc:
      withLock shared.lock:
        if not shared.failed.load:
          shared.failure = exc.msg
          shared.failed.store(true)

proc orderedJobs*(count, workers: int; body: JobBody) =
  ## Call body(0) .. body(count-1), each exactly once, on at most `workers` threads.
  if count <= 0: return
  if min(workers,count) <= 1:
    for index in 0..<count: body(index)
    return
  var shared: Shared
  var call = body
  shared.body = addr call
  shared.count = count
  initLock(shared.lock)
  var pool = newSeq[Thread[ptr Shared]](min(workers,count)-1)
  for thread in pool.mitems: createThread(thread,work,addr shared)
  work(addr shared)
  joinThreads(pool)
  deinitLock(shared.lock)
  if shared.failed.load: raise newException(LoopNumericalError,shared.failure)
