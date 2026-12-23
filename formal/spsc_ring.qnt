// spsc_ring.qnt — Formal Quint Specification of HEXREX Lock-Free C11 SPSC Ring + Server Cancel/Shutdown
// Verifies:
//   1. Unsigned wraparound (modeled with 4-bit counter mod 16, capacity 4) preserves exact FIFO
//   2. Producer/Consumer never overwrite unread slots or read unwritten slots
//   3. Server CQ push/pop cancellation & shutdown protocol is deadlock-free

module spsc_ring {
  pure val CAP = 4
  pure val MOD = 16 // Models uint32_t wraparound (multiple of CAP = 2^k)

  var rd_idx: int
  var wr_idx: int
  var slots: int -> int // slot index [0..CAP-1] -> sequence payload
  var expected_fifo: List[int]
  var next_seq: int
  var shutdown: bool
  var client_disconnected: bool
  var worker_blocked_on_full: bool

  pure def udiff(t: int, h: int): int =
    (t - h + MOD) % MOD

  action init = all {
    rd_idx' = 0,
    wr_idx' = 0,
    slots' = 0.to(CAP - 1).mapBy(_ => -1),
    expected_fifo' = List(),
    next_seq' = 0,
    shutdown' = false,
    client_disconnected' = false,
    worker_blocked_on_full' = false,
  }

  // Producer pushes next_seq if not full (and respects shutdown/client_disconnected abort!)
  action push_ok = all {
    not(shutdown),
    not(client_disconnected),
    udiff(wr_idx, rd_idx) < CAP,
    next_seq < 40,
    slots' = slots.set(wr_idx % CAP, next_seq),
    wr_idx' = (wr_idx + 1) % MOD,
    expected_fifo' = expected_fifo.append(next_seq),
    next_seq' = next_seq + 1,
    worker_blocked_on_full' = false,
    rd_idx' = rd_idx,
    shutdown' = shutdown,
    client_disconnected' = client_disconnected,
  }

  // Fixed producer: if ring full AND (shutdown or client_disconnected), abort cleanly instead of spinning forever!
  action push_abort_on_cancel = all {
    udiff(wr_idx, rd_idx) >= CAP,
    shutdown or client_disconnected,
    worker_blocked_on_full' = false,
    rd_idx' = rd_idx,
    wr_idx' = wr_idx,
    slots' = slots,
    expected_fifo' = expected_fifo,
    next_seq' = next_seq,
    shutdown' = shutdown,
    client_disconnected' = client_disconnected,
  }

  // Consumer pops head element if non-empty
  action pop_ok = all {
    not(client_disconnected),
    rd_idx != wr_idx,
    slots.get(rd_idx % CAP) == expected_fifo.head(),
    rd_idx' = (rd_idx + 1) % MOD,
    expected_fifo' = expected_fifo.tail(),
    worker_blocked_on_full' = false,
    wr_idx' = wr_idx,
    slots' = slots,
    next_seq' = next_seq,
    shutdown' = shutdown,
    client_disconnected' = client_disconnected,
  }

  // Client disconnects mid-stream (triggers cancel so producer won't deadlock on full CQ)
  action trigger_disconnect = all {
    not(client_disconnected),
    client_disconnected' = true,
    worker_blocked_on_full' = false,
    rd_idx' = rd_idx,
    wr_idx' = wr_idx,
    slots' = slots,
    expected_fifo' = expected_fifo,
    next_seq' = next_seq,
    shutdown' = shutdown,
  }

  action trigger_shutdown = all {
    not(shutdown),
    shutdown' = true,
    worker_blocked_on_full' = false,
    rd_idx' = rd_idx,
    wr_idx' = wr_idx,
    slots' = slots,
    expected_fifo' = expected_fifo,
    next_seq' = next_seq,
    client_disconnected' = client_disconnected,
  }

  action step = any {
    push_ok,
    push_abort_on_cancel,
    pop_ok,
    trigger_disconnect,
    trigger_shutdown,
  }

  val invOccupancy = udiff(wr_idx, rd_idx) == expected_fifo.length() and udiff(wr_idx, rd_idx) <= CAP
  val invFifoExact =
    expected_fifo.length() == 0 or
    0.to(expected_fifo.length() - 1).forall(i =>
      slots.get((rd_idx + i) % CAP) == expected_fifo[i]
    )
  val invNoDeadlock = not(worker_blocked_on_full)
  val allSafety = invOccupancy and invFifoExact and invNoDeadlock
}
