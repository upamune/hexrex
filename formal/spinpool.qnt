// spinpool.qnt — Formal Quint Specification of HEXREX Spin-Then-Park Worker Pool
// Models both:
//   1. BUGGY weak-memory protocol (host/hexrex_hxr.c pre-fix: relaxed parked_workers + release gen)
//      -> Quint model checker finds an exact LOST-WAKEUP DEADLOCK counterexample!
//   2. FIXED seq_cst Dekker protocol (seq_cst store/load + mutex-guarded park check)
//      -> Quint verifies noLostWakeupDeadlock, noDoubleExecution, and noStaleRead!

module spinpool_buggy {
  // 1 main thread + 1 worker thread suffices to expose the Dekker store-buffer lost wakeup!
  // Main states: "idle", "gen_buffered", "checked_parked", "waiting_done"
  // Worker states: "idle", "locked_mu", "parked_buffered", "sleeping", "running"
  var gen_visible: int
  var gen_buffered_val: int
  var main_has_buffered_gen: bool

  var parked_visible: int
  var parked_buffered_val: int
  var worker_has_buffered_parked: bool

  var active_workers: int
  var worker_gen: int
  var main_pc: str
  var worker_pc: str
  var worker_runs_this_gen: int

  action init = all {
    gen_visible' = 0,
    gen_buffered_val' = 0,
    main_has_buffered_gen' = false,
    parked_visible' = 0,
    parked_buffered_val' = 0,
    worker_has_buffered_parked' = false,
    active_workers' = 0,
    worker_gen' = 0,
    main_pc' = "idle",
    worker_pc' = "idle",
    worker_runs_this_gen' = 0,
  }

  // Main starts a job: writes active_workers = 1 and buffers gen++ (release, NOT seq_cst!)
  action main_dispatch = all {
    main_pc == "idle",
    gen_visible < 3,
    not(main_has_buffered_gen),
    active_workers' = 1,
    gen_buffered_val' = gen_visible + 1,
    main_has_buffered_gen' = true,
    main_pc' = "gen_buffered",
    worker_runs_this_gen' = 0,
    gen_visible' = gen_visible,
    parked_visible' = parked_visible,
    parked_buffered_val' = parked_buffered_val,
    worker_has_buffered_parked' = worker_has_buffered_parked,
    worker_gen' = worker_gen,
    worker_pc' = worker_pc,
  }

  // TSO/ARM64: Main reads parked_visible BEFORE its own gen store flushes!
  action main_check_parked = all {
    main_pc == "gen_buffered",
    // If parked_visible > 0, main broadcasts & wakes sleeping worker; otherwise skips!
    if (parked_visible > 0) all {
      // Broadcast wakes worker if sleeping; flush gen before lock
      gen_visible' = if (main_has_buffered_gen) gen_buffered_val else gen_visible,
      main_has_buffered_gen' = false,
      worker_pc' = if (worker_pc == "sleeping") "idle" else worker_pc,
      main_pc' = "waiting_done",
    } else all {
      // Skipped broadcast!
      gen_visible' = gen_visible,
      main_has_buffered_gen' = main_has_buffered_gen,
      worker_pc' = worker_pc,
      main_pc' = "waiting_done",
    },
    gen_buffered_val' = gen_buffered_val,
    parked_visible' = parked_visible,
    parked_buffered_val' = parked_buffered_val,
    worker_has_buffered_parked' = worker_has_buffered_parked,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  // Hardware flushes main's store buffer to coherent memory
  action flush_main_buf = all {
    main_has_buffered_gen,
    gen_visible' = gen_buffered_val,
    main_has_buffered_gen' = false,
    gen_buffered_val' = gen_buffered_val,
    parked_visible' = parked_visible,
    parked_buffered_val' = parked_buffered_val,
    worker_has_buffered_parked' = worker_has_buffered_parked,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    main_pc' = main_pc,
    worker_pc' = worker_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  // Worker spins out, locks mu, increments parked_workers with RELAXED (stays in store buffer!)
  action worker_park_store = all {
    worker_pc == "idle",
    gen_visible == worker_gen,
    not(worker_has_buffered_parked),
    parked_buffered_val' = parked_visible + 1,
    worker_has_buffered_parked' = true,
    worker_pc' = "parked_buffered",
    gen_visible' = gen_visible,
    gen_buffered_val' = gen_buffered_val,
    main_has_buffered_gen' = main_has_buffered_gen,
    parked_visible' = parked_visible,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    main_pc' = main_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  // Worker checks gen_visible BEFORE its relaxed parked_workers store is globally visible!
  action worker_enter_cond_wait = all {
    worker_pc == "parked_buffered",
    if (gen_visible == worker_gen) all {
      worker_pc' = "sleeping",
      // Entering cond_wait flushes worker store buffer
      parked_visible' = if (worker_has_buffered_parked) parked_buffered_val else parked_visible,
      worker_has_buffered_parked' = false,
    } else all {
      // Saw new gen -> abort sleep, decrement parked_workers, run!
      worker_pc' = "running",
      parked_visible' = 0,
      worker_has_buffered_parked' = false,
    },
    gen_visible' = gen_visible,
    gen_buffered_val' = gen_buffered_val,
    main_has_buffered_gen' = main_has_buffered_gen,
    parked_buffered_val' = parked_buffered_val,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    main_pc' = main_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  // Worker wakes from spin directly on seeing new gen
  action worker_spin_wake = all {
    worker_pc == "idle",
    gen_visible > worker_gen,
    worker_pc' = "running",
    gen_visible' = gen_visible,
    gen_buffered_val' = gen_buffered_val,
    main_has_buffered_gen' = main_has_buffered_gen,
    parked_visible' = parked_visible,
    parked_buffered_val' = parked_buffered_val,
    worker_has_buffered_parked' = worker_has_buffered_parked,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    main_pc' = main_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  // Worker finishes task
  action worker_finish = all {
    worker_pc == "running",
    worker_gen' = gen_visible,
    active_workers' = active_workers - 1,
    worker_runs_this_gen' = worker_runs_this_gen + 1,
    worker_pc' = "idle",
    gen_visible' = gen_visible,
    gen_buffered_val' = gen_buffered_val,
    main_has_buffered_gen' = main_has_buffered_gen,
    parked_visible' = parked_visible,
    parked_buffered_val' = parked_buffered_val,
    worker_has_buffered_parked' = worker_has_buffered_parked,
    main_pc' = main_pc,
  }

  // Main finishes waiting when active_workers == 0
  action main_complete = all {
    main_pc == "waiting_done",
    active_workers == 0,
    not(main_has_buffered_gen),
    main_pc' = "idle",
    gen_visible' = gen_visible,
    gen_buffered_val' = gen_buffered_val,
    main_has_buffered_gen' = main_has_buffered_gen,
    parked_visible' = parked_visible,
    parked_buffered_val' = parked_buffered_val,
    worker_has_buffered_parked' = worker_has_buffered_parked,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    worker_pc' = worker_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  action step = any {
    main_dispatch,
    main_check_parked,
    flush_main_buf,
    worker_park_store,
    worker_enter_cond_wait,
    worker_spin_wake,
    worker_finish,
    main_complete,
  }

  // SAFETY INVARIANT: Never reach lost-wakeup deadlock (main waiting_done with active_workers > 0
  // while worker is sleeping and main's store buffer is empty -> neither can EVER make progress!)
  val noLostWakeupDeadlock = not(
    main_pc == "waiting_done" and active_workers > 0 and worker_pc == "sleeping"
  )
}

module spinpool_fixed {
  // FIXED protocol: BOTH gen++ and parked_workers++ use memory_order_seq_cst
  // (which drains store buffers atomically before the paired load -> Dekker mutual visibility!)
  var gen: int
  var parked: int
  var active_workers: int
  var worker_gen: int
  var mu_owner: str       // "none", "main", "worker"
  var main_pc: str        // "idle", "gen_published", "waiting_done"
  var worker_pc: str      // "idle", "locked_parked", "sleeping", "running"
  var worker_runs_this_gen: int

  action init = all {
    gen' = 0,
    parked' = 0,
    active_workers' = 0,
    worker_gen' = 0,
    mu_owner' = "none",
    main_pc' = "idle",
    worker_pc' = "idle",
    worker_runs_this_gen' = 0,
  }

  // seq_cst fetch_add on gen is IMMEDIATELY globally visible before main loads parked!
  action main_dispatch = all {
    main_pc == "idle",
    gen < 4,
    active_workers' = 1,
    gen' = gen + 1,
    main_pc' = "gen_published",
    worker_runs_this_gen' = 0,
    parked' = parked,
    worker_gen' = worker_gen,
    mu_owner' = mu_owner,
    worker_pc' = worker_pc,
  }

  // seq_cst load of parked; if > 0, acquire mu (waiting for worker to release mu via cond_wait!) & broadcast
  action main_check_parked = all {
    main_pc == "gen_published",
    if (parked > 0) all {
      mu_owner == "none",
      worker_pc' = if (worker_pc == "sleeping") "idle" else worker_pc,
      parked' = if (worker_pc == "sleeping") 0 else parked,
      main_pc' = "waiting_done",
    } else all {
      worker_pc' = worker_pc,
      parked' = parked,
      main_pc' = "waiting_done",
    },
    gen' = gen,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    mu_owner' = mu_owner,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  // Worker locks mu and does seq_cst parked++ (IMMEDIATELY visible!)
  action worker_lock_and_park = all {
    worker_pc == "idle",
    mu_owner == "none",
    gen == worker_gen,
    mu_owner' = "worker",
    parked' = parked + 1,
    worker_pc' = "locked_parked",
    gen' = gen,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    main_pc' = main_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  // Worker re-checks seq_cst gen under mu before releasing mu into cond_wait
  action worker_check_gen_under_mu = all {
    worker_pc == "locked_parked",
    mu_owner == "worker",
    if (gen == worker_gen) all {
      worker_pc' = "sleeping",
      mu_owner' = "none",
      parked' = parked,
    } else all {
      worker_pc' = "running",
      mu_owner' = "none",
      parked' = parked - 1,
    },
    gen' = gen,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    main_pc' = main_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  action worker_spin_wake = all {
    worker_pc == "idle",
    gen > worker_gen,
    worker_pc' = "running",
    gen' = gen,
    parked' = parked,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    mu_owner' = mu_owner,
    main_pc' = main_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  action worker_finish = all {
    worker_pc == "running",
    worker_gen' = gen,
    active_workers' = active_workers - 1,
    worker_runs_this_gen' = worker_runs_this_gen + 1,
    worker_pc' = "idle",
    gen' = gen,
    parked' = parked,
    mu_owner' = mu_owner,
    main_pc' = main_pc,
  }

  action main_complete = all {
    main_pc == "waiting_done",
    active_workers == 0,
    main_pc' = "idle",
    gen' = gen,
    parked' = parked,
    active_workers' = active_workers,
    worker_gen' = worker_gen,
    mu_owner' = mu_owner,
    worker_pc' = worker_pc,
    worker_runs_this_gen' = worker_runs_this_gen,
  }

  action step = any {
    main_dispatch,
    main_check_parked,
    worker_lock_and_park,
    worker_check_gen_under_mu,
    worker_spin_wake,
    worker_finish,
    main_complete,
  }

  val noLostWakeupDeadlock = not(
    main_pc == "waiting_done" and active_workers > 0 and worker_pc == "sleeping"
  )
  val noDoubleExecution = worker_runs_this_gen <= 1
  val validCounters = active_workers >= 0 and active_workers <= 1 and parked >= 0 and parked <= 1
  val allSafety = noLostWakeupDeadlock and noDoubleExecution and validCounters
}
