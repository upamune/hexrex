// ufs_lru.qnt — Formal Quint Specification of HEXREX Bounded-RAM UFS LRU Expert Slab Cache
// Models host/hexrex_ufs.c: LRU doubly-linked list + open-addressing hash table + I/O error recovery

module ufs_lru {
  pure val NUM_SLOTS = 3
  pure val HT_SIZE   = 8  // next_pow2(NUM_SLOTS * 2)
  pure val KEYS      = Set(1, 2, 3, 4, 5)

  var slot_valid: int -> bool
  var slot_key: int -> int
  var lru_order: List[int]    // head (MRU) .. tail (LRU), models doubly-linked list
  var ht_keys: Set[int]       // keys indexed in open-addressed hash table
  var hits: int
  var misses: int

  action init = all {
    slot_valid' = 0.to(NUM_SLOTS - 1).mapBy(_ => false),
    slot_key' = 0.to(NUM_SLOTS - 1).mapBy(_ => 0),
    lru_order' = List(2, 1, 0),
    ht_keys' = Set(),
    hits' = 0,
    misses' = 0,
  }

  pure def remove_elem(xs: List[int], x: int): List[int] =
    xs.foldl(List(), (acc, v) => if (v == x) acc else acc.append(v))

  pure def push_front(xs: List[int], x: int): List[int] =
    List(x).concat(xs)

  action access_key(k: int, io_ok: bool): bool = {
    val found_slots = 0.to(NUM_SLOTS - 1).filter(i => slot_valid.get(i) and slot_key.get(i) == k)
    if (found_slots.size() > 0) {
      // Cache HIT
      nondet idx = found_slots.oneOf()
      all {
        hits' = hits + 1,
        misses' = misses,
        lru_order' = push_front(remove_elem(lru_order, idx), idx),
        slot_valid' = slot_valid,
        slot_key' = slot_key,
        ht_keys' = ht_keys,
      }
    } else {
      // Cache MISS: evict LRU tail
      val victim = lru_order[NUM_SLOTS - 1]
      val had_valid = slot_valid.get(victim)
      val old_key = slot_key.get(victim)
      if (io_ok) {
        all {
          misses' = misses + 1,
          hits' = hits,
          slot_valid' = slot_valid.set(victim, true),
          slot_key' = slot_key.set(victim, k),
          lru_order' = push_front(remove_elem(lru_order, victim), victim),
          ht_keys' = (if (had_valid) ht_keys.exclude(Set(old_key)) else ht_keys).union(Set(k)),
        }
      } else {
        // I/O failure on pread_exact: slot invalidated & ht rebuilt
        all {
          misses' = misses + 1,
          hits' = hits,
          slot_valid' = slot_valid.set(victim, false),
          slot_key' = slot_key,
          lru_order' = lru_order,
          ht_keys' = if (had_valid) ht_keys.exclude(Set(old_key)) else ht_keys,
        }
      }
    }
  }

  action step = {
    nondet k = KEYS.oneOf()
    nondet io_ok = Set(true, false).oneOf()
    access_key(k, io_ok)
  }

  val validSlots = 0.to(NUM_SLOTS - 1).filter(i => slot_valid.get(i))
  val validKeySet = validSlots.map(i => slot_key.get(i))

  // Invariant 1: Strictly bounded RAM (at most NUM_SLOTS valid entries)
  val invRamBounded = validSlots.size() <= NUM_SLOTS

  // Invariant 2: LRU list is always a bijection on [0..NUM_SLOTS-1] (no cycles, no lost slots)
  val invLruBijection =
    lru_order.length() == NUM_SLOTS and
    0.to(NUM_SLOTS - 1).forall(i => lru_order.foldl(false, (acc, v) => acc or v == i))

  // Invariant 3: No duplicate keys across distinct valid slots
  val invUniqueKeys = validKeySet.size() == validSlots.size()

  // Invariant 4: Hash table is 100% synchronized with valid slots (even after I/O failures!)
  val invHtSync = ht_keys == validKeySet

  val allSafety = invRamBounded and invLruBijection and invUniqueKeys and invHtSync
}
