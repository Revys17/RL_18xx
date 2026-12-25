Small 1822-family cases for `src/site/g1822/tests_log.rs`, cut from rl18xx-next's dev site (:9301, 2026-12-25) and
anonymized as `g1871_cases`: players renumbered 1..n in seat order and named "Player n" (actions' player `entity`,
`purchase_for` and `borrow_from` renumbered with them), `user` and `created_at` dropped, message, log and program
`reason` texts blanked; the game's seed and its (empty) optional rules kept.

- `acquisitions_1384.json`: 1822PNW dev game 1384 (5 bots) up to its action 1505: GNR acquires minor 19 (@1310, two
  shares and money), CPR the bid-box minor 3 (@1472) and NP the regional railway C (@1505), each from the bank's side
  (`a_minor_acquisition_is_logged_as_ruby_does`).
- `acquisition_1372.json`: 1822CA dev game 1372 (4 bots) up to its action 1655: CNoR acquires minor 8 for one share,
  its owner paying the difference, the minor's station replaced (`a_minor_acquisition_is_logged_as_ruby_does`).
