Small 1871 cases for `src/site/g1871/tests.rs`, cut from the 2026-10 scrape of 18xx.games (RL_18xx
`human_games/scrape_2026_10/The_Old_Prince_1871`, not in the repository) or from rl18xx-next's dev site, and
anonymized: players renumbered 1..n in seat order and named "Player n" (actions' player `entity`, `purchase_for` and
`borrow_from` renumbered with them), `user` and `created_at` dropped, message, log and program `reason` texts blanked;
the game's seed and its (empty) optional rules kept.

- `emr_reserved_264026.json`: game 264026 (3 players) up to its action 358, the Shortline A's emergency issue of A_2,
  A_5 and A_3 (Ruby's `emergency_issuable_bundles`: its buyable treasury shares) while A_7 and A_8 are still reserved
  as exchange shares (`an_emergency_issue_sells_the_buyable_treasury_shares_only`).
- `auction_two_sales_1378.json`: rl18xx-next dev game 1378 (3 bots; :9301, 2026-12-25) up to its action 52, Player 3's
  $45 bid that wins Merchants and Co. and then, inside the same move, the forced buy of PEIR - Alberton - 2 at $80
  (`an_auction_move_selling_two_companies_logs_each_sale_at_its_price`).
