# Per-action state dump of a recorded 18xx.games game in the REAL Ruby
# engine (tobymao/18xx), for Rust-vs-Ruby divergence hunting — any title
# (scripts/ruby_diff.py drives it inside the ruby:3.2-slim image).
#
# usage: ruby ruby_dump.rb <game.json> <out.jsonl>
#
# One JSON line per processed FILE action id (Ruby's own undo/redo
# filtering, messages skipped), via Game#process_to_action — so lines are
# keyed by the ids in the file, never by a renumbered index. The last line
# is {"final": true, ...} with Ruby's result and game_end_reason; a line
# {"id": N, "exception": ...} marks where Ruby itself rejects the record.
# Players are keyed by SEAT (1-based recorded order) — no names.
#
# RUBY_LOADING=1 processes every action with `@loading` on, as Game.load
# does: the state after each action is the one the server rebuilds before
# it accepts the next (it loads the stored actions, then processes the new
# one live). Without it each action is processed live, as the server
# processes a posted action: live-only checks (lay rotation, track
# restrictions, token / merge connectivity) run and compute graphs, and a
# graph computed there can latch Graph#route_info (1822: a lay's rotation
# check on the pre-lay map kept a Route step the next load skips).
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'
require_relative 'ruby_shims'

data = JSON.parse(File.read(ARGV[0]))
out = File.open(ARGV[1], 'w')
actions = data['actions']
filtered, = Engine::Game::Base.filtered_actions(actions)
ids = actions.each_with_index.select { |a, i| filtered[i] && a['type'] != 'message' }.map { |a, _| a['id'] }
seat = {}
data['players'].each_with_index { |p, i| seat[p['id']] = i + 1 }

g = Engine::Game.load(data, at_action: 0)
g.instance_variable_set(:@loading, true) if ENV['RUBY_LOADING'] == '1'
title = data['title'].to_s

def snap(g, id, seat, title)
  step = g.round.active_step rescue nil
  ent = (step&.current_entity rescue nil) || (g.current_entity rescue nil)
  corps = {}
  g.corporations.each do |c|
    row = {
      'p' => c.share_price&.price,
      'cash' => c.cash,
      'fl' => c.floated?,
      'tr' => c.trains.map(&:name),
    }
    row['loans'] = c.loans.size if c.respond_to?(:loans)
    corps[c.name] = row
  end
  row = {
    'id' => id,
    'round' => g.round.class.name.split('::').last,
    'step' => step&.class&.name&.split('::')&.last,
    'ent' => (if ent.respond_to?(:player?) && ent.player? && seat[ent.id] then "Player #{seat[ent.id]}" elsif ent.respond_to?(:company?) && ent.company? then ent.id else ent&.name end),
    'phase' => g.phase.name,
    'corps' => corps,
    'pcash' => g.players.to_h { |p| [seat[p.id] || p.id, p.cash] },
    'finished' => g.finished,
    'bank' => g.bank.cash,
  }
  if title == '1817'
    # 1817 (scripts/ruby_diff.py's 1817 arm): sizes, signed certificates with Ruby's ids, the rate, the loans
    # left, the companies' owners, the auction's seed money.
    own = lambda do |o|
      if o.respond_to?(:player?) && o.player? then "player:#{seat[o.id]}"
      elsif o.respond_to?(:corporation?) && o.corporation? then "corp:#{o.id}"
      elsif o.is_a?(Engine::SharePool) then 'market'
      else o&.name end
    end
    g.corporations.each do |c|
      corps[c.name]['size'] = c.total_shares
      corps[c.name]['shares'] = g.shares_for_corporation(c).map { |sh| [sh.id, sh.percent, own.call(sh.owner)] }
    end
    row['interest'] = g.interest_rate
    row['loans_left'] = g.loans.size
    auc = g.round.steps.find { |st| st.is_a?(Engine::Game::G1817::Step::SelectionAuction) }
    row['seed_money'] = auc&.seed_money
    row['companies'] = g.companies.reject(&:closed?).select(&:owner).to_h { |c| [c.id, own.call(c.owner)] }
    # the stock round's stage: each corporation's tokens (where each stands), its president, the players' order
    # and passes
    row['corp_tokens'] = g.corporations.to_h do |c|
      [c.name, c.tokens.map { |t| t.city ? "#{t.city.hex.id}-#{t.city.index}" : nil }]
    end
    row['corp_owner'] = g.corporations.to_h { |c| [c.name, c.owner ? own.call(c.owner) : nil] }
    row['order'] = g.players.map { |p| seat[p.id] }
    row['passed'] = g.players.select(&:passed?).map { |p| seat[p.id] }
    # the operating round's stage: the laid tiles (name and rotation), the hexes' assignments (mines, ranches,
    # bridges), each corporation's trains by id, the depot's head and discards
    row['tiles'] = g.hexes.reject { |h| h.tile.preprinted }.to_h { |h| [h.id, "#{h.tile.name}@#{h.tile.rotation}"] }
    row['assigned'] = g.hexes.reject { |h| h.assignments.empty? }.to_h { |h| [h.id, h.assignments.keys.map(&:to_s).sort] }
    row['train_ids'] = g.corporations.to_h { |c| [c.name, c.trains.map(&:id)] }
    row['depot'] = g.depot.upcoming.first(3).map(&:id) + g.depot.discarded.map { |t| "d:#{t.id}" }
  end
  if title == '1846'
    # 1846 (scripts/ruby_diff.py's 1846 arm): the draft's deck in order and every player's picks (hidden in the UI,
    # whole in the engine), the removals, Ruby's RNG state, the companies' owners and prices, the minors, the
    # players' order and passes, the cert limit, each corporation's trains by id.
    own = lambda do |o|
      if o.nil? then nil
      elsif o.respond_to?(:player?) && o.player? then "player:#{seat[o.id]}"
      elsif (o.respond_to?(:corporation?) && o.corporation?) || (o.respond_to?(:minor?) && o.minor?) then "corp:#{o.id}"
      elsif o.is_a?(Engine::SharePool) then 'market'
      else o.respond_to?(:name) ? o.name : o.to_s end
    end
    draft = g.round.steps.find { |st| st.is_a?(Engine::Game::G1846::Step::DraftDistribution) }
    row['deck'] = draft ? draft.companies.map(&:id) : []
    row['choices'] = draft ? draft.choices.map { |p, cs| [seat[p.id], cs.map(&:id)] } : []
    row['removals'] = (g.instance_variable_get(:@removals) || []).map(&:id)
    row['rand'] = g.instance_variable_get(:@rand)
    row['companies'] = g.companies.reject(&:closed?).select(&:owner).to_h { |c| [c.id, own.call(c.owner)] }
    row['prices'] = g.companies.reject(&:closed?).to_h { |c| [c.id, c.min_bid] }
    row['minors'] = g.minors.to_h do |m|
      [m.id, { 'owner' => own.call(m.owner), 'cash' => m.cash, 'fl' => m.floated?, 'closed' => m.closed?,
               'tr' => m.trains.map(&:id) }]
    end
    row['order'] = g.players.map { |p| seat[p.id] }
    row['passed'] = g.players.select(&:passed?).map { |p| seat[p.id] }
    row['cert_limit'] = g.cert_limit
    row['train_ids'] = g.corporations.to_h { |c| [c.name, c.trains.map(&:id)] }
    row['depot'] = g.depot.upcoming.first(3).map(&:id) + g.depot.discarded.map { |t| "d:#{t.id}" }
    # the stock round's stage: each corporation's certificates (Ruby's ids, percents, owners), its share_holders hash
    # (which the receivership certificate buy, R17, can make drift from the certificates), its president, tokens and
    # par state, and its place in its market cell's stack (the operating order's tie-break)
    row['shares'] = g.corporations.to_h do |c|
      [c.name, g.shares_for_corporation(c).map { |sh| [sh.id, sh.percent, own.call(sh.owner)] }]
    end
    row['holders'] = g.corporations.to_h { |c| [c.name, c.share_holders.map { |k, v| [own.call(k), v] }] }
    row['corp_owner'] = g.corporations.to_h { |c| [c.name, own.call(c.owner)] }
    row['corp_tokens'] = g.corporations.to_h do |c|
      [c.name, c.tokens.map { |t| t.city ? "#{t.city.hex.id}-#{t.city.index}" : nil }]
    end
    row['ipoed'] = g.corporations.select(&:ipoed).map(&:name)
    row['cells'] = g.corporations.select(&:share_price).to_h do |c|
      [c.name, [c.share_price.price, c.share_price.corporations.index(c)]]
    end
    # the operating round's stage: the laid tiles (name and rotation), the hexes' and the corporations' / minors'
    # assignments
    row['tiles'] = g.hexes.reject { |h| h.tile.preprinted }.to_h { |h| [h.id, "#{h.tile.name}@#{h.tile.rotation}"] }
    assigned = g.hexes.reject { |h| h.assignments.empty? }.to_h { |h| [h.id, h.assignments.keys.map(&:to_s).sort] }
    (g.corporations + g.minors).each do |c|
      assigned["corp:#{c.id}"] = c.assignments.keys.map(&:to_s).sort unless c.assignments.empty?
    end
    row['assigned'] = assigned
  end
  if title == 'The Old Prince 1871'
    # 1871 (scripts/ruby_diff.py's 1871 arm): Ruby's RNG state, the piles and the auction (the unsold companies in
    # order, the company up, [auctioneer, bidder 1, bidder 2, receiver], the bids), the companies' owners and values
    # (the Union Bank company's value follows the Union Bank's worth), the players' order, passes and the stock
    # round's pass order, the Union Bank (id -1: cash, shares), each corporation's certificates, share_holders,
    # president, ipoed and cell (with its place in the stack), the PEIR's shares, the tranches, the par prices.
    own = lambda do |o|
      if o.nil? then nil
      elsif o == g.union_bank then 'player:-1'
      elsif o.respond_to?(:player?) && o.player? then "player:#{seat[o.id]}"
      elsif o.respond_to?(:corporation?) && o.corporation? then "corp:#{o.id}"
      elsif o.is_a?(Engine::SharePool) then 'market'
      else o.respond_to?(:name) ? o.name : o.to_s end
    end
    sid = ->(p) { p ? seat[p.id] : nil }
    real = g.players.reject { |p| p == g.union_bank }
    row['rand'] = g.instance_variable_get(:@rand)
    row['piles'] = real.reject { |p| p.unsold_companies.empty? }.to_h { |p| [seat[p.id].to_s, p.unsold_companies.map(&:id)] }
    auc = g.round.steps.find { |st| st.is_a?(Engine::Game::G1871::Step::Auction) }
    row['auction'] = if auc
                       a = auc.auctioning
                       { 'companies' => auc.companies.map(&:id), 'auctioning' => a&.id,
                         'players' => %i[@auctioneer @player1 @player2 @receiver].map { |v| sid.call(auc.instance_variable_get(v)) },
                         'bids' => a ? auc.bids[a].map { |b| [seat[b.entity.id], b.price] } : [] }
                     else
                       { 'companies' => [], 'auctioning' => nil, 'players' => [nil, nil, nil, nil], 'bids' => [] }
                     end
    row['companies'] = g.companies.reject(&:closed?).select(&:owner).to_h { |c| [c.id, own.call(c.owner)] }
    row['values'] = g.companies.reject(&:closed?).to_h { |c| [c.id, c.value] }
    row['order'] = real.map { |p| seat[p.id] }
    row['passed'] = real.select(&:passed?).map { |p| seat[p.id] }
    row['pass_order'] = (g.round.pass_order || []).map { |p| seat[p.id] }
    row['ub'] = { 'cash' => g.union_bank.cash, 'shares' => g.union_bank.shares.map(&:id).sort }
    row['shares'] = g.corporations.to_h do |c|
      [c.name, g.shares_for_corporation(c).map { |sh| [sh.id, sh.percent, own.call(sh.owner)] }]
    end
    row['holders'] = g.corporations.to_h { |c| [c.name, c.share_holders.map { |k, v| [own.call(k), v] }] }
    row['corp_owner'] = g.corporations.to_h { |c| [c.name, own.call(c.owner)] }
    row['ipoed'] = g.corporations.select(&:ipoed).map(&:name)
    row['cells'] = g.corporations.select(&:share_price).to_h do |c|
      sp = c.share_price
      [c.name, [sp.price, sp.coordinates[0], sp.coordinates[1], sp.corporations.index(c)]]
    end
    row['peir_shares'] = g.peir_shares.map(&:id)
    row['tranches'] = g.tranches.map { |t| t.map { |c| c&.id } }
    row['par_prices'] = g.stock_market.par_prices.map { |p| [p.price, p.coordinates[0], p.coordinates[1]] }
    row['depot'] = g.depot.upcoming.first(3).map(&:id)
    # the operating round's stage: the laid tiles (name and rotation), every city's tokens by slot, each
    # corporation's trains by id (an obsolete one starred), its tokens and its companies, the closed and the
    # operated corporations, the depot's size, the bankrupt players, the stock round's split state
    row['tiles'] = g.hexes.reject { |h| h.tile.preprinted }.to_h { |h| [h.id, "#{h.tile.name}@#{h.tile.rotation}"] }
    tok = {}
    g.hexes.each do |h|
      cities = h.tile.cities.map { |c| c.tokens.map { |t| t&.corporation&.id } }
      tok[h.id] = cities unless cities.flatten.compact.empty?
    end
    row['tokens'] = tok
    row['train_ids'] = g.corporations.to_h { |c| [c.name, c.trains.map { |t| t.obsolete ? "#{t.id}*" : t.id }] }
    row['corp_tokens'] = g.corporations.to_h do |c|
      [c.name, c.tokens.map { |t| t.city ? "#{t.city.hex.id}-#{t.city.index}" : nil }]
    end
    row['corp_companies'] = g.corporations.reject { |c| c.companies.empty? }.to_h { |c| [c.name, c.companies.map(&:id)] }
    row['closed'] = g.corporations.select(&:closed?).map(&:name)
    row['operated'] = g.corporations.select(&:operated?).map(&:name)
    row['depot_n'] = g.depot.upcoming.size
    row['bankrupt'] = real.select(&:bankrupt).map { |p| seat[p.id] }
    sr = g.round.is_a?(Engine::Game::G1871::Round::Stock) ? g.round : nil
    row['split'] = sr ? [sr.instance_variable_get(:@split) || 0, sr.split_corporation&.id, sr.split_branch&.id] : nil
  end
  if title.start_with?('1822')
    row['debt'] = g.players.to_h { |p| [seat[p.id] || p.id, p.debt] }
    row['order'] = g.players.map { |p| seat[p.id] }
    row['depot'] = g.depot.upcoming.first(3).map(&:id)
    # city tokens by slot, for the hexes that hold any (ruby_diff --tokens)
    if ENV['DUMP_TOKENS']
      tok = {}
      g.hexes.each do |h|
        cities = h.tile.cities.map { |c| c.tokens.map { |t| t&.corporation&.id } }
        tok[h.id] = cities unless cities.flatten.compact.empty?
      end
      row['tokens'] = tok
    end
    row['companies'] = g.companies.reject(&:closed?).select(&:owner).to_h do |c|
      o = c.owner
      oname = o.player? ? "player:#{seat[o.id]}" : (o.respond_to?(:corporation?) && o.corporation? ? "corp:#{o.id}" : o.name)
      [c.id, oname]
    end
  end
  row
end

ids.each do |id|
  g.process_to_action(id)
  if g.exception
    out.puts({ 'id' => id, 'exception' => g.exception.to_s[0, 300] }.to_json)
    break
  end
  out.puts snap(g, id, seat, title).to_json
end
result = (g.result rescue {}) || {}
out.puts({ 'final' => true, 'finished' => g.finished,
           'result' => result.to_h { |pid, v| [seat[pid.to_i] || seat[pid] || pid, v] },
           'game_end_reason' => g.game_end_reason.to_s }.to_json)
out.close
