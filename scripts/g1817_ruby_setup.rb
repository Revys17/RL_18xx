# The setup and the end of the initial auction of recorded 1817 games in the
# REAL Ruby engine, in the shape of engine-rs's `g1817_snapshot` (the setup
# check: tests/test_g1817_setup.py, scripts/g1817_setup_check.py).
#
# usage (the site's fork read-only at /18xx, no network):
#   docker run --rm --network none -v ~/workspace/18xx-next:/18xx:ro -v $PWD/scripts:/probe:ro \
#       -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \
#       ruby /probe/g1817_ruby_setup.rb /out/setup.jsonl /games/*.json
#
# One JSON line per game: {"file", "initial": <state at action 0>,
# "after_auction": <state once the round is no longer the auction, or
# null>, "auction_last_fid": <the file id of the action that ended it>}.
# Players are keyed by SEAT (1-based recorded order) as "player:<seat>"; no
# names are written.
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'

def owner_s(o, seat)
  return nil unless o
  return "player:#{seat[o.id]}" if o.respond_to?(:player?) && o.player?
  return "corp:#{o.id}" if o.respond_to?(:corporation?) && o.corporation?
  return 'market' if o.is_a?(Engine::SharePool)
  return 'bank' if o.is_a?(Engine::Bank)

  o.respond_to?(:id) ? o.id.to_s : o.to_s
end

def snap(g, seat)
  step = g.round.active_step
  ent = step&.current_entity
  ent_s = if ent.nil? then nil
          elsif ent.respond_to?(:player?) && ent.player? then "player:#{seat[ent.id]}"
          else ent.id end
  auc = g.round.steps.find { |s| s.is_a?(Engine::Game::G1817::Step::SelectionAuction) }
  empty = g.empty_auction_slot
  auction = if auc
              aucing = auc.instance_variable_get(:@auctioning)
              {
                'companies' => auc.companies.map(&:id),
                'tiered' => auc.tiered_auction_companies.map { |row| row.map { |c| c == empty ? '' : c.id } },
                'seed_money' => auc.seed_money,
                'auctioning' => aucing&.id,
                'bids' => aucing ? auc.bids[aucing].map { |b| [seat[b.entity.id], b.price] } : nil,
                'active_bidders' => auc.instance_variable_get(:@active_bidders).map { |p| seat[p.id] },
                'biddable' => auc.companies.select { |c| auc.may_bid?(c) }.map(&:id),
              }
            else
              { 'companies' => [], 'tiered' => [], 'seed_money' => nil, 'auctioning' => nil, 'bids' => nil,
                'active_bidders' => [], 'biddable' => [] }
            end
  corps = {}
  g.corporations.each do |c|
    corps[c.id] = {
      'p' => c.share_price&.price,
      'cash' => c.cash,
      'fl' => c.floated?,
      'ipoed' => c.ipoed,
      'closed' => c.closed?,
      'total_shares' => c.total_shares,
      'max_own' => c.max_ownership_percent,
      'tokens' => c.tokens.size,
      'loans' => c.loans.size,
      'tr' => c.trains.map(&:name),
      'shares' => g.shares_for_corporation(c).map { |s| [s.id, s.percent, owner_s(s.owner, seat), s.president] },
    }
  end
  map = g.hexes.map do |h|
    t = h.tile
    [h.id, t.color.to_s, t.cities.map { |c| [c.slots, c.revenue[:yellow]] }, t.towns.map { |x| x.revenue[:yellow] },
     t.offboards.map { |x| x.revenue[:yellow] },
     t.paths.size, t.label&.to_s, t.upgrades.map { |u| [u.cost, u.terrains.map(&:to_s)] },
     h.all_neighbors.map { |d, n| [d, n.id] }.sort, t.borders.select { |b| b.type == :impassable }.map(&:edge).sort]
  end
  {
    'map' => map,
    'round' => g.round.class.name.split('::').last,
    'round_num' => g.round.round_num,
    'step' => step&.class&.name&.split('::')&.last,
    'ent' => ent_s,
    'turn' => g.turn,
    'phase' => g.phase.name,
    'operating_rounds' => g.instance_variable_get(:@operating_rounds),
    'players' => g.players.map do |p|
      { 'id' => seat[p.id], 'cash' => p.cash, 'bankrupt' => !!p.bankrupt, 'passed' => !!p.passed? }
    end,
    'bank' => g.bank.cash,
    'cert_limit' => g.cert_limit,
    'companies' => g.companies.map do |c|
      { 'sym' => c.id, 'value' => c.value, 'owner' => owner_s(c.owner, seat), 'closed' => c.closed? }
    end,
    'pittsburgh_private' => g.pittsburgh_private&.id,
    'auction' => auction,
    'corps' => corps,
    'shares_order' => g.instance_variable_get(:@_shares).keys,
    'market' => g.stock_market.market.flatten.compact.map do |sp|
      [sp.price, sp.types.map(&:to_s), sp.corporations.map(&:id)]
    end,
    'par_prices' => g.stock_market.par_prices.map(&:price),
    'loans' => {
      'available' => g.loans.size,
      'total' => g.instance_variable_get(:@total_loans),
      'future_rate' => g.future_interest_rate,
      'rate' => g.interest_rate,
    },
    'depot' => g.depot.upcoming.map(&:id),
    'finished' => g.finished,
    'game_end_reason' => g.finished ? g.game_end_reason.to_s : nil,
  }
end

out = File.open(ARGV[0], 'w')
ARGV[1..].each do |path|
  data = JSON.parse(File.read(path))
  seat = {}
  data['players'].each_with_index { |p, i| seat[p['id']] = i + 1 }
  row = { 'file' => File.basename(path) }
  begin
    actions = data['actions']
    filtered, = Engine::Game::Base.filtered_actions(actions)
    ids = actions.each_with_index.select { |a, i| filtered[i] && a['type'] != 'message' }.map { |a, _| a['id'] }
    g = Engine::Game.load(data, at_action: 0)
    row['initial'] = snap(g, seat)
    row['after_auction'] = nil
    ids.each do |id|
      g.process_to_action(id)
      if g.exception
        row['exception'] = { 'id' => id, 'message' => g.exception.to_s[0, 200] }
        break
      end
      next if g.round.is_a?(Engine::Round::Auction)

      row['after_auction'] = snap(g, seat)
      row['auction_last_fid'] = id
      break
    end
  rescue StandardError, ScriptError => e
    row['crash'] = "#{e.class}: #{e.message}"[0, 200]
  end
  out.puts row.to_json
end
out.close
