# The setup and the initial auction of recorded 1871 games in the REAL Ruby
# engine, in the shape of engine-rs's `g1871_snapshot` (the setup check:
# tests/test_g1871_setup.py, scripts/g1871_setup_check.py).
#
# usage (tobymao/18xx master read-only at /18xx -- 1871's reference,
# docs/RUST_PORT_1817_1871_1846.md "13. Port log (1871)" -- no network):
#   docker run --rm --network none -e ENGINE_LOG_LEVEL=3 -v <tobymao clone>:/18xx:ro \
#       -v $PWD/scripts:/probe:ro -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \
#       ruby /probe/g1871_ruby_setup.rb /out/setup.jsonl /games/*.json
# (or `@<list file>` with one game path per line, for a whole corpus)
#
# One JSON line per game: {"file", "initial": <state at action 0, with the
# map>, "after_auction": <state once the round is no longer the auction, or
# null>, "auction_last_fid": <the file id of the action that ended it>,
# "auction": [<state after each auction action, keyed by file id>], "stock":
# [<state after each action of the first stock round but the last>],
# "sr_end": <the state at the first stock round's end, taken as Ruby starts
# the operating round (`operating_round`, after `reorder_players` and the
# round counter; before the operating round's setup), as the engine's
# `g1871_park_at_operating_round` stops>, "stock_last_fid": <the file id of
# the action that ended the first stock round>}. Players are keyed by SEAT
# (1-based recorded order) as "player:<seat>", the Union Bank as "player:-1";
# no names are written.
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'

def owner_s(g, o, seat)
  return nil unless o
  return 'player:-1' if o == g.union_bank
  return "player:#{seat[o.id]}" if o.respond_to?(:player?) && o.player?
  return "corp:#{o.id}" if o.respond_to?(:corporation?) && o.corporation?
  return 'market' if o.is_a?(Engine::SharePool)
  return 'bank' if o.is_a?(Engine::Bank)

  o.respond_to?(:id) ? o.id.to_s : o.to_s
end

def token_loc(t)
  t.used && t.city ? "#{t.city.hex.id}-#{t.city.hex.tile.cities.index(t.city)}" : nil
end

def cell(sp)
  sp ? [sp.price, sp.coordinates[0], sp.coordinates[1]] : nil
end

def sid_of(g, seat, p)
  return nil unless p
  return -1 if p == g.union_bank

  seat[p.id]
end

def turn_acts(g)
  return [] unless g.round.is_a?(Engine::Game::G1871::Round::Stock)

  g.round.current_actions.map do |a|
    case a
    when Engine::Action::BuyShares then "buy:#{a.bundle.corporation.id}"
    when Engine::Action::SellShares then "sell:#{a.bundle.corporation.id}:#{a.bundle.percent}"
    when Engine::Action::Par then "par:#{a.corporation.id}"
    when Engine::Action::Split then "split:#{a.corporation.id}"
    else 'exchange'
    end
  end
end

def snap(g, seat, with_map: true)
  step = g.round.active_step
  ent = step&.current_entity
  ent_s = if ent.nil? then nil
          elsif ent == g.union_bank then 'player:-1'
          elsif ent.respond_to?(:player?) && ent.player? then "player:#{seat[ent.id]}"
          else ent.id end
  real = g.players.reject { |p| p == g.union_bank }
  auction = g.round.steps.find { |s| s.is_a?(Engine::Game::G1871::Step::Auction) }
  sid = ->(p) { p ? seat[p.id] : nil }
  auc = if auction
          a = auction.auctioning
          {
            'companies' => auction.companies.map(&:id),
            'auctioning' => a&.id,
            'auctioneer' => sid.call(auction.instance_variable_get(:@auctioneer)),
            'player1' => sid.call(auction.instance_variable_get(:@player1)),
            'player2' => sid.call(auction.instance_variable_get(:@player2)),
            'receiver' => sid.call(auction.instance_variable_get(:@receiver)),
            'bids' => a ? auction.bids[a].map { |b| [seat[b.entity.id], b.price] } : [],
          }
        else
          { 'companies' => [], 'auctioning' => nil, 'auctioneer' => nil, 'player1' => nil, 'player2' => nil,
            'receiver' => nil, 'bids' => [] }
        end
  corps = {}
  g.corporations.each do |c|
    sp = c.share_price
    corps[c.id] = {
      'p' => sp&.price,
      'cell' => cell(sp),
      'stack' => sp ? sp.corporations.index(c) : nil,
      'par' => cell(c.par_price),
      'cash' => c.cash,
      'fl' => c.floated?,
      'ipoed' => c.ipoed,
      'closed' => c.closed?,
      'owner' => owner_s(g, c.owner, seat),
      'full_name' => c.full_name,
      'operated' => c.operated?,
      'float_percent' => c.float_percent,
      'capitalization' => c.capitalization.to_s,
      'tokens' => c.tokens.map { |t| token_loc(t) },
      'tr' => c.trains.map(&:id),
      'companies' => c.companies.map(&:id),
      'shares' => g.shares_for_corporation(c).map do |s|
        [s.id, s.percent, owner_s(g, s.owner, seat), s.president, s.buyable]
      end,
      'holders' => c.share_holders.map { |o, p| [owner_s(g, o, seat), p] },
      # each holder's certificates in its own order (shares_by_corporation)
      'owner_order' => (g.players + [g.share_pool] + g.corporations).each_with_object({}) do |h, m|
        ids = h.shares_by_corporation[c].map(&:id)
        m[owner_s(g, h, seat)] = ids unless ids.empty?
      end,
    }
  end
  city_tokens = {}
  reservations = {}
  blockers = {}
  g.hexes.each do |h|
    cities = h.tile.cities.map { |c| c.tokens.map { |t| t&.corporation&.id } }
    city_tokens[h.id] = cities unless cities.flatten.compact.empty?
    h.tile.cities.each_with_index do |c, i|
      reservations["#{h.id}##{i}"] = c.reservations.map { |r| r&.id } unless c.reservations.empty?
    end
    b = h.tile.blockers.map(&:id)
    blockers[h.id] = b unless b.empty?
  end
  map = if with_map
          g.hexes.map do |h|
            t = h.tile
            [h.id, t.color.to_s, t.cities.map { |c| [c.slots, c.revenue[:yellow]] }, t.towns.map { |x| x.revenue[:yellow] },
             t.offboards.map { |x| x.revenue[:yellow] },
             t.paths.size, t.label&.to_s, t.upgrades.map { |u| [u.cost, u.terrains.map(&:to_s)] },
             h.all_neighbors.map { |d, n| [d, n.id] }.sort, t.borders.select { |b| b.type == :impassable }.map(&:edge).sort]
          end
        end
  {
    'map' => map,
    'round' => g.round.class.name.split('::').last,
    'round_num' => g.round.round_num,
    'step' => step&.class&.name&.split('::')&.last,
    'ent' => ent_s,
    'turn' => g.turn,
    'round_counter' => g.instance_variable_get(:@round_counter),
    'phase' => g.phase.name,
    'players' => real.map { |p| { 'id' => seat[p.id], 'cash' => p.cash, 'passed' => !!p.passed? } },
    'order' => real.map { |p| seat[p.id] },
    'pass_order' => (g.round.pass_order || []).map { |p| seat[p.id] },
    'ub' => { 'cash' => g.union_bank.cash, 'shares' => g.union_bank.shares.map(&:id).sort },
    'bank' => g.bank.cash,
    'cert_limit' => g.cert_limit,
    'priority' => sid_of(g, seat, g.priority_deal_player),
    'last_to_act' => sid_of(g, seat, g.round.last_to_act),
    'bank_bought' => g.round.respond_to?(:bank_bought) ? !!g.round.bank_bought : false,
    'current_actions' => turn_acts(g),
    'players_sold' => (if g.round.is_a?(Engine::Game::G1871::Round::Stock)
                         g.round.players_sold.reject { |_, m| m.empty? }.to_h do |p, m|
                           [owner_s(g, p, seat), m.to_h { |c, w| [c.id, w.to_s] }]
                         end
                       else
                         {}
                       end),
    'companies' => g.companies.map do |c|
      { 'sym' => c.id, 'value' => c.value, 'revenue' => c.revenue, 'owner' => owner_s(g, c.owner, seat),
        'closed' => c.closed? }
    end,
    'player_companies' => real.reject { |p| p.companies.empty? }.to_h { |p| [seat[p.id].to_s, p.companies.map(&:id)] },
    'piles' => real.reject { |p| p.unsold_companies.empty? }.to_h { |p| [seat[p.id].to_s, p.unsold_companies.map(&:id)] },
    'auction' => auc,
    'corporations' => g.corporations.map(&:id),
    'mainline' => g.mainline.id,
    'shortline' => g.shortline.id,
    'random_corporation' => g.random_corporation.id,
    'peir_corporation_shares' => g.peir_corporation_shares,
    'peir_company_shares' => g.peir_company_shares,
    'peir_shares' => g.peir_shares.map(&:id),
    'corps' => corps,
    'tranches' => g.tranches.map { |t| t.map { |c| c&.id } },
    'current_tranch_index' => g.current_tranch_index,
    'par_prices' => g.stock_market.par_prices.map { |p| cell(p) },
    'city_tokens' => city_tokens,
    'reservations' => reservations,
    'blockers' => blockers,
    'depot' => g.depot.upcoming.map(&:id),
    'rand' => g.instance_variable_get(:@rand),
    'finished' => g.finished,
  }
end

# The first stock round's end, as Ruby starts the operating round
# (Game::Base#new_operating_round calls `operating_round` after
# `reorder_players` and the round counter; the operating round's setup
# follows): what the engine's `g1871_park_at_operating_round` stops at.
module SrEndHook
  def operating_round(round_num)
    if $capture_sr_end && @round.is_a?(Engine::Game::G1871::Round::Stock) && !$sr_end
      s = snap(self, $seat, with_map: false)
      s['round'] = 'Operating'
      s['round_num'] = round_num
      s['step'] = nil
      s['ent'] = nil
      s['pass_order'] = []
      s['last_to_act'] = nil
      s['bank_bought'] = false
      s['current_actions'] = []
      s['players_sold'] = {}
      s['priority'] = sid_of(self, $seat, @players.reject { |p| p == @union_bank }.first)
      $sr_end = s
    end
    super
  end
end
if __FILE__ == $PROGRAM_NAME
Engine::Game::G1871::Game.prepend(SrEndHook)
out = File.open(ARGV[0], 'w')
# the games: paths, or "@<list file>" naming one path per line
paths = ARGV[1..].flat_map { |a| a.start_with?('@') ? File.readlines(a[1..], chomp: true).reject(&:empty?) : [a] }
paths.each do |path|
  data = JSON.parse(File.read(path))
  seat = {}
  data['players'].each_with_index { |p, i| seat[p['id'] || p['name']] = i + 1 }
  $seat = seat
  $capture_sr_end = false
  $sr_end = nil
  row = { 'file' => File.basename(path), 'auction' => [], 'stock' => [] }
  begin
    actions = data['actions']
    filtered, = Engine::Game::Base.filtered_actions(actions)
    ids = actions.each_with_index.select { |a, i| filtered[i] && a['type'] != 'message' }.map { |a, _| a['id'] }
    g = Engine::Game.load(data, at_action: 0)
    row['initial'] = snap(g, seat)
    row['after_auction'] = nil
    in_auction = true
    $capture_sr_end = true
    ids.each do |id|
      g.process_to_action(id)
      if g.exception
        row['exception'] = { 'id' => id, 'message' => g.exception.to_s[0, 200] }
        break
      end
      if in_auction
        if g.round.is_a?(Engine::Game::G1871::Round::Auction)
          s = snap(g, seat, with_map: false)
          s['fid'] = id
          row['auction'] << s
          next
        end
        in_auction = false
        row['auction_last_fid'] = id
        if $sr_end
          # (the first stock round ended as it began: nobody could act)
          row['after_auction'] = $sr_end
          row['sr_end'] = $sr_end
          row['stock_last_fid'] = id
          break
        end
        row['after_auction'] = snap(g, seat, with_map: false)
        next
      end
      if $sr_end
        row['sr_end'] = $sr_end
        row['stock_last_fid'] = id
        break
      end
      break unless g.round.is_a?(Engine::Game::G1871::Round::Stock)

      s = snap(g, seat, with_map: false)
      s['fid'] = id
      row['stock'] << s
    end
  rescue StandardError, ScriptError => e
    row['crash'] = "#{e.class}: #{e.message}"[0, 200]
  end
  out.puts row.to_json
end
out.close
end
