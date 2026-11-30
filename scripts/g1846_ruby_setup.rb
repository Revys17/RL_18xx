# The setup and the end of the draft of recorded 1846 games in the REAL Ruby
# engine, in the shape of engine-rs's `g1846_snapshot` (the setup check:
# tests/test_g1846_setup.py, scripts/g1846_setup_check.py).
#
# usage (the site's fork read-only at /18xx, no network):
#   docker run --rm --network none -v ~/workspace/18xx-next:/18xx:ro -v $PWD/scripts:/probe:ro \
#       -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \
#       ruby /probe/g1846_ruby_setup.rb /out/setup.jsonl /games/*.json
# (or `@<list file>` with one game path per line, for a whole corpus)
#
# One JSON line per game: {"file", "initial": <state at action 0>,
# "after_draft": <state once the round is no longer the draft, or null>,
# "draft_last_fid": <the file id of the action that ended it>, "draft":
# [<state after each draft action, keyed by file id>]}. Players are keyed by
# SEAT (1-based recorded order) as "player:<seat>"; no names are written.
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'

def owner_s(o, seat)
  return nil unless o
  return "player:#{seat[o.id]}" if o.respond_to?(:player?) && o.player?
  return "corp:#{o.id}" if (o.respond_to?(:corporation?) && o.corporation?) || (o.respond_to?(:minor?) && o.minor?)
  return 'market' if o.is_a?(Engine::SharePool)
  return 'bank' if o.is_a?(Engine::Bank)

  o.respond_to?(:id) ? o.id.to_s : o.to_s
end

def token_loc(t)
  t.used && t.city ? "#{t.city.hex.id}-#{t.city.hex.tile.cities.index(t.city)}" : nil
end

def snap(g, seat, with_map: true)
  step = g.round.active_step
  ent = step&.current_entity
  ent_s = if ent.nil? then nil
          elsif ent.respond_to?(:player?) && ent.player? then "player:#{seat[ent.id]}"
          else ent.id end
  draft = g.round.steps.find { |s| s.is_a?(Engine::Game::G1846::Step::DraftDistribution) }
  removals = g.instance_variable_get(:@removals) || []
  corps = {}
  g.corporations.each do |c|
    corps[c.id] = {
      'p' => c.share_price&.price,
      'cash' => c.cash,
      'fl' => c.floated?,
      'ipoed' => c.ipoed,
      'closed' => c.closed?,
      'owner' => owner_s(c.owner, seat),
      'tokens' => c.tokens.map { |t| token_loc(t) },
      'token_prices' => c.tokens.map(&:price),
      'tr' => c.trains.map(&:id),
      'shares' => g.shares_for_corporation(c).map { |s| [s.id, s.percent, owner_s(s.owner, seat), s.president] },
      'abilities' => c.all_abilities.map { |a| a.type.to_s },
    }
  end
  removed_corps = {}
  removals.select { |e| e.respond_to?(:corporation?) && e.corporation? }.each do |c|
    removed_corps[c.id] = { 'tokens' => c.tokens.map { |t| token_loc(t) }, 'abilities' => c.all_abilities.map { |a| a.type.to_s } }
  end
  minors = {}
  g.minors.each do |m|
    minors[m.id] = {
      'owner' => owner_s(m.owner, seat),
      'cash' => m.cash,
      'fl' => m.floated?,
      'closed' => m.closed?,
      'tr' => m.trains.map(&:id),
      'tokens' => m.tokens.map { |t| token_loc(t) },
    }
  end
  city_tokens = {}
  reservations = {}
  tile_reservations = {}
  icons = {}
  g.hexes.each do |h|
    cities = h.tile.cities.map { |c| c.tokens.map { |t| t&.corporation&.id } }
    city_tokens[h.id] = cities unless cities.flatten.compact.empty?
    h.tile.cities.each_with_index do |c, i|
      reservations["#{h.id}##{i}"] = c.reservations.map { |r| r&.id } unless c.reservations.empty?
    end
    tile_reservations[h.id] = h.tile.reservations.map(&:id) unless h.tile.reservations.empty?
    names = h.tile.icons.map(&:name)
    icons[h.id] = names unless names.empty?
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
  removal_log = g.log.map { |l| l.respond_to?(:message) ? l.message : l.to_s }
                 .select { |m| m.start_with?('Removing ') }
                 .map { |m| m.sub('Removing ', '').split(', ') }
  {
    'map' => map,
    'round' => g.round.class.name.split('::').last,
    'round_num' => g.round.round_num,
    'step' => step&.class&.name&.split('::')&.last,
    'ent' => ent_s,
    'turn' => g.turn,
    'phase' => g.phase.name,
    'operating_rounds' => g.instance_variable_get(:@operating_rounds),
    'round_counter' => g.instance_variable_get(:@round_counter),
    'players' => g.players.map do |p|
      { 'id' => seat[p.id], 'cash' => p.cash, 'bankrupt' => !!p.bankrupt, 'passed' => !!p.passed? }
    end,
    'order' => g.players.map { |p| seat[p.id] },
    'bank' => g.bank.cash,
    'bank_broken' => g.bank.broken?,
    'cert_limit' => g.cert_limit,
    'companies' => g.companies.map do |c|
      { 'sym' => c.id, 'value' => c.value, 'min_bid' => c.min_bid, 'owner' => owner_s(c.owner, seat), 'closed' => c.closed? }
    end,
    'player_companies' => g.players.reject { |p| p.companies.empty? }.to_h { |p| [seat[p.id].to_s, p.companies.map(&:id)] },
    'draft' => {
      'deck' => draft ? draft.companies.map(&:id) : [],
      'choices' => draft ? draft.choices.map { |p, cs| [seat[p.id], cs.map(&:id)] } : [],
      'draw_size' => draft ? draft.instance_variable_get(:@draw_size) : 0,
    },
    'removals' => removals.map(&:id),
    'removal_log' => removal_log,
    'corporations' => g.corporations.map(&:id),
    'corps' => corps,
    'removed_corps' => removed_corps,
    'minors' => minors,
    'shares_order' => g.instance_variable_get(:@_shares).keys,
    'market' => g.stock_market.market.flatten.compact.map do |sp|
      [sp.price, sp.types.map(&:to_s), sp.corporations.map(&:id)]
    end,
    'par_prices' => g.stock_market.par_prices.map(&:price),
    'depot' => g.depot.upcoming.map(&:id),
    'unbuyable_trains' => g.depot.trains.reject(&:buyable).map(&:id),
    'city_tokens' => city_tokens,
    'reservations' => reservations,
    'tile_reservations' => tile_reservations,
    'icons' => icons,
    'rand' => g.instance_variable_get(:@rand),
    'finished' => g.finished,
    'game_end_reason' => g.finished ? g.game_end_reason.to_s : nil,
  }
end

out = File.open(ARGV[0], 'w')
# the games: paths, or "@<list file>" naming one path per line
paths = ARGV[1..].flat_map { |a| a.start_with?('@') ? File.readlines(a[1..], chomp: true).reject(&:empty?) : [a] }
paths.each do |path|
  data = JSON.parse(File.read(path))
  seat = {}
  data['players'].each_with_index { |p, i| seat[p['id'] || p['name']] = i + 1 }
  row = { 'file' => File.basename(path), 'draft' => [] }
  begin
    actions = data['actions']
    filtered, = Engine::Game::Base.filtered_actions(actions)
    ids = actions.each_with_index.select { |a, i| filtered[i] && a['type'] != 'message' }.map { |a, _| a['id'] }
    g = Engine::Game.load(data, at_action: 0)
    row['initial'] = snap(g, seat)
    row['after_draft'] = nil
    ids.each do |id|
      g.process_to_action(id)
      if g.exception
        row['exception'] = { 'id' => id, 'message' => g.exception.to_s[0, 200] }
        break
      end
      unless g.round.is_a?(Engine::Round::Draft)
        row['after_draft'] = snap(g, seat)
        row['draft_last_fid'] = id
        break
      end
      s = snap(g, seat, with_map: false)
      s['fid'] = id
      row['draft'] << s
    end
  rescue StandardError, ScriptError => e
    row['crash'] = "#{e.class}: #{e.message}"[0, 200]
  end
  out.puts row.to_json
end
out.close
