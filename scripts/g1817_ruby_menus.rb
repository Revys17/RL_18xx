# Ruby side of scripts/g1817_menu_check.py: the menus the reference Ruby's UI builds at chosen positions of a 1817
# record (the site's fork, docs/RUST_PORT_1817_1871_1846.md "Port log" §11.38), each on a FRESH load of the game.
#
# Ruby's UI menus read its graph caches, and a menu built after other questions have warmed them can lack a move a
# plain replay accepts (§11.29 row 5, §11.37). So each position is reached by its own load
# (`Game.load(data, at_action: 0)` + `process_to_action`, outside @loading, as scripts/ruby_dump.rb replays), and
# its menus are built once, on that load alone.
#
# usage: ruby g1817_ruby_menus.rb <game.json> <positions.json> <out.jsonl>
#   positions.json: [N, ...] file action ids: the state after action N (0: before the first action)
# out.jsonl, one row per position:
#   {"id", "step", "ent", "types"}: Ruby's active step, acting entity (players as "player:<seat>", companies as
#   "company:<id>") and round.actions_for(acting entity);
#   "co" / "corp" / "pl": actions_for of every open company / other corporation / other player that has any;
#   "lays": every "entity|hex|tile|rotation" the UI offers (step.available_hex + step.upgradeable_tiles' legal
#   rotations) for the acting corporation in Track and every company with lay_tile in SpecialTrack;
#   "tokens": every "entity|city" the UI offers in Token / HomeToken (available_hex, the token graph's connected
#   nodes, city.tokenable?);
#   "trains": every buyable train "id|owner|lo|hi" (spend_minmax for another corporation's train).
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'

data = JSON.parse(File.read(ARGV[0]))
positions = JSON.parse(File.read(ARGV[1]))
out = File.open(ARGV[2], 'w')
$seat = {}
data['players'].each_with_index { |p, i| $seat[p['id']] = i + 1 }

def ename(ent)
  return nil unless ent

  if ent.respond_to?(:player?) && ent.player? then "player:#{$seat[ent.id]}"
  elsif ent.respond_to?(:company?) && ent.company? then "company:#{ent.id}"
  else ent.name
  end
end

def lays_for(g, step, e)
  out = []
  g.hexes.each do |hex|
    next unless (step.available_hex(e, hex) rescue nil)

    tiles = (step.upgradeable_tiles(e, hex) rescue [])
    tiles.each { |t| (t.legal_rotations || []).each { |r| out << "#{ename(e)}|#{hex.id}|#{t.name}|#{r}" } }
  end
  out
end

def tokens_for(g, step, e)
  out = []
  home = step.is_a?(Engine::Step::HomeToken)
  # HomeToken: the pending token's hexes, any city there (no connection), tokenable by the token's corporation
  nodes = home ? nil : g.token_graph_for_entity(e).connected_nodes(e)
  who = home ? step.token.corporation : e
  g.hexes.each do |hex|
    next unless (step.available_hex(e, hex) rescue nil)

    hex.tile.cities.each do |city|
      next unless home || nodes[city]
      next unless (city.tokenable?(who, tokens: step.available_tokens(e)) rescue false)

      out << "#{ename(e)}|#{city.id}"
    end
  end
  out
end

META = %w[end_game log message undo redo].freeze

def row(g, id)
  return { 'id' => id, 'finished' => true } if g.finished

  step = (g.round.active_step rescue nil)
  ent = (step&.current_entity rescue nil)
  types = (g.round.actions_for(ent) rescue ['ERR'])
  r = { 'id' => id, 'step' => step&.class&.name&.split('::')&.last, 'ent' => ename(ent), 'types' => types }
  co = {}
  g.companies.each do |c|
    next if c.closed?

    t = (g.round.actions_for(c) rescue ['ERR'])
    co[c.id] = t unless t.empty?
  end
  corp = {}
  g.corporations.each do |c|
    next if c == ent

    t = (g.round.actions_for(c) rescue ['ERR']).reject { |x| META.include?(x) || x.start_with?('program_') }
    corp[c.name] = t unless t.empty?
  end
  pl = {}
  g.players.each do |p|
    next if p == ent

    t = (g.round.actions_for(p) rescue ['ERR']).reject { |x| META.include?(x) || x.start_with?('program_') }
    pl[ename(p)] = t unless t.empty?
  end
  r['co'] = co
  r['corp'] = corp
  r['pl'] = pl
  if types.include?('lay_tile')
    st = g.round.steps.find { |s| s.active? && s.is_a?(Engine::Step::Track) && s.actions(ent).include?('lay_tile') }
    r['lays'] = st ? lays_for(g, st, ent) : ['NOSTEP']
  end
  co.each do |cid, t|
    next unless t.include?('lay_tile')

    c = g.company_by_id(cid)
    st = g.round.steps.find { |s| s.active? && s.is_a?(Engine::Step::SpecialTrack) && s.actions(c).include?('lay_tile') }
    (r['lays'] ||= []).concat(st ? lays_for(g, st, c) : ["NOSTEP:#{cid}"])
  end
  if types.include?('place_token')
    st = g.round.steps.find { |s| s.active? && s.actions(ent).include?('place_token') }
    r['tokens'] = st ? (tokens_for(g, st, ent) rescue ["ERR:#{$!.class}"]) : ['NOSTEP']
  end
  if types.include?('buy_train')
    st = g.round.steps.find { |s| s.active? && s.actions(ent).include?('buy_train') }
    r['trains'] = (st.buyable_trains(ent).map do |t|
      rng = t.owner.respond_to?(:corporation?) && t.owner.corporation? ? st.spend_minmax(ent, t) : [t.price, t.price]
      "#{t.id}|#{t.owner == g.depot ? 'depot' : ename(t.owner)}|#{rng[0]}|#{rng[1]}"
    end rescue ["ERR:#{$!.class}: #{$!.message[0, 80]}"])
  end
  r
end

positions.each do |id|
  g = Engine::Game.load(data, at_action: 0)
  g.process_to_action(id) if id.positive?
  if g.exception
    out.puts({ 'id' => id, 'exception' => g.exception.to_s[0, 300] }.to_json)
    next
  end
  out.puts row(g, id).to_json
end
out.close
