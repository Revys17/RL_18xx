# The site's view of a recorded game at given action ids, for scripts/check_analysis_positions.py:
# the state the site shows at ?action=N (Game.load at action 0, then process_to_action(N) for each N in
# increasing order -- what the site's history view does), keyed by seat (no names).
#
# usage: ruby analysis_positions_ruby.rb <game.json> <ids.json> <out.jsonl>
#   ids.json: a JSON list of site action ids. One line per id: {"id": N, ...state...}, or
#   {"id": N, "exception": "..."} where Ruby itself stops.
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'

def label(g, owner, corp, seat)
  return "p#{seat[owner.id]}" if owner.respond_to?(:player?) && owner.player?
  return 'pool' if owner == g.share_pool
  return 'ipo' if owner == corp

  owner.name
end

def entity_label(ent, seat)
  return nil unless ent
  return "p#{seat[ent.id]}" if ent.respond_to?(:player?) && ent.player?
  return ent.sym if ent.respond_to?(:company?) && ent.company?

  ent.name
end

def acting_entity(g)
  step = g.round.active_step
  (step.respond_to?(:active_entities) && step.active_entities.first) || g.current_entity
rescue StandardError
  g.current_entity
end

def map_state(g)
  g.hexes.map do |h|
    t = h.tile
    tokens = t.cities.map { |c| c.tokens.compact.map { |tk| tk.corporation.name }.sort }
    next nil if t.preprinted && tokens.all?(&:empty?)

    [h.id, t.preprinted ? 'pre' : t.name, t.preprinted ? 0 : t.rotation, tokens]
  end.compact.sort_by(&:first)
end

def snap(g, id, seat)
  corps = {}
  g.corporations.each do |c|
    holders = {}
    c.share_holders.each do |owner, percent|
      next if percent.zero?

      holders[label(g, owner, c, seat)] = percent
    end
    corps[c.name] = {
      'p' => c.share_price&.price,
      'cash' => c.cash,
      'fl' => c.floated?,
      'tr' => c.trains.map(&:name).sort,
      'sh' => holders,
    }
  end
  {
    'id' => id,
    'round' => g.round.class.name.split('::').last,
    'turn' => g.turn,
    'round_num' => (g.round.respond_to?(:round_num) ? g.round.round_num : nil),
    'step' => (g.round.active_step&.class&.name&.split('::')&.last rescue nil),
    'ent' => (entity_label(acting_entity(g), seat) rescue nil),
    'phase' => g.phase.name,
    'corps' => corps,
    'pcash' => g.players.to_h { |p| [seat[p.id].to_s, p.cash] },
    'privates' => g.companies.reject(&:closed?).to_h { |co| [co.sym, entity_label(co.owner, seat)] },
    'finished' => g.finished,
    'bank' => g.bank.cash,
    'map' => map_state(g),
  }
end

data = JSON.parse(File.read(ARGV[0]))
ids = JSON.parse(File.read(ARGV[1])).map(&:to_i).sort.uniq
out = File.open(ARGV[2], 'w')
seat = {}
data['players'].each_with_index { |p, i| seat[p['id']] = i + 1 }
g = Engine::Game.load(data, at_action: 0)
ids.each do |id|
  g.process_to_action(id)
  if g.exception
    out.puts({ 'id' => id, 'exception' => g.exception.to_s[0, 300] }.to_json)
    break
  end
  out.puts snap(g, id, seat).to_json
end
out.close
