# Ruby side of scripts/g1846_router_check.py --ruby: validate and price the
# engine's runs in the reference Ruby (the site's fork, docs/RUST_PORT_1817_1871_1846.md
# "Port log (1846)") at recorded decision points (scripts/g1817_router_ruby.rb's; a minor runs too).
#
# usage: ruby g1846_router_ruby.rb <game.json> <checks.json> <out.json>
#   checks.json: [{"fid": N, "corp": "PRR", "routes": [run_routes entries]}]
#   (sorted by fid; revenue omitted so Ruby validates every route)
# out.json: [{"fid": N, "total": T} | {"fid": N, "error": "..."}]
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'
require_relative 'ruby_shims'

data = JSON.parse(File.read(ARGV[0]))
checks = JSON.parse(File.read(ARGV[1]))
g = Engine::Game.load(data, at_action: 0)
out = []
checks.each do |c|
  g.process_to_action(c['fid'] - 1)
  corp = g.corporation_by_id(c['corp']) || g.minor_by_id(c['corp'])
  routes = []
  begin
    c['routes'].each do |r|
      train = corp.trains.find { |t| t.id == r['train'] }
      routes << Engine::Route.new(g, g.phase, train,
                                  connection_hexes: r['connections'],
                                  hexes: (r['hexes'] || []).map { |id| g.hex_by_id(id) },
                                  nodes: r['nodes'], routes: routes)
    end
    total = routes.sum(&:revenue)
    out << { fid: c['fid'], total: total, each: routes.map(&:revenue) }
  rescue StandardError => e
    out << { fid: c['fid'], error: "#{e.class}: #{e.message}"[0, 200] }
  end
end
File.write(ARGV[2], out.to_json)
