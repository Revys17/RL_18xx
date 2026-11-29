# Ruby line and branch coverage of the 1817 engine over a list of games (scripts/g1817_ruby_coverage.py drives it
# in the 1817 Ruby rig: the site's fork, the 18xx_rack:dev image, no network).
#
# usage: ruby g1817_ruby_coverage.rb <out.json> <game.json>...
#
# Each game is replayed whole as scripts/ruby_dump.rb replays it (every action processed outside `@loading`, the
# result computed when it is finished); a game Ruby rejects counts up to its rejected action.
# The output keeps the files under lib/engine/game/g_1817/, lib/engine/game/base.rb and the shared engine files
# outside lib/engine/game/: per file the line counts (nil = not a line Ruby counts) and the branch arms' counts,
# keyed "<line>:<branch type>:<arm type>:<arm line>".
require 'coverage'
require 'json'
Coverage.start(lines: true, branches: true)
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'

out = ARGV.shift
done = 0
errors = []
ARGV.each do |path|
  data = JSON.parse(File.read(path))
  begin
    # as scripts/ruby_dump.rb replays: loaded at action 0, then processed outside `@loading` (so that Ruby runs
    # the checks it skips while loading: tile rotations, hexes, routes)
    g = Engine::Game.load(data, at_action: 0)
    g.process_to_action(data['actions'].last['id']) unless data['actions'].empty?
    errors << [File.basename(path), 'exception', g.exception.to_s[0, 200]] if g.exception
    g.result if g.finished
  rescue StandardError => e
    errors << [File.basename(path), e.class.name, e.message[0, 200]]
  end
  done += 1
end

root = '/18xx/lib/engine/'
files = {}
Coverage.result.each do |file, cov|
  next unless file.start_with?(root)

  rel = file.delete_prefix(root)
  next if rel.start_with?('game/') && !rel.start_with?('game/g_1817/') && rel != 'game/base.rb'

  branches = {}
  (cov[:branches] || {}).each do |(btype, _bid, line, _c1, _l2, _c2), arms|
    arms.each do |(atype, _aid, aline, _ac1, _al2, _ac2), count|
      branches["#{line}:#{btype}:#{atype}:#{aline}"] = count
    end
  end
  files[rel] = { 'lines' => cov[:lines], 'branches' => branches }
end
File.write(out, JSON.generate({ 'games' => done, 'errors' => errors, 'files' => files }))
