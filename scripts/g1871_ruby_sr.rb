# Every stock round of recorded 1871 games in the REAL Ruby engine, for the
# stock-round check (scripts/g1871_sr_check.py): the engine loads Ruby's
# state at each stock round's start (`g1871_load_for_stock_round`) and plays
# the round's recorded actions, compared after each with Ruby's. The
# operating round is a later stage of the port, so this is how the stock
# rounds after the first are checked.
#
# usage (tobymao/18xx master read-only at /18xx, no network; the snapshot is
# scripts/g1871_ruby_setup.rb's):
#   docker run --rm --network none -e ENGINE_LOG_LEVEL=3 -v <tobymao clone>:/18xx:ro \
#       -v $PWD/scripts:/probe:ro -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \
#       ruby /probe/g1871_ruby_sr.rb /out/sr.jsonl /games/*.json   (or @<list file>)
#
# One JSON line per game: {"file", "rounds": [{"n": <the stock round's
# number, 1 first>, "pre": <the state as Ruby starts it: `stock_round`, after
# the round counter, before the round is built>, "start_fid": <the file id of
# the action whose processing started it>, "start": <the state after that
# action>, "states": [<the state after each later action of the round, with
# "fid">], "end": <the state as Ruby starts the next operating round, as
# g1871_ruby_setup.rb's "sr_end">, "end_fid": <the file id of the action that
# ended it>}], "exception" (Ruby rejects an action), "crash"}. Players by
# SEAT as "player:<seat>", the Union Bank "player:-1".
require 'json'
require_relative 'g1871_ruby_setup'

module SrHooks
  def stock_round
    $sr_pre = snap(self, $seat, with_map: false) if $sr_capture
    super
  end

  def operating_round(round_num)
    if $sr_capture && @round.is_a?(Engine::Game::G1871::Round::Stock)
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
Engine::Game::G1871::Game.prepend(SrHooks)

out = File.open(ARGV[0], 'w')
paths = ARGV[1..].flat_map { |a| a.start_with?('@') ? File.readlines(a[1..], chomp: true).reject(&:empty?) : [a] }
paths.each do |path|
  data = JSON.parse(File.read(path))
  seat = {}
  data['players'].each_with_index { |p, i| seat[p['id'] || p['name']] = i + 1 }
  $seat = seat
  $sr_capture = false
  row = { 'file' => File.basename(path), 'rounds' => [] }
  begin
    actions = data['actions']
    filtered, = Engine::Game::Base.filtered_actions(actions)
    ids = actions.each_with_index.select { |a, i| filtered[i] && a['type'] != 'message' }.map { |a, _| a['id'] }
    g = Engine::Game.load(data, at_action: 0)
    $sr_capture = true
    cur = nil
    n = 0
    ids.each do |id|
      $sr_pre = nil
      $sr_end = nil
      g.process_to_action(id)
      if g.exception
        row['exception'] = { 'id' => id, 'message' => g.exception.to_s[0, 200] }
        break
      end
      if cur && $sr_end
        cur['end'] = $sr_end
        cur['end_fid'] = id
        row['rounds'] << cur
        cur = nil
      elsif cur
        if g.round.is_a?(Engine::Game::G1871::Round::Stock)
          s = snap(g, seat, with_map: false)
          s['fid'] = id
          cur['states'] << s
        else
          # (the stock round ended some other way: the game's end)
          cur['ended_by'] = { 'fid' => id, 'round' => g.round.class.name.split('::').last, 'finished' => g.finished }
          row['rounds'] << cur
          cur = nil
        end
      end
      next unless $sr_pre

      n += 1
      cur = { 'n' => n, 'pre' => $sr_pre, 'start_fid' => id, 'states' => [] }
      if $sr_end
        # (the round ended as it began)
        cur['end'] = $sr_end
        cur['end_fid'] = id
        row['rounds'] << cur
        cur = nil
      else
        cur['start'] = snap(g, seat, with_map: false)
      end
    end
    row['rounds'] << cur if cur
  rescue StandardError, ScriptError => e
    row['crash'] = "#{e.class}: #{e.message}"[0, 200]
  end
  out.puts row.to_json
end
out.close
