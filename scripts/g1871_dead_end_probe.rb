# Ruby's dead ends at a Union-Bank-presided forced train buy (docs/RUST_PORT_1817_1871_1846.md §13.23): for each
# game whose last action is the engine's printed-rules bankruptcy (a scripts/g1871_fuzz.py --full walk), load the
# reference Ruby (tobymao master) just before it and try every move Ruby could take for the acting player: each
# buyable train (the depot's at its price, another corporation's at $1), each bundle the owner, the Union Bank and
# the corporation hold (sell_shares), the pass; then the bankruptcy itself. Prints what Ruby accepts (nothing, and
# the bankruptcy refused: a dead end).
#
#   docker run --rm --network none -v <tobymao>:/18xx:ro -v <games>:/games:ro -v scripts:/probe:ro 18xx_rack:dev \
#     ruby /probe/g1871_dead_end_probe.rb /games/<walk>.json ...
require 'json'
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'
require '/probe/ruby_shims'
ARGV.each do |path|
  data = JSON.parse(File.read(path))
  last = data['actions'].last
  n = data['actions'].size - 1
  fresh = -> { Engine::Game.load(data, at_action: data['actions'][n - 1]['id']) }
  g = fresh.call
  corp = g.round.active_step.current_entity
  step = g.round.active_step
  owner = corp.owner
  acting = g.respond_to?(:acting_for_entity) ? g.acting_for_entity(corp) : owner
  cands = []
  step.buyable_trains(corp).each do |t|
    price = t.owner == g.depot ? t.price : 1
    cands << { 'type' => 'buy_train', 'entity' => corp.id, 'entity_type' => 'corporation', 'train' => t.id,
               'price' => price, 'variant' => t.name }
  end
  [acting, owner, corp].uniq.each do |h|
    next unless h
    h.shares_by_corporation.each do |c, shares|
      next if shares.empty?
      g.bundles_for_corporation(h, c).each do |b|
        et = h.player? ? 'player' : 'corporation'
        cands << { 'type' => 'sell_shares', 'entity' => h.id, 'entity_type' => et, 'shares' => b.shares.map(&:id),
                   'percent' => b.percent }
      end
    end
  end
  cands << { 'type' => 'pass', 'entity' => corp.id, 'entity_type' => 'corporation' }
  ok = []
  cands.each do |a|
    gg = fresh.call
    begin
      gg.process_action(a.merge('id' => gg.actions.size + 1))
      ok << a if gg.exception.nil?
    rescue StandardError => e
      nil
    end
  end
  puts({ game: File.basename(path), at: last['id'], corp: corp.id, owner: owner&.id, acting: acting&.id,
         step: step.class.name, tried: cands.size, accepted: ok,
         bankrupt_refused: (fresh.call.tap { |x| x.process_action(last) }.exception&.to_s || 'accepted')[0, 120] }.to_json)
end
