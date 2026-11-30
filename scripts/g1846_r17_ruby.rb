# R17 against Ruby (docs/RUST_PORT_1817_1871_1846.md "Port log (1846)"): a receivership corporation's president's
# certificate bought from the pool by a player holding one or two shares, through G1846::Step::BuySellParShares
# #process_buy_shares of the site's fork. The engine's in-crate tests r17_the_receivership_buy_with_{one,two}_share*
# (engine-rs/src/g1846/stock_tests.rs) assert the same certificates, payment and share_holders. Run in the site's
# image, no network, the fork mounted read-only:
#
#   docker run --rm --network none -v ~/workspace/18xx-next:/18xx:ro -v $PWD/scripts:/probe:ro 18xx_rack:dev \
#     ruby /probe/g1846_r17_ruby.rb
#
# Ruby's answer (2026-11-29, rl18xx-next 9e2fb9f):
#   {"held":1,"can_buy":true,"paid":100,"owner":"b","p2":["NYC_0"],"pool":["NYC_1"],
#    "holders":[["corp:NYC",70],["a",0],["b",20],["market",10]]}
#   {"held":2,"can_buy":true,"paid":100,"owner":"b","p2":["NYC_0"],"pool":["NYC_2","NYC_1"],
#    "holders":[["corp:NYC",60],["a",0],["b",30],["market",10]]}
$LOAD_PATH.unshift('/18xx/lib')
require 'engine'
require 'json'

def run(held)
  g = Engine::Game::G1846::Game.new(%w[a b c], id: 1, seed: 51)
  until g.round.is_a?(Engine::Round::Stock)
    step = g.round.active_step
    ent = step.current_entity
    co = step.available.first
    g.process_action(Engine::Action::Bid.new(ent, company: co, price: co.min_bid))
    raise g.exception.to_s if g.exception
  end
  corp = g.corporations.find { |c| c.id != 'IC' }
  p1, p2, = g.players
  [p1, p2].each { |p| p.send(:cash=, 900) }
  step = g.round.steps.find { |s| s.is_a?(Engine::Game::G1846::Step::BuySellParShares) }
  step.process_par(Engine::Action::Par.new(p1, corporation: corp,
                                           share_price: g.stock_market.par_prices.find { |sp| sp.price == 100 }))
  held.times do
    step.setup
    share = corp.shares.find { |s| !s.president }
    step.process_buy_shares(Engine::Action::BuyShares.new(p2, shares: [share], percent: 10))
  end
  pres = corp.presidents_share
  g.share_pool.transfer_shares(pres.to_bundle, g.share_pool, allow_president_change: false)
  corp.owner = g.share_pool
  corp.operating_history[[1, 1]] = :x
  step.setup
  own = ->(o) { o.player? ? o.name : (o.corporation? ? "corp:#{o.id}" : 'market') }
  cash = p2.cash
  ok = step.can_buy?(p2, pres.to_bundle)
  step.process_buy_shares(Engine::Action::BuyShares.new(p2, shares: [pres], percent: 20))
  {
    'held' => held, 'can_buy' => ok, 'paid' => cash - p2.cash, 'owner' => own.call(corp.owner),
    'p2' => p2.shares_of(corp).map(&:id), 'pool' => g.share_pool.shares_of(corp).map(&:id),
    'holders' => corp.share_holders.map { |k, v| [own.call(k), v] },
  }
end

[1, 2].each { |n| puts run(n).to_json }
