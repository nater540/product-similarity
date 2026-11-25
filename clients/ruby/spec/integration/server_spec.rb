# The client against a running server, which `just ruby-integration` starts as `serve --in-memory` with
# `config.example.toml`. The examples run in order and build on one another, the way `tools/demo.py` walks the API, and
# the last two delete what the others stored, so that the walk can run again against the same server. Every example in
# the gem's README is one of the calls made here.
RSpec.describe "The client against a real server", :integration, order: :defined do
  before(:context) do
    skip "set RECORD_SIMILARITY_ADDRESS to a running server, as `just ruby-integration` does" unless
      ENV["RECORD_SIMILARITY_ADDRESS"]

    @events = events = []
    RecordSimilarity.configure do |config|
      config.instrumentation << RecordSimilarity::Instrumentation::ActiveSupportNotifications
      config.instrumentation << ->(event) { events << event }
    end
  end

  after(:context) { RecordSimilarity.reset! }

  let(:client) { RecordSimilarity.client }

  let(:cartridge) do
    {
      id: "sku-1",
      brand_id: "brand-1",
      fields: {
        name: "Blue Dream Live Resin Cartridge 1g",
        category: "Vape Pens > Cartridges",
        brand: "Tidewater Extracts",
        description: "A one gram 510-thread cartridge of Blue Dream live resin, a sativa with notes of blueberry and sweet herbs." # rubocop:disable Layout/LineLength
      },
      quantities: { weight_per_item: { value: 1, unit: "g" } }
    }
  end

  let(:gummies) do
    {
      fields: {
        name: "Watermelon Gummies 100mg",
        category: "Edibles > Gummies",
        brand: "Tidewater Extracts",
        description: "20 vegan fruit gummies with a ripe watermelon flavor. 5mg THC per piece."
      }
    }
  end

  it "describes the model it runs and the four fields of config.example.toml" do
    description = client.describe
    expect(description.model_fingerprint).not_to be_empty
    expect(description.fields.map(&:name)).to eq(%w[brand category description name])
  end

  it "makes calls through with, which applies a deadline, headers, and no retries over the configured ones" do
    expect(client.with(deadline: 1, retries: false).describe.fields.size).to eq(4)
    expect(client.with(metadata: { "x-request-id" => "req-1" }).health.ready?).to be(true)
  end

  it "creates a record it has never seen, under the brand the request names" do
    verdict = client.evaluate(cartridge)
    expect([verdict.verdict, verdict.stored?, verdict.revision]).to eq([:created, true, 1])
  end

  it "accepts the same record again at similarity 1.0, and stores nothing because nothing changed" do
    verdict = client.evaluate(cartridge)
    expect([verdict.verdict, verdict.stored?]).to eq([:accepted, false])
    expect(verdict.similarity).to be_within(1e-6).of(1.0)
  end

  it "rejects another product under the same id as below the threshold, and stores nothing" do
    verdict = client.evaluate(cartridge.merge(gummies))
    expect(verdict).to be_rejected
    expect(verdict.reasons.map(&:code)).to include(:below_threshold)
    expect(verdict.stored?).to be(false)
  end

  it "finds the stored record first around the same text within its brand, since the rejection left it alone" do
    neighbors = client.find_similar(record: cartridge.slice(:fields, :quantities), brand_id: "brand-1")
    expect(neighbors.first.id).to eq("sku-1")
    expect(neighbors.first.similarity).to be_within(1e-6).of(1.0)
  end

  it "refuses a write that names a brand other than the one the record is stored under" do
    expect { client.evaluate(cartridge.merge(brand_id: "brand-2")) }
      .to raise_error(RecordSimilarity::FailedPrecondition)
  end

  it "imports three records, creating the two that are new and leaving the stored one exactly as it was" do
    records = %w[sku-1 sku-2 sku-3].map { |id| RecordSimilarity::Record.new(**cartridge, id:) }
    results = []
    summary = client.import(records) { |result| results << result }
    expect([summary.sent, summary.created, summary.exists, summary.failed]).to eq([3, 2, 1, 0])
    expect(results.map(&:outcome)).to eq(%i[exists created created])
    expect(client.evaluate(cartridge, mode: :dry_run).revision).to eq(1)
  end

  it "imports an export file, one JSON object to a line" do
    line = { id: "sku-4", brand_id: "brand-1",
             record: { name: "Blue Dream Distillate Cartridge 0.5g", category: "Vape Pens > Cartridges",
                       weight_per_item: { value: 0.5, unit: "g" } } }
    summary = client.import_file(write_tmp("#{JSON.generate(line)}\n"))
    expect([summary.ok?, summary.created]).to eq([true, 1])
  end

  it "ranks stored records for a menu item and decides nothing, since config.example.toml sets no match threshold" do
    result = client.match({ fields: { name: "Blue Dream Live Resin Cart 1g", category: "Vape Pens > Cartridges" } },
                          limit: 3)
    expect(result.candidates.size).to eq(3)
    expect(result.candidates.map(&:id)).to all(match(/\Asku-[1-4]\z/))
    expect([result.decision, result.threshold, result.matched?]).to eq([:not_judged, nil, false])
  end

  it "reads amounts written as text, and refuses a decimal comma as ambiguous" do
    parsed = client.quantities.parse("3.5g", "1/8 oz", "3,5 g")
    expect(parsed.map(&:amount?)).to eq([true, true, false])
    expect(parsed.first(2).map { |amount| amount.quantity.unit }).to eq(%w[g oz])
    expect(parsed.last.problem).to eq(:ambiguous_separator)
  end

  it "compares two versions of a quantity as Evaluate does" do
    scores = client.quantities.compare(before: { weight_per_item: { value: 3.5, unit: "g" } },
                                       after: { weight_per_item: { value: 7, unit: "g" } })
    expect(scores.map { |score| [score.field, score.change, score.factor] })
      .to eq([["weight_per_item", :modified, 2.0]])
  end

  it "converts grams into ounces, and answers units that do not convert with no quantity" do
    ounces = client.quantities.convert({ value: 28, unit: "g" }, to: "oz")
    expect(ounces.converted.unit).to eq("oz")
    expect(ounces.converted.min).to be_within(1e-6).of(0.987671)
    expect(client.quantities.convert({ value: 28, unit: "g" }, to: "ml")).not_to be_converted
  end

  it "lists the units it converts, grams among them" do
    grams = client.quantities.units.find { |unit| unit.spellings.include?("g") }
    expect([grams.dimension, grams.base_unit]).to eq([:mass, "mg"])
  end

  it "reports itself live and ready, and its Quantities service serving" do
    expect([client.health.live?, client.health.ready?, client.health.status(:quantities)]).to eq([true, true, :serving])
  end

  it "tells instrumentation about every call, with no record text, brand, or score in any event" do
    expect(@events.map(&:method)).to include(:describe, :evaluate, :find_similar, :import, :match, :parse, :check)
    expect(@events.map(&:status).uniq).to contain_exactly(:ok, :failed_precondition)
    expect(@events.flat_map { |event| event.to_h.values }.grep(String)).to be_empty
  end

  it "deletes a record once, and then has nothing to delete" do
    expect(client.delete("sku-1", brand_id: "brand-1")).to be(true)
    expect(client.delete("sku-1", brand_id: "brand-1")).to be(false)
  end

  it "deletes the imported records, so that the walk can run again against the same server" do
    expect(%w[sku-2 sku-3 sku-4].map { |id| client.delete(id, brand_id: "brand-1") }).to all(be(true))
  end
end
