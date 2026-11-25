RSpec.describe RecordSimilarity::Quantities do
  V1Q = Recordsimilarity::V1 unless defined?(V1Q)

  let(:servers) { [] }

  after do
    servers.each(&:stop)
    RecordSimilarity.reset!
  end

  def serve(&) = FakeServer.start(&).tap { |server| servers << server }

  def amount(text_value)
    V1Q::ParsedAmount.new(quantity: V1Q::Quantity.new(min: text_value, max: text_value, unit: "g"),
                          dimension: :DIMENSION_MASS)
  end

  it "compares quantities given as values or hashes and returns a score for each name" do
    reply = V1Q::CompareQuantitiesResponse.new(
      quantities: [V1Q::QuantityScore.new(field: "weight", change: :QUANTITY_CHANGE_MODIFIED, factor: 2.0)]
    )
    server = serve { |s| s.compare.answer(reply) }
    scores = client_for(server).quantities.compare(
      before: { weight: { value: 1, unit: "g" } },
      after: { "weight" => RecordSimilarity::Quantity.new(min: 2, max: 2, unit: "g") },
      original: { weight: { min: 1, max: 2, unit: "g" } }
    )
    request = server.received.last[1]
    expect(scores.map(&:field)).to eq(["weight"])
    expect([request.before["weight"].unit, request.after["weight"].min, request.original["weight"].max])
      .to eq(["g", 2.0, 2.0])
  end

  it "returns a conversion between units that do not convert as an answer, not an error" do
    reply = V1Q::ConvertQuantityResponse.new(dimension: :DIMENSION_MASS, to_dimension: :DIMENSION_VOLUME)
    server = serve { |s| s.convert.answer(reply) }
    conversion = client_for(server).quantities.convert({ value: 1, unit: "g" }, to: "ml")
    request = server.received.last[1]
    expect(conversion.converted).to be_nil
    expect(request.to_unit).to eq("ml")
  end

  it "sends no target unit unless one is given" do
    server = serve { |s| s.convert.answer(V1Q::ConvertQuantityResponse.new) }
    client_for(server).quantities.convert({ value: 1, unit: "g" })
    expect(server.received.last[1].has_to_unit?).to be(false)
  end

  it "lists the units the server converts" do
    reply = V1Q::ListUnitsResponse.new(
      units: [V1Q::UnitDescription.new(spellings: %w[g gram], dimension: :DIMENSION_MASS, base_unit: "mg",
                                       factor: 1000.0)]
    )
    server = serve { |s| s.list_units.answer(reply) }
    expect(client_for(server).quantities.units.map(&:base_unit)).to eq(["mg"])
  end

  it "splits 2,500 texts into calls of 1000, 1000, and 500 and returns the answers in the order given" do
    server = serve do |s|
      s.parse.answer { |request| V1Q::ParseAmountsResponse.new(amounts: request.texts.map { |t| amount(t.to_f) }) }
    end
    texts = Array.new(2500, &:to_s)
    amounts = client_for(server).quantities.parse(*texts)
    expect(server.received.map { |r| r[1].texts.size }).to eq([1000, 1000, 500])
    expect(amounts.map(&:text)).to eq(texts)
  end

  it "uses the configured batch size, and sends nothing for no texts" do
    server = serve do |s|
      s.parse.answer { |request| V1Q::ParseAmountsResponse.new(amounts: request.texts.map { |t| amount(t.to_f) }) }
    end
    quantities = client_for(server, parse_batch_size: 2).quantities
    expect(quantities.parse).to eq([])
    quantities.parse("1", "2", "3")
    expect(server.received.map { |r| r[1].texts.to_a }).to eq([%w[1 2], %w[3]])
  end

  it "refuses a text that is not a String, naming its index, before anything is sent" do
    server = serve { |s| s.parse.answer(V1Q::ParseAmountsResponse.new) }
    expect { client_for(server).quantities.parse("1", 2) }.to raise_error(ArgumentError, /1/)
    expect(server.received).to be_empty
  end

  it "is the same object on every call of the client" do
    client = client_for(serve)
    expect(client.quantities).to be(client.quantities)
  end
end
