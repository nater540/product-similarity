RSpec.describe RecordSimilarity::Wire do
  it "sends non-ASCII text byte for byte" do
    wire = described_class.record(RecordSimilarity::Record.new(fields: { name: "Café ™ \u{1F36C}" }))
    expect(wire.fields["name"].bytes).to eq("Café ™ \u{1F36C}".bytes)
  end

  it "leaves an absent id and brand id unset, and sets present ones" do
    bare = described_class.record(RecordSimilarity::Record.new)
    expect([bare.has_id?, bare.has_brand_id?]).to eq([false, false])
    full = described_class.record(RecordSimilarity::Record.new(id: "1", brand_id: "b"))
    expect([full.id, full.brand_id]).to eq(%w[1 b])
  end

  it "encodes quantities of a record and of an original" do
    quantities = { "weight" => { value: 3.5, unit: "g" }, "thc" => { min: 18, max: 22, unit: "%" } }
    wire = described_class.record(RecordSimilarity::Record.new(quantities:))
    expect(wire.quantities["weight"]).to eq(Recordsimilarity::V1::Quantity.new(min: 3.5, max: 3.5, unit: "g"))
    original = described_class.original(RecordSimilarity::Original.new(fields: { name: "A" }, quantities:))
    expect(original.fields["name"]).to eq("A")
    expect(original.quantities["thc"].max).to eq(22.0)
  end

  it "encodes a quantity" do
    wire = described_class.quantity(RecordSimilarity::Quantity.range(1, 2, "g"))
    expect([wire.min, wire.max, wire.unit]).to eq([1.0, 2.0, "g"])
  end

  it "maps a write mode to its enum number" do
    expect(described_class.write_mode(:enforce)).to eq(Recordsimilarity::V1::WriteMode::WRITE_MODE_ENFORCE)
    expect(described_class.write_mode(:dry_run)).to eq(Recordsimilarity::V1::WriteMode::WRITE_MODE_DRY_RUN)
    expect(described_class.write_mode(:force)).to eq(Recordsimilarity::V1::WriteMode::WRITE_MODE_FORCE)
  end

  it "refuses a write mode it does not know, listing the ones it does" do
    expect { described_class.write_mode(:other) }.to raise_error(ArgumentError, /:enforce, :dry_run, :force/)
  end
end
